"""Controlled CIFAR-10 CNN ablations. Run `python cifar10_study.py --help`."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import random
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA_MD5 = "c58f30108f718f92721af3b95e74349a"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


@dataclass(frozen=True)
class Config:
    name: str
    conv_layers: int = 3
    pool_layers: int = 2
    batch_norm: bool = True
    dropout: bool = False
    activation: str = "relu"


def configurations():
    # The same reference occurs in every ablation and is trained once per seed.
    return [
        Config("reference"),
        Config("no_bn_no_dropout", batch_norm=False),
        Config("dropout_only", batch_norm=False, dropout=True),
        Config("bn_and_dropout", dropout=True),
        Config("conv_2", conv_layers=2),
        Config("conv_4", conv_layers=4),
        Config("pool_1", pool_layers=1),
        Config("pool_3", pool_layers=3),
        Config("leaky_relu", activation="leaky_relu"),
        Config("elu", activation="elu"),
        Config("tanh", activation="tanh"),
    ]


GROUPS = {
    "regularization": ["no_bn_no_dropout", "reference", "dropout_only", "bn_and_dropout"],
    "convolution": ["conv_2", "reference", "conv_4"],
    "pooling": ["pool_1", "reference", "pool_3"],
    "activation": ["reference", "leaky_relu", "elu", "tanh"],
}


def activation_layer(name):
    return {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.1),
            "elu": nn.ELU, "tanh": nn.Tanh}[name]()


class CNN(nn.Module):
    """3x3 convolutions, optional BN, activation, early 2x2 max pooling, GAP."""
    def __init__(self, cfg: Config, base_width=16):
        super().__init__()
        if cfg.pool_layers > cfg.conv_layers:
            raise ValueError("There cannot be more max-pool layers than conv layers")
        # The head always receives 4*base_width channels. Depth changes capacity.
        widths = {2: [2 * base_width, 4 * base_width],
                  3: [base_width, 2 * base_width, 4 * base_width],
                  4: [base_width, 2 * base_width, 4 * base_width, 4 * base_width]}[cfg.conv_layers]
        modules = []
        in_channels = 3
        for i, out_channels in enumerate(widths):
            # Keep convolution bias and its initialization identical in BN ablations.
            modules.append(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True))
            if cfg.batch_norm:
                modules.append(nn.BatchNorm2d(out_channels))
            modules.append(activation_layer(cfg.activation))
            if i < cfg.pool_layers:
                modules.append(nn.MaxPool2d(2))
            if cfg.dropout:
                modules.append(nn.Dropout2d(0.2))
            in_channels = out_channels
        self.features = nn.Sequential(*modules)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3) if cfg.dropout else nn.Identity(),
                                  nn.Linear(in_channels, 10))

    def forward(self, x):
        return self.head(self.features(x))  # raw logits for CrossEntropyLoss


def load_cifar(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "cifar-10-python.tar.gz"
    if not archive.exists():
        print("Downloading official CIFAR-10 archive...", flush=True)
        urllib.request.urlretrieve(DATA_URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != DATA_MD5:
        raise RuntimeError("CIFAR-10 archive checksum failed. Delete it and retry.")
    extracted = data_dir / "cifar-10-batches-py"
    if not (extracted / "test_batch").exists():
        with tarfile.open(archive) as tf:
            tf.extractall(data_dir, filter="data")

    def read(filename):
        with open(extracted / filename, "rb") as f:
            # Only unpickle the official archive after verifying its checksum.
            obj = pickle.load(f, encoding="bytes")
        return obj[b"data"].reshape(-1, 3, 32, 32), np.asarray(obj[b"labels"], dtype=np.int64)

    batches = [read(f"data_batch_{i}") for i in range(1, 6)]
    x = np.concatenate([a for a, _ in batches])
    y = np.concatenate([b for _, b in batches])
    return x, y, *read("test_batch")


def make_split(y, split_seed=2026, val_per_class=500, train_per_class=4500):
    rng = np.random.default_rng(split_seed)
    train, val = [], []
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(y == cls))
        val.extend(indices[:val_per_class])
        train.extend(indices[val_per_class:val_per_class + train_per_class])
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def prepare_data(args, output):
    x, y, test_x, test_y = load_cifar(args.data_dir)
    train_idx, val_idx = make_split(y, args.split_seed, args.val_per_class, args.train_per_class)
    assert not np.intersect1d(train_idx, val_idx).size
    assert len(np.unique(train_idx)) == len(train_idx)
    assert len(np.unique(val_idx)) == len(val_idx)
    np.savez(output / "split_indices.npz", train=train_idx, val=val_idx)
    # Estimate channel normalization exclusively from the training partition.
    train_x = x[train_idx].astype(np.float32) / 255.0
    mean = train_x.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    std = train_x.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)

    def tensor_images(raw):
        array = raw.astype(np.float32) / 255.0
        array = (array - mean[None, :, None, None]) / std[None, :, None, None]
        return torch.from_numpy(array).contiguous(memory_format=torch.channels_last)

    # Tests are not passed into the training or configuration-selection loop.
    data = (tensor_images(x[train_idx]), torch.from_numpy(y[train_idx]),
            tensor_images(x[val_idx]), torch.from_numpy(y[val_idx]))
    info = {"train_size": len(train_idx), "validation_size": len(val_idx), "test_size": len(test_y),
            "mean": mean.tolist(), "std": std.tolist(),
            "split_sha256": hashlib.sha256(train_idx.tobytes() + val_idx.tobytes()).hexdigest()}
    return data, (test_x, test_y), info


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(model, x, y, device, batch_size, precision, predictions=False):
    model.eval()  # Disable dropout and use the BN running statistics.
    loss_sum, correct = 0.0, 0
    all_predictions = []
    for start in range(0, len(y), batch_size):
        inputs = x[start:start + batch_size].to(device)
        labels = y[start:start + batch_size].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits = model(inputs)
        logits = logits.float()
        loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == labels).sum().item()
        if predictions:
            all_predictions.append(pred.cpu().numpy())
    return {"loss": loss_sum / len(y), "accuracy": correct / len(y)}, (
        np.concatenate(all_predictions) if predictions else None)


def save_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temporary.replace(path)


def fit_one(cfg, seed, args, data, output, device):
    run_dir = output / "runs" / f"{cfg.name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    complete = run_dir / "result.json"
    if complete.exists():
        return json.loads(complete.read_text())
    set_seed(seed)
    model = CNN(cfg, args.base_width).to(device, memory_format=torch.channels_last)
    x, y, vx, vy = data
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    order_rng = torch.Generator().manual_seed(seed)
    history, best_acc, best_loss = [], -1.0, float("inf")
    total_training_seconds = 0.0
    sync(device)
    run_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = torch.randperm(len(y), generator=order_rng)
        loss_sum, correct = 0.0, 0
        sync(device)
        train_start = time.perf_counter()
        for start in range(0, len(y), args.batch_size):
            batch = indices[start:start + args.batch_size]
            inputs, labels = x[batch].to(device), y[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                logits = model(inputs)
            loss = nn.functional.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {cfg.name}")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
        sync(device)
        seconds = time.perf_counter() - train_start
        total_training_seconds += seconds
        val, _ = evaluate(model, vx, vy, device, args.batch_size, args.precision)
        row = {"epoch": epoch, "train_online_loss": loss_sum / len(y),
               "train_online_accuracy": correct / len(y), "val_loss": val["loss"],
               "val_accuracy": val["accuracy"], "training_seconds": seconds}
        history.append(row)
        if val["accuracy"] > best_acc or (val["accuracy"] == best_acc and val["loss"] < best_loss):
            best_acc, best_loss = val["accuracy"], val["loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        save_json(run_dir / "history.json", history)
        print(f"{cfg.name:20s} seed={seed} epoch={epoch:02d}/{args.epochs} "
              f"train={row['train_online_accuracy']:.3f} val={val['accuracy']:.3f} "
              f"val_loss={val['loss']:.4f} train_s={seconds:.1f}", flush=True)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    train_eval, _ = evaluate(model, x, y, device, args.batch_size, args.precision)
    val, _ = evaluate(model, vx, vy, device, args.batch_size, args.precision)
    sync(device)
    result = {"config": asdict(cfg), "seed": seed, "best_epoch": best_epoch,
              "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "best_val_accuracy": val["accuracy"], "best_val_loss": val["loss"],
              "train_eval_accuracy": train_eval["accuracy"], "train_eval_loss": train_eval["loss"],
              "generalization_gap_pp": 100 * (train_eval["accuracy"] - val["accuracy"]),
              "training_seconds": total_training_seconds,
              "total_run_seconds": time.perf_counter() - run_start}
    save_json(complete, result)
    return result


def summarize(results, output):
    summary = []
    for name in dict.fromkeys(r["config"]["name"] for r in results):
        runs = [r for r in results if r["config"]["name"] == name]
        row = {"name": name, **runs[0]["config"], "seeds": len(runs), "params": runs[0]["params"]}
        for key in ["best_val_accuracy", "best_val_loss", "train_eval_accuracy", "train_eval_loss",
                    "generalization_gap_pp", "training_seconds", "total_run_seconds", "best_epoch"]:
            values = [r[key] for r in runs]
            row[key + "_mean"] = float(np.mean(values))
            row[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    save_json(output / "summary.json", summary)
    with open(output / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with open(output / "runs.csv", "w", newline="") as f:
        rows = [{**r["config"], **{k: v for k, v in r.items() if k != "config"}} for r in results]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def test_selected(cfg, args, test_raw, info, output, device):
    tx, ty = test_raw
    array = tx.astype(np.float32) / 255.0
    array = (array - np.asarray(info["mean"], np.float32)[None, :, None, None]) / np.asarray(info["std"], np.float32)[None, :, None, None]
    x = torch.from_numpy(array).contiguous(memory_format=torch.channels_last)
    y = torch.from_numpy(ty)
    test_results = []
    for seed in args.seeds:
        model = CNN(cfg, args.base_width).to(device, memory_format=torch.channels_last)
        run_dir = output / "runs" / f"{cfg.name}_seed{seed}"
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
        stats, pred = evaluate(model, x, y, device, args.batch_size, args.precision, predictions=True)
        np.savez(output / f"test_predictions_seed{seed}.npz", labels=ty, predictions=pred)
        confusion = np.zeros((10, 10), dtype=int)
        np.add.at(confusion, (ty, pred), 1)
        stats.update({"seed": seed, "confusion_matrix": confusion.tolist(),
                      "per_class_accuracy": (confusion.diagonal() / confusion.sum(1)).tolist()})
        test_results.append(stats)
    result = {"selected_configuration": asdict(cfg), "runs": test_results,
              "test_accuracy_mean": float(np.mean([r["accuracy"] for r in test_results])),
              "test_accuracy_sd": float(np.std([r["accuracy"] for r in test_results], ddof=1)) if len(test_results) > 1 else 0.0,
              "test_loss_mean": float(np.mean([r["loss"] for r in test_results])),
              "test_loss_sd": float(np.std([r["loss"] for r in test_results], ddof=1)) if len(test_results) > 1 else 0.0}
    save_json(output / "test_selected.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--base-width", type=int, default=16)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--train-per-class", type=int, default=4500)
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["float32", "bf16"], default="float32")
    parser.add_argument("--configs", nargs="+", help="Subset of configuration names (smoke testing only)")
    args = parser.parse_args()
    if args.epochs < 1 or args.train_per_class < 1 or args.val_per_class < 1:
        parser.error("Epochs and split sizes must be positive")
    if args.train_per_class + args.val_per_class > 5000:
        parser.error("CIFAR-10 has 5,000 training images per class")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This CUDA device does not support bf16. Use float32.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    selected = [c for c in configurations() if not args.configs or c.name in args.configs]
    if not selected or (args.configs and set(args.configs) - {c.name for c in selected}):
        parser.error("Unknown configuration name")
    protocol = {k: v for k, v in vars(args).items() if k not in ("data_dir", "output")}
    protocol.update({"device_used": str(device), "torch_version": torch.__version__,
                     "numpy_version": np.__version__, "python_version": platform.python_version(),
                     "architecture": platform.machine(), "cpu": platform.processor(),
                     "cpu_cores_available": os.cpu_count(), "dataset_md5": DATA_MD5,
                     "augmentation": "none", "optimizer": "Adam", "weight_decay": 0.0,
                     "scheduler": "none", "selection": "highest validation accuracy, then lowest loss",
                     "initialization": "PyTorch default initialization for every activation",
                     "configurations": [asdict(c) for c in selected], "groups": GROUPS,
                     "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise RuntimeError("Existing output uses a different protocol. Choose a new output directory.")
    save_json(protocol_file, protocol)
    data, test_raw, info = prepare_data(args, output)
    save_json(output / "data_info.json", info)
    results = []
    for cfg in selected:
        for seed in args.seeds:
            result = fit_one(cfg, seed, args, data, output, device)
            results.append(result)
            summarize(results, output)  # checkpoint tabular results after every run
    summary = summarize(results, output)
    # The test set plays no role in this decision.
    winner = max(summary, key=lambda r: (r["best_val_accuracy_mean"], -r["best_val_loss_mean"]))
    cfg = next(c for c in selected if c.name == winner["name"])
    test_result = test_selected(cfg, args, test_raw, info, output, device)
    print("Selected:", cfg.name, "test accuracy:", test_result["test_accuracy_mean"], flush=True)


if __name__ == "__main__":
    main()
