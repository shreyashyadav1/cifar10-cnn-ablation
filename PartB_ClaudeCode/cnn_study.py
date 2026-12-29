"""CIFAR-10 CNN ablation study: BatchNorm/Dropout, depth, activation function.

All data lives on the accelerator as tensors and augmentation (random crop +
horizontal flip) is done on-device, which is much faster than a DataLoader on
Apple-silicon MPS.
"""

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

DEVICE = (torch.device("mps") if torch.backends.mps.is_available()
          else torch.device("cuda") if torch.cuda.is_available()
          else torch.device("cpu"))

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


# --------------------------------------------------------------------------- data
def load_cifar10(root="data", val_size=5000, seed=0):
    """Return normalised (train, val, test) tensors on DEVICE."""
    def to_tensors(ds):
        x = torch.tensor(ds.data).permute(0, 3, 1, 2).float().div(255)
        y = torch.tensor(ds.targets)
        return (x - MEAN) / STD, y

    train = torchvision.datasets.CIFAR10(root, train=True, download=True)
    test = torchvision.datasets.CIFAR10(root, train=False, download=True)
    x, y = to_tensors(train)
    xt, yt = to_tensors(test)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    put = lambda a: a.to(DEVICE)
    return ((put(x[tr_idx]), put(y[tr_idx])),
            (put(x[val_idx]), put(y[val_idx])),
            (put(xt), put(yt)))


def augment(x):
    """Random 32x32 crop from a 4-px reflect-padded image + random h-flip."""
    n = x.shape[0]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dx, dy = np.random.randint(0, 9, size=2)  # one offset per batch is cheap
    x = padded[:, :, dy:dy + 32, dx:dx + 32]
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)


# -------------------------------------------------------------------------- model
@dataclass
class Config:
    name: str
    n_blocks: int = 3            # each block = 2 conv layers + 1 max-pool
    batch_norm: bool = True
    dropout: bool = True
    activation: str = "relu"
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 5e-4
    seed: int = 0


class CNN(nn.Module):
    WIDTHS = (32, 64, 128, 256, 512)

    def __init__(self, cfg: Config):
        super().__init__()
        act = ACTIVATIONS[cfg.activation]
        layers, c_in = [], 3
        for i in range(cfg.n_blocks):
            c = self.WIDTHS[i]
            for _ in range(2):
                layers.append(nn.Conv2d(c_in, c, 3, padding=1, bias=not cfg.batch_norm))
                if cfg.batch_norm:
                    layers.append(nn.BatchNorm2d(c))
                layers.append(act())
                c_in = c
            layers.append(nn.MaxPool2d(2))
            if cfg.dropout:
                layers.append(nn.Dropout(0.1 + 0.1 * i))  # deeper = more dropout
        self.features = nn.Sequential(*layers)

        spatial = 32 // (2 ** cfg.n_blocks)
        head = [nn.Flatten(), nn.Linear(c_in * spatial * spatial, 256, bias=not cfg.batch_norm)]
        if cfg.batch_norm:
            head.append(nn.BatchNorm1d(256))
        head.append(act())
        if cfg.dropout:
            head.append(nn.Dropout(0.5))
        head.append(nn.Linear(256, 10))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), bs):
        out = model(x[i:i + bs])
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(x), correct / len(x)


@torch.no_grad()
def predict(model, x, bs=1000):
    model.eval()
    return torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)]).cpu()


def train(cfg: Config, data, verbose=True):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    (xtr, ytr), (xva, yva), (xte, yte) = data

    model = CNN(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * ((len(xtr) + cfg.batch_size - 1) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr * 3, total_steps=steps)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=DEVICE)
        tot_loss, tot_correct = 0.0, 0
        for i in range(0, len(xtr), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = augment(xtr[idx]), ytr[idx]
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.detach() * len(idx)
            tot_correct += (out.argmax(1) == yb).sum()
        hist["train_loss"].append(tot_loss.item() / len(xtr))
        hist["train_acc"].append(tot_correct.item() / len(xtr))
        vl, va = evaluate(model, xva, yva)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if verbose:
            print(f"  [{cfg.name}] ep {ep + 1:2d}/{cfg.epochs}  "
                  f"train {hist['train_acc'][-1]:.3f}  val {va:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    test_loss, test_acc = evaluate(model, xte, yte)
    result = {
        "config": asdict(cfg),
        "params": n_params(model),
        "train_time_s": time.time() - t0,
        "history": hist,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "best_val_acc": max(hist["val_acc"]),
        "gen_gap": hist["train_acc"][-1] - hist["val_acc"][-1],
    }
    return model, result


def run_all(configs, data, results_path="results/results.json", models_dir="results/models"):
    """Train every config, caching results so re-runs skip finished experiments."""
    results_path, models_dir = Path(results_path), Path(models_dir)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    for cfg in configs:
        if cfg.name in results and results[cfg.name]["config"] == asdict(cfg):
            print(f"[cached] {cfg.name}: test acc {results[cfg.name]['test_acc']:.4f}")
            continue
        print(f"[train] {cfg.name}")
        model, res = train(cfg, data)
        results[cfg.name] = res
        torch.save(model.state_dict(), models_dir / f"{cfg.name}.pt")
        results_path.write_text(json.dumps(results, indent=1))
        print(f"  -> test acc {res['test_acc']:.4f}, {res['train_time_s']:.0f}s")
    return results


def load_model(cfg: Config, models_dir="results/models"):
    model = CNN(cfg).to(DEVICE)
    model.load_state_dict(torch.load(Path(models_dir) / f"{cfg.name}.pt", map_location=DEVICE))
    return model.eval()
