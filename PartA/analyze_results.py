"""Create figures and a readable findings report from measured experiment logs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cifar10_study import GROUPS, CLASSES

LABELS = {"reference": "BatchNorm / ReLU", "no_bn_no_dropout": "Neither",
          "dropout_only": "Dropout only", "bn_and_dropout": "BN + Dropout",
          "conv_2": "2 conv", "conv_4": "4 conv", "pool_1": "1 max pool",
          "pool_3": "3 max pools", "leaky_relu": "LeakyReLU", "elu": "ELU", "tanh": "Tanh"}
PALETTE = ["#21618C", "#D68910", "#148F77", "#884EA0"]


def load_results(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted((folder / "runs").glob("*/result.json"))]
    histories = {p.parent.name: json.loads(p.read_text()) for p in sorted((folder / "runs").glob("*/history.json"))}
    return summary, runs, histories


def collect_curve(histories, name, key):
    values = [np.array([r[key] for r in h]) for run, h in histories.items() if run.startswith(name + "_seed")]
    a = np.asarray(values)
    return a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])


def save_plot(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def make_figures(folder="results"):
    folder = Path(folder)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    summary, runs, histories = load_results(folder)
    by = {r["name"]: r for r in summary}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for group, names in GROUPS.items():
        names = [n for n in names if n in by]
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        means = [100 * by[n]["best_val_accuracy_mean"] for n in names]
        errors = [100 * by[n]["best_val_accuracy_sd"] for n in names]
        bars = ax.bar([LABELS[n] for n in names], means, yerr=errors, capsize=5, color=PALETTE[:len(names)])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Best-checkpoint validation accuracy (%)")
        ax.set_title(group.capitalize() + ": mean ± sample SD across three seeds")
        ax.bar_label(bars, labels=[f"{v:.2f} ± {s:.2f}" for v, s in zip(means, errors)], padding=10)
        ax.yaxis.grid(True, alpha=.2)
        ax.set_axisbelow(True)
        save_plot(fig, figures / (group + "_accuracy"))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        for index, name in enumerate(names):
            for ax, key in zip(axes, ["val_accuracy", "val_loss"]):
                mean, sd = collect_curve(histories, name, key)
                factor = 100 if key == "val_accuracy" else 1
                epoch = np.arange(1, len(mean) + 1)
                ax.plot(epoch, factor * mean, label=LABELS[name], color=PALETTE[index])
                ax.fill_between(epoch, factor * (mean - sd), factor * (mean + sd), color=PALETTE[index], alpha=.12)
                ax.set_xlabel("Epoch")
                ax.grid(alpha=.2)
        axes[0].set_ylabel("Validation accuracy (%)")
        axes[1].set_ylabel("Validation cross-entropy loss")
        axes[1].legend(fontsize=9)
        fig.suptitle(group.capitalize() + " learning curves (mean ± sample SD)")
        fig.tight_layout()
        save_plot(fig, figures / (group + "_curves"))

    test_file = folder / "test_selected.json"
    if test_file.exists():
        test = json.loads(test_file.read_text())
        winner = test["selected_configuration"]["name"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for index, (key, title) in enumerate([("train_online_loss", "Training loss during optimization"),
                                            ("val_loss", "Validation loss in evaluation mode")]):
            ax = axes[index]
            mean, sd = collect_curve(histories, winner, key)
            epoch = np.arange(1, len(mean) + 1)
            ax.plot(epoch, mean, color=PALETTE[0])
            ax.fill_between(epoch, mean - sd, mean + sd, color=PALETTE[0], alpha=.15)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Cross-entropy loss")
            ax.grid(alpha=.2)
        fig.suptitle(f"Selected configuration: {winner}")
        fig.tight_layout()
        save_plot(fig, figures / "selected_loss_curves")
        confusion = np.mean([r["confusion_matrix"] for r in test["runs"]], axis=0)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(confusion / 1000, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title("Selected model: test confusion matrix averaged across seeds")
        fig.colorbar(im, ax=ax, label="Fraction within true class")
        fig.tight_layout()
        save_plot(fig, figures / "test_confusion")
    return by


def make_report(folder="results"):
    folder = Path(folder)
    summary, runs, histories = load_results(folder)
    by = {r["name"]: r for r in summary}
    protocol = json.loads((folder / "protocol.json").read_text())
    data = json.loads((folder / "data_info.json").read_text())
    test = json.loads((folder / "test_selected.json").read_text())
    pct = lambda x: f"{100*x:.2f}%"
    pp = lambda x: f"{100*x:+.2f} percentage points"
    ref = by["reference"]
    text = ["# CIFAR-10 CNN modeling study", "",
            "## Scope and method", "",
            f"This report presents the actual Part A runs. "
            f"The experiment used {data['train_size']:,} training images, {data['validation_size']:,} validation images, "
            f"and the standard {data['test_size']:,}-image test set.", "",
            f"Each of the 11 configurations ran for {protocol['epochs']} epochs with seeds {protocol['seeds']}. "
            "A fixed stratified split uses 4,500 training and 500 validation images per class. "
            "Only the training partition determines channel normalization. The experiment uses no augmentation, "
            "Adam with learning rate 0.001, batch size 128, no weight decay, and no learning-rate schedule.", "",
            "The reference contains three 3×3 convolutions with 16, 32, and 64 output channels, "
            "BatchNorm after each convolution, ReLU, and 2×2 max pooling after the first two convolutions. "
            "Global average pooling and a 64-to-10 linear layer produce class logits. "
            "Cross-entropy loss trains the mutually exclusive class labels. "
            "Dropout configurations add Dropout2d(0.2) after every convolution block and Dropout(0.3) before the classifier.", "",
            "For two convolution layers, widths are [32, 64]. For four layers, widths are [16, 32, 64, 64]. "
            "The classifier width stays fixed. Depth changes parameter count and capacity. "
            "Pooling ablations change only the number of early max-pool layers. "
            "Every model retains one final global average pooling operation, which is not included in the max-pool count.", "",
            "The experiment chooses the epoch with highest validation accuracy for each run, breaking ties with lower loss. "
            "It selects the final configuration using mean best-checkpoint validation accuracy across seeds. "
            "Only that selected configuration receives test evaluation. The reported test result averages individual models, "
            "not ensemble predictions.", "", "## Complete results", "",
            "Accuracy and loss refer to each seed's validation-selected checkpoint. ± denotes sample standard deviation across three seeds. "
            "Gap means training accuracy minus validation accuracy in percentage points, with both measured in evaluation mode.", "",
            "| Configuration | Val. accuracy | Val. loss | Train eval. accuracy | Gap (pp) | Parameters | Train time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        text.append(f"| {r['name']} | {100*r['best_val_accuracy_mean']:.2f} ± {100*r['best_val_accuracy_sd']:.2f}% | "
                    f"{r['best_val_loss_mean']:.4f} | {pct(r['train_eval_accuracy_mean'])} | {r['generalization_gap_pp_mean']:.2f} | "
                    f"{r['params']:,} | {r['training_seconds_mean']:.1f} |")
    none, drop, both = by["no_bn_no_dropout"], by["dropout_only"], by["bn_and_dropout"]
    depth = max((by[n] for n in GROUPS["convolution"]), key=lambda r:r["best_val_accuracy_mean"])
    pool = max((by[n] for n in GROUPS["pooling"]), key=lambda r:r["best_val_accuracy_mean"])
    act = max((by[n] for n in GROUPS["activation"]), key=lambda r:r["best_val_accuracy_mean"])
    text += ["", "## Findings", "",
             f"1. **Batch Normalization and Dropout:** BatchNorm alone changes validation accuracy by "
             f"{pp(ref['best_val_accuracy_mean']-none['best_val_accuracy_mean'])} relative to neither. "
             f"Dropout alone changes it by {pp(drop['best_val_accuracy_mean']-none['best_val_accuracy_mean'])}. "
             f"Adding dropout to BatchNorm changes it by {pp(both['best_val_accuracy_mean']-ref['best_val_accuracy_mean'])}. "
             "These conditional differences describe the BN/dropout interaction within this budget.", "",
             f"2. **Convolution depth:** {depth['conv_layers']} convolutions give the highest mean validation accuracy "
             f"in the depth study ({pct(depth['best_val_accuracy_mean'])}). The depth study also changes capacity. "
             "Compare parameter counts and training time before attributing the improvement to layer count alone.", "",
             f"3. **Pooling:** {pool['pool_layers']} max-pool layers give the highest mean validation accuracy "
             f"in the pooling study ({pct(pool['best_val_accuracy_mean'])}). All three pooling configurations have "
             f"{ref['params']:,} trainable parameters. More pooling reduces spatial resolution and can reduce compute.", "",
             f"4. **Activation:** {act['activation']} has the highest mean validation accuracy among the activation choices "
             f"({pct(act['best_val_accuracy_mean'])}). The comparison fixes initialization and learning rate. "
             "It does not establish the best possible performance after separately tuning each activation.", "",
             "## Selected model and test performance", "",
             f"The selected configuration is **{test['selected_configuration']['name']}**. "
             f"Its test accuracy is **{100*test['test_accuracy_mean']:.2f} ± {100*test['test_accuracy_sd']:.2f}%** "
             f"and its test cross-entropy loss is **{test['test_loss_mean']:.4f} ± {test['test_loss_sd']:.4f}**.", "",
             "| Seed | Test accuracy | Test loss |", "|---|---:|---:|"]
    for r in test["runs"]:
        text.append(f"| {r['seed']} | {pct(r['accuracy'])} | {r['loss']:.4f} |")
    text += ["", "## Interpretation and limits", "",
             "This is a short-budget study of a compact CNN. Ten epochs and no augmentation do not establish "
             "converged CIFAR-10 performance. If learning curves continue to improve at epoch 10, a longer run may change the ranking. "
             "Three seeds estimate training variability on one fixed split, not uncertainty over all possible splits. "
             "No statistical significance claim follows from the displayed standard deviations. "
             "The independent depth, pooling, and activation studies share a reference. A model combining all axis winners "
             "requires another experiment because interactions may change the result.", "",
             "Training curves use minibatch metrics while parameters change, with dropout active in dropout runs. "
             "They are not equivalent to training metrics in evaluation mode. The generalization-gap table instead "
             "evaluates the selected checkpoint on the entire training partition with dropout disabled.", "",
             f"The measured environment used PyTorch {protocol['torch_version']}, Python {protocol['python_version']}, "
             f"{protocol['device_used']}, {protocol['threads']} CPU threads, and {protocol['precision']} autocast. "
             "Weights, optimizer state operations, and cross-entropy accumulation use float32. "
             "Timing is the sum of optimization-loop wall time and excludes data download, validation, and plotting. "
             "Hardware, numerical precision, library versions, or concurrency can change runtime and sometimes accuracy.", "",
             "## Direct comparison with Claude Code", "",
             "Compare the same metric on the same partition. The ablation tables use validation accuracy. "
             "The final selected-model result uses test accuracy. Match split indices, normalization, batch size, "
             "seeds, epochs, optimizer, augmentation, architecture, checkpoint policy, and numerical precision. "
             "If any differ, describe the result as a comparison of implementations and training settings. "
             "The experiment cannot isolate the effect of the coding assistant from those changes. "
             "For matching results, subtract this run's percentage accuracy from Claude Code's percentage accuracy "
             "to obtain a difference in percentage points. Compare time only on the same hardware.", "",
             "## Sources", "",
             "- Alex Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*, Chapter 3. "
             "CIFAR dataset and official archive: https://www.cs.toronto.edu/~kriz/cifar.html",
             "- PyTorch BatchNorm2d: https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html",
             "- PyTorch Dropout2d: https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout2d.html",
             "- PyTorch CrossEntropyLoss: https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html",
             "- All performance values come from the accompanying raw run logs."]
    (folder.parent / "FINDINGS.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    args = p.parse_args()
    make_figures(args.results)
    make_report(args.results)
