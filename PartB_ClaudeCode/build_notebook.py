"""Builds CIFAR10_CNN_Study.ipynb. Discussion text lives in DISCUSSION below."""

import nbformat as nbf

DISCUSSION = {
    "bn": """
### Discussion — BatchNorm and Dropout

| Variant | Test acc | Train − val gap | What it shows |
|---|---|---|---|
| neither | 85.9% | +4.0 pts | trains fine, but already starts to overfit (val loss 0.42 vs train 0.29) |
| Dropout only | 82.5% | −2.4 pts | **underfits**: the noise from Dropout slows learning, and 20 epochs is not enough time |
| **BN only** | **89.6%** | +4.3 pts | best accuracy; learns fastest (84% val at epoch 10 vs 78% for "neither") |
| BN + Dropout | 88.5% | −0.5 pts | about 1 pt below BN only, but with **no overfitting gap** and the lowest val loss after BN only |

**Batch Normalization gives the biggest improvement within this study (+3.7 pts over "neither").** It normalises
each layer's inputs, which keeps the gradients well scaled. That lets the network train stably with a high
OneCycle learning rate, so it converges faster and further in the same number of epochs.
BN also regularises a little, because every batch has slightly different statistics.

**Dropout acts as a regulariser: it closes the generalisation gap but costs accuracy on this budget.**
With Dropout on, training accuracy (measured with dropout active) falls *below* validation accuracy,
so the model is no longer overfitting. The side effect is slower fitting. With only 20 epochs and data
augmentation already acting as a regulariser, the model gains more from fitting faster than from being
protected against overfitting. Without BN, Dropout underfits badly (−3.4 pts). With BN, it costs about 1 pt.
BN + Dropout is the most *robust* setting: its curves show no train/val divergence, so it may benefit
from a longer schedule, while BN-only's +4.3-pt gap suggests it could start to overfit. Longer training was not tested here.

*Caveat:* each setting was trained once (seed 0). Run-to-run noise on CIFAR-10 is roughly ±0.3 pts,
so a gap of 1 pt or less (BN vs BN+Dropout) is suggestive, not conclusive.
""",
    "depth": """
### Discussion — Number of convolution and pooling layers

| Blocks | Conv / pool layers | Params | Test acc | Time |
|---|---|---|---|---|
| 1 | 2 / 1 | 2.11 M | 78.0% | 130 s |
| 2 | 4 / 2 | 1.12 M | 85.7% | 204 s |
| 3 | 6 / 3 | 0.81 M | 88.5% | 252 s |
| 4 | 8 / 4 | 1.44 M | **89.0%** | 322 s |

**Accuracy rises steadily with depth, but each extra block helps less:** +7.8, +2.8, then +0.6 pts.

* **Depth, not parameter count, is what matters.** The 1-block model has the *most* parameters
  (2.1 M), but almost all of them are in the fully-connected layer that follows a 16×16×32 feature map.
  That layer can memorise pixel patterns, but it cannot build the hierarchy of features that
  stacked convolutions learn (edges → textures → object parts). The 3-block model has 2.6× fewer
  parameters and is 10.5 pts more accurate.
* **Pooling layers grow the receptive field and add translation invariance.** After 1 pool, each unit
  sees only about a 6×6 pixel patch. After 3–4 pools, each unit can "see" the whole object. Pooling also
  shrinks the feature map, so the classifier head gets smaller.
* **The gains level off after 3 blocks.** By then the feature map is 4×4 (and 2×2 after 4 blocks), so
  there is little spatial size left to reduce. The 4th block adds 0.6 pts but costs 28% more
  training time and 77% more parameters. The shallow models also have negative train−val gaps,
  which means they are **underfitting**: they lack capacity, not regularisation.
""",
    "act": """
### Discussion — Activation function

| Activation | Test acc | Val acc @ epoch 5 |
|---|---|---|
| GELU | **89.0%** | 76.7% |
| SiLU / Swish | **89.0%** | 77.2% |
| ReLU (baseline) | 88.5% | 73.7% |
| LeakyReLU(0.1) | 88.3% | 70.6% |
| ELU | 87.5% | 73.9% |
| Tanh | 83.0% | 67.2% |
| Sigmoid | 82.3% | 55.5% |
| Sigmoid, **no BN** | **10.0%** (chance) | 9.4% |

The activations fall into three clear groups:

1. **Smooth, non-saturating (GELU, SiLU): best, about +0.5 pts over ReLU.** Both behave like ReLU for large
   inputs but curve smoothly near zero and pass a small gradient for negative inputs. That gives a
   better-behaved loss surface, and they reach higher accuracy earlier (77% vs 74% at epoch 5).
   They cost a little more to compute (about 8% slower here).
2. **ReLU family (ReLU, LeakyReLU, ELU): within about 1 pt of each other.** With BatchNorm keeping
   the pre-activations centred, "dying ReLU" units are rare, so LeakyReLU's fix for them makes no
   difference. ELU was slightly worse on this run.
3. **Saturating (Tanh, Sigmoid): about 6 pts worse.** Both flatten out for large |x|, where their
   derivatives approach 0, so the gradient shrinks at every layer on the way back
   (the sigmoid's derivative is at most 0.25). They learn much more slowly (Sigmoid is only 55% at
   epoch 5) and are still underfitting at epoch 20 (train acc < val acc).

**The Sigmoid-without-BN run shows the vanishing-gradient problem directly.** With 8 layers of
sigmoid, the gradient reaching the early layers is scaled by about 0.25 per layer (roughly 0.25⁸ ≈ 1.5×10⁻⁵),
and the sigmoid's outputs are all positive and not centred on zero. The loss stayed at ln 10 = 2.303 for all
20 epochs: the network never moved beyond predicting the class prior. **BatchNorm is what made
Sigmoid trainable at all (10% → 82%).** It re-centres the inputs into the sigmoid's steep region
around 0. So the choice of activation function interacts strongly with normalisation.
""",
    "conclusion": """
| Factor | Effect on test accuracy | Takeaway |
|---|---|---|
| **Batch Normalization** | +3.7 pts (85.9 → 89.6); essential for Sigmoid (10 → 82) | a large, consistent gain; speeds up and stabilises training |
| **Dropout** | −1 to −3 pts at 20 epochs, but closes the overfitting gap (+4 → −0.5 pts) | a regulariser; hurt accuracy at the tested budget (longer training not tested) |
| **Depth (conv + pool layers)** | 78.0 → 85.7 → 88.5 → 89.0 as blocks go 1 → 4 | the largest range of any factor; returns diminish after 3 blocks |
| **Activation** | GELU ≈ SiLU > ReLU ≈ LeakyReLU > ELU ≫ Tanh > Sigmoid | use a non-saturating activation; smooth variants give a small extra gain |

**Overall:** depth and BatchNorm matter most. A shallow network cannot build features in a hierarchy,
and without BN, training is slower and less stable. The choice among modern non-saturating activations is a
second-order effect (under 1 pt), while saturating activations cost about 6 pts. Dropout involves a
trade-off: it removed overfitting but slowed convergence, and it lowered accuracy at the 20-epoch budget tested here;
whether it helps with longer training was not tested.

A model combining the best choices (4 blocks + BN + GELU, possibly with lighter Dropout and more epochs)
should beat every single-factor variant here. The next step would be to repeat each run with 3
seeds, which would put error bars on the differences of under 1 pt.
""",
}

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Part B — CIFAR-10 Classification with CNNs (Claude Code)

**Part B** of the assignment: the Part A study implemented with Claude Code. Classify CIFAR-10 images with a CNN, and study how performance changes when we vary:

1. **Batch Normalization and Dropout**
2. **Number of convolution and pooling layers**
3. **Activation function**

**Method.** One baseline CNN, then change *one factor at a time* and keep everything else fixed
(same data split, augmentation, optimizer, learning-rate schedule, epochs, and random seed).
Any change in accuracy then comes from the factor we changed.

| Setting | Value |
|---|---|
| Data | 45,000 train / 5,000 validation (held out from the training set) / 10,000 test |
| Preprocessing | per-channel normalisation; augmentation = random crop (4-px reflect pad) + horizontal flip |
| Optimizer | AdamW, weight decay 5e-4, OneCycle LR schedule (peak 3e-3) |
| Batch size / epochs | 128 / 20 |
| Loss | cross-entropy |
| Hardware | Apple M3 GPU (PyTorch MPS backend) |

All model, data, and training code is in [`cnn_study.py`](cnn_study.py).
Results are cached in `results/results.json`, so re-running this notebook skips experiments that are already finished.
""")

code("""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from cnn_study import (Config, CNN, CLASSES, DEVICE, MEAN, STD, load_cifar10,
                       run_all, load_model, predict, n_params)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print("PyTorch", torch.__version__, "| device:", DEVICE)
""")

md("## 1. Data")
code("""
data = load_cifar10()
(xtr, ytr), (xva, yva), (xte, yte) = data
print(f"train {tuple(xtr.shape)}  val {tuple(xva.shape)}  test {tuple(xte.shape)}")
print("class counts (train):", torch.bincount(ytr.cpu()).tolist())

fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
imgs = (xtr[:400].cpu() * STD + MEAN).clamp(0, 1)
labels = ytr[:400].cpu()
for c in range(10):
    idx = (labels == c).nonzero().flatten()[:2]
    for r in range(2):
        ax = axes[r, c]
        ax.imshow(imgs[idx[r]].permute(1, 2, 0)); ax.axis("off")
        if r == 0: ax.set_title(CLASSES[c], fontsize=9)
plt.suptitle("CIFAR-10 samples (32×32 RGB, 10 balanced classes)"); plt.tight_layout(); plt.show()
""")

md("""
## 2. Baseline architecture

The network is built from **blocks**. Each block is
`Conv3×3 → [BN] → act → Conv3×3 → [BN] → act → MaxPool2×2 → [Dropout]`.
Channel width doubles with each block (32 → 64 → 128 → 256), and the pooling halves the spatial size.
The classifier head is `Flatten → Linear(256) → [BN] → act → [Dropout 0.5] → Linear(10)`.

**Baseline:** 3 blocks (6 conv + 3 pooling layers), BatchNorm **on**, Dropout **on** (0.1/0.2/0.3 after the blocks, 0.5 in the head), ReLU.
""")
code("""
baseline = Config(name="baseline")
print(CNN(baseline))
print(f"\\nparameters: {n_params(CNN(baseline)):,}")
""")

md("""
## 3. Experiments

Every experiment is the baseline with **one** field changed. The baseline itself is part of all three studies.
""")
code("""
B = dict(n_blocks=3, batch_norm=True, dropout=True, activation="relu")  # baseline settings

STUDIES = {
    "BatchNorm & Dropout": [
        Config("no_bn_no_dropout", **{**B, "batch_norm": False, "dropout": False}),
        Config("dropout_only",     **{**B, "batch_norm": False}),
        Config("bn_only",          **{**B, "dropout": False}),
        Config("baseline",         **B),                       # BN + Dropout
    ],
    "Depth (conv + pool layers)": [
        Config("blocks_1", **{**B, "n_blocks": 1}),   # 2 conv, 1 pool
        Config("blocks_2", **{**B, "n_blocks": 2}),   # 4 conv, 2 pool
        Config("baseline", **B),                      # 6 conv, 3 pool
        Config("blocks_4", **{**B, "n_blocks": 4}),   # 8 conv, 4 pool
    ],
    "Activation function": [
        Config("baseline",       **B),                # ReLU
        Config("act_leaky_relu", **{**B, "activation": "leaky_relu"}),
        Config("act_elu",        **{**B, "activation": "elu"}),
        Config("act_gelu",       **{**B, "activation": "gelu"}),
        Config("act_silu",       **{**B, "activation": "silu"}),
        Config("act_tanh",       **{**B, "activation": "tanh"}),
        Config("act_sigmoid",    **{**B, "activation": "sigmoid"}),
        Config("act_sigmoid_no_bn", **{**B, "activation": "sigmoid", "batch_norm": False}),
    ],
}

unique = list({c.name: c for cfgs in STUDIES.values() for c in cfgs}.values())
print(f"{len(unique)} unique training runs")
""")

code("""
results = run_all(unique, data)
""")

code("""
def summary(names):
    rows = []
    for n in names:
        r = results[n]
        rows.append({
            "experiment": n,
            "params": f"{r['params']:,}",
            "train acc": r["history"]["train_acc"][-1],
            "val acc": r["history"]["val_acc"][-1],
            "test acc": r["test_acc"],
            "train−val gap": r["gen_gap"],
            "test loss": r["test_loss"],
            "time (s)": round(r["train_time_s"]),
        })
    return (pd.DataFrame(rows).set_index("experiment").style
            .format({c: "{:.2%}" for c in ["train acc", "val acc", "test acc", "train−val gap"]}
                    | {"test loss": "{:.3f}"})
            .background_gradient(subset=["test acc"], cmap="Greens"))


def curves(names, labels=None, title=""):
    labels = labels or names
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for n, lab in zip(names, labels):
        h = results[n]["history"]; ep = range(1, len(h["val_acc"]) + 1)
        l, = ax[0].plot(ep, h["val_acc"], label=lab, lw=2)
        ax[1].plot(ep, h["train_loss"], color=l.get_color(), ls="--", lw=1.3)
        ax[1].plot(ep, h["val_loss"], color=l.get_color(), lw=2)
    ax[0].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
    ax[1].set(title="Loss (dashed = train, solid = val)", xlabel="epoch", ylabel="cross-entropy")
    ax[0].legend(fontsize=8)
    accs = [results[n]["test_acc"] for n in names]
    bars = ax[2].barh(labels, accs, color=[ax[0].lines[i].get_color() for i in range(len(names))])
    ax[2].bar_label(bars, labels=[f"{a:.1%}" for a in accs], padding=3, fontsize=9)
    ax[2].set(title="Test accuracy", xlim=(min(accs) - 0.1, 1.0)); ax[2].invert_yaxis()
    fig.suptitle(title, fontsize=13, weight="bold"); plt.tight_layout(); plt.show()
""")

md("## 4. Study 1 — Batch Normalization and Dropout")
code("""
names = [c.name for c in STUDIES["BatchNorm & Dropout"]]
curves(names, ["neither", "Dropout only", "BN only", "BN + Dropout"], "Effect of BatchNorm and Dropout")
summary(names)
""")
md(DISCUSSION["bn"])

md("## 5. Study 2 — Number of convolution and pooling layers")
code("""
names = [c.name for c in STUDIES["Depth (conv + pool layers)"]]
curves(names, ["1 block (2 conv, 1 pool)", "2 blocks (4 conv, 2 pool)",
               "3 blocks (6 conv, 3 pool)", "4 blocks (8 conv, 4 pool)"],
       "Effect of depth")
summary(names)
""")
md(DISCUSSION["depth"])

md("## 6. Study 3 — Activation function")
code("""
names = [c.name for c in STUDIES["Activation function"]]
curves(names, ["ReLU", "LeakyReLU(0.1)", "ELU", "GELU", "SiLU/Swish", "Tanh", "Sigmoid", "Sigmoid, no BN"],
       "Effect of activation function")
summary(names)
""")
md(DISCUSSION["act"])

md("## 7. Best model — error analysis")
code("""
best = max(unique, key=lambda c: results[c.name]["best_val_acc"])   # chosen on validation, not test
print(f"best by validation accuracy: {best.name}  (test acc {results[best.name]['test_acc']:.2%})")
model = load_model(best)
pred = predict(model, xte).numpy(); true = yte.cpu().numpy()

cm = np.zeros((10, 10), int)
np.add.at(cm, (true, pred), 1)
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
im = ax[0].imshow(cm, cmap="Blues")
ax[0].set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax[0].set_yticks(range(10), CLASSES)
for i in range(10):
    for j in range(10):
        ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[0].set(title="Confusion matrix (test set)", xlabel="predicted", ylabel="true"); ax[0].grid(False)
per_class = cm.diagonal() / cm.sum(1)
order = np.argsort(per_class)
ax[1].barh([CLASSES[i] for i in order], per_class[order], color="tab:blue")
ax[1].bar_label(ax[1].containers[0], labels=[f"{v:.1%}" for v in per_class[order]], padding=3, fontsize=9)
ax[1].set(title="Per-class test accuracy", xlim=(0.5, 1.02))
plt.tight_layout(); plt.show()

off = cm.copy(); np.fill_diagonal(off, 0)
top = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:5], off.shape))[0]
print("most common confusions:", ", ".join(f"{CLASSES[i]}→{CLASSES[j]} ({off[i, j]})" for i, j in top))
""")

md("""
The best model by validation accuracy is **BN-only (89.6% test)**. Nearly all of its errors are between classes that look alike:
**cat ↔ dog** accounts for 186 of the 1,041 errors, followed by truck → automobile and confusions among the animal classes (bird/cat/deer/frog).
Vehicles (automobile, ship, truck, airplane) score 92–97%. Animals, which vary more in pose and share textures, are hardest, with cat lowest at 76%.
""")

md("## 8. Overall comparison")
code("""
order = sorted(unique, key=lambda c: results[c.name]["test_acc"])
fig, ax = plt.subplots(figsize=(9, 6))
accs = [results[c.name]["test_acc"] for c in order]
colors = ["tab:red" if c.name == "baseline" else "tab:gray" for c in order]
bars = ax.barh([c.name for c in order], accs, color=colors)
ax.bar_label(bars, labels=[f"{a:.2%}" for a in accs], padding=3, fontsize=9)
ax.set(title="Test accuracy of every run (baseline in red)", xlim=(min(accs) - 0.05, 1.0))
plt.tight_layout(); plt.show()
""")

md("## 9. Conclusions\n\n" + DISCUSSION["conclusion"])

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "CIFAR10_CNN_Study.ipynb")
print("wrote CIFAR10_CNN_Study.ipynb")
