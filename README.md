# CIFAR-10 CNN ablation study

CSYE7380 (Theory & Practical Applications of AI Generative Models, Northeastern University, Fall 2026) CNN assignment: classify CIFAR-10 images with a CNN and measure how three choices change performance, changing one at a time:

1. Batch Normalization and Dropout
2. Number of convolution and pooling layers
3. Activation function

The assignment had two parts built independently: **Part A** and **Part B (Claude Code)**, then compared in the slides.

| Path | What it is |
|---|---|
| `CNN_Claude_Assignment.pdf` / `.pptx` | Slides comparing both parts |
| `PartA/` | 11 configurations × 3 seeds, 10 epochs each: `CIFAR10_CNN_Study.ipynb`, `cifar10_study.py`, `FINDINGS.md`, `results/` |
| `PartB_ClaudeCode/` | 14 runs × 20 epochs with augmentation and a OneCycle schedule: `CIFAR10_CNN_Study.ipynb` (+ `.html`), `cnn_study.py`, `run_experiments.py`, `results/`, `figures/` |

## Results

**Part A** (small network, 10 epochs, mean of 3 seeds). Four conv layers gave the best validation accuracy (71.95%); that model scores **71.84 ± 0.36%** on the test set. BatchNorm alone added 7.3 points over neither; Dropout lowered accuracy at this short budget. Full table in `PartA/FINDINGS.md`.

**Part B** (wider network, 20 epochs, augmentation):

| Factor | Effect on test accuracy |
|---|---|
| Batch Normalization | +3.7 points (85.9 → 89.6); essential for Sigmoid (10 → 82) |
| Dropout | −1 to −3 points at 20 epochs, but closes the overfitting gap |
| Depth (blocks 1 → 4) | 78.0 → 85.7 → 88.5 → 89.0, the largest effect; gains shrink after 3 blocks |
| Activation | GELU ≈ SiLU > ReLU ≈ LeakyReLU > ELU ≫ Tanh > Sigmoid |

Both parts agree: depth and BatchNorm matter most, the choice among modern non-saturating activations matters little, and Dropout trades accuracy for less overfitting at short training budgets.

## Run it

**Part A** (Python 3.12+):

```bash
cd PartA
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python cifar10_study.py --data-dir data --output rerun_results --epochs 10 --seeds 42 123 2026 --batch-size 128 --device cpu
python analyze_results.py --results rerun_results
```

**Part B:** see `PartB_ClaudeCode/README.md`.

CIFAR-10 is downloaded by the scripts (Part A checks its published MD5) and is not stored here.
