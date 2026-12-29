# Part B (Claude Code): CIFAR-10 CNN ablation study

A CNN that classifies CIFAR-10 images, used to measure how three modelling choices affect performance: **BatchNorm/Dropout**, **number of conv + pooling layers**, and **activation function**.

- `CIFAR10_CNN_Study.ipynb`: the report (executed, with plots, tables, and discussion)
- `cnn_study.py`: data loading, model, training loop
- `build_notebook.py`: generates the notebook; `run_experiments.py`: trains all runs headlessly
- `results/results.json`: metrics and per-epoch history for every run; `figures/`: exported plots

```bash
python3.13 -m venv .venv && .venv/bin/pip install torch torchvision matplotlib pandas jupyter
.venv/bin/python run_experiments.py      # ~1 h on an Apple M3 (14 runs x 20 epochs)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace CIFAR10_CNN_Study.ipynb
```
