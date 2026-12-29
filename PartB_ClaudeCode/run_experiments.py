"""Train all experiments headlessly, using the exact configs from the notebook."""
import matplotlib
matplotlib.use("Agg")
import nbformat

nb = nbformat.read("CIFAR10_CNN_Study.ipynb", as_version=4)
ns = {}
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    exec(cell.source.replace("plt.show()", "plt.close('all')"), ns)
    if cell.source.startswith("results = run_all"):
        break
