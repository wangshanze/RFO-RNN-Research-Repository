import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from exp.config import RESULTS


def plot_gradient():
    previous_style = plt.rcParams.copy()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.labelsize": 20,
                         "axes.linewidth": 1.4, "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "lines.linewidth": 2.2, "legend.fontsize": 18, "legend.frameon": False})
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    files = [(RESULTS / name / "gradient" / "seed_123.pt", name) for name in ["RNN", "GRU", "LSTM"]]
    files += [(RESULTS / "RFO-RNN" / "gradient" / f"alpha_{alpha:.1f}_seed_123.pt", rf"RFO-RNN ($\alpha={alpha}$)") for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]]
    fig, ax = plt.subplots(figsize=(9, 6))
    for color, (path, label) in zip(colors, files):
        data = torch.load(path, map_location="cpu", weights_only=True)
        ax.plot(data["lags"].numpy(), data["gradient_norm"].numpy(), color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("k steps", fontsize=22)
    ax.set_ylabel("g(k)", fontsize=22)
    ax.set_xlim(1, 100)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "gradient_decay_plot.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(previous_style)


if __name__ == "__main__":
    plot_gradient()
