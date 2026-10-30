import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from exp.config import MG_SEEDS, RESULTS


def plot_convergence():
    folder = RESULTS / "RFO-RNN" / "MackeyGlass" / "convergence" / "input_20" / "memory_30"
    curves = {seed: pd.read_csv(folder / f"training_loss_seed_{seed}.csv") for seed in MG_SEEDS}
    alpha_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    loss_colors = ["#e69f00", "#56b4e9", "#009e73", "#f0e442", "#7f7f7f"]
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    for column, label, filename, colors, location in [
        ("alpha", r"Learned $\alpha$", "alpha_convergence_mackey_glass.png", alpha_colors, "lower right"),
        ("train_mse", "Training Loss", "training_loss_mackey_glass.png", loss_colors, "upper right"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for index, seed in enumerate(MG_SEEDS):
            curve = curves[seed]
            ax.plot(range(len(curve)), curve[column], label=f"Seed {seed}", linewidth=2,
                    color=colors[index], linestyle=styles[index] if column == "alpha" else "-")
        ax.set_xlabel("Epoch", fontsize=18)
        ax.set_ylabel(label, fontsize=18)
        ax.tick_params(labelsize=18)
        if column == "train_mse":
            ax.set_ylim(0, 1)
        ax.legend(fontsize=16, loc=location, frameon=True)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(RESULTS / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    plot_convergence()
