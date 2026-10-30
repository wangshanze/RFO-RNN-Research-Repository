import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from exp.config import MEMORY_LENGTHS, MG_SEEDS, RESULTS


def plot_sensitivity(input_length):
    folder = RESULTS / "RFO-RNN" / "MackeyGlass" / "sensitivity" / f"input_{input_length}"
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    markers = ["o", "^", "s", "D", "v"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for index, seed in enumerate(MG_SEEDS):
        values = []
        for memory in MEMORY_LENGTHS:
            data = torch.load(folder / f"memory_{memory}" / f"seed_{seed}.pt", map_location="cpu", weights_only=True)
            values.append(data["metrics"]["final_alpha"])
        ax.plot(MEMORY_LENGTHS, values, color=colors[index], marker=markers[index], linewidth=1.8,
                markersize=7, label=f"Seed {seed}")
    ax.set_xlabel(r"Memory Length $L$", fontsize=18)
    ax.set_ylabel(r"Final Learned $\alpha$", fontsize=18)
    ax.set_title(f"Input Length = {input_length}", fontsize=18)
    ax.set_xticks(MEMORY_LENGTHS)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=18)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=13, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(RESULTS / f"memory_length_sensitivity_input_{input_length}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-lengths", nargs="+", type=int, choices=[60, 100, 150], default=[60, 100, 150])
    args = parser.parse_args()
    for length in args.input_lengths:
        plot_sensitivity(length)


if __name__ == "__main__":
    main()
