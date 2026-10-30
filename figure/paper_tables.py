import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch

from exp.config import DATASETS, INPUT_LENGTHS, MODELS, RESULTS, SEEDS, TABLE_NAMES


def write_tables(records, models=MODELS, datasets=tuple(DATASETS), lengths=INPUT_LENGTHS):
    frame = pd.DataFrame(records)
    for length in lengths:
        rows = []
        for model in [name for name in MODELS if name in models]:
            row = {"Methods": model}
            for dataset in datasets:
                group = frame[(frame["model"] == model) & (frame["dataset"] == dataset) & (frame["input_length"] == length)]
                for metric, label in [("rmse", "RMSE"), ("mae", "MAE")]:
                    values = group[metric].to_numpy(dtype=float)
                    row[f"{dataset} {label}"] = f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"
                row[f"{dataset} Size(MB)"] = f"{group['size_mb'].mean():.4f}"
                row[f"{dataset} Time(s)"] = f"{group['training_seconds'].mean():.4f}"
            rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS / TABLE_NAMES[length], index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    records = []
    for model in MODELS:
        for dataset in DATASETS:
            for length in INPUT_LENGTHS:
                for seed in args.seeds:
                    path = RESULTS / model / dataset / f"input_{length}" / f"seed_{seed}.pt"
                    records.append(torch.load(path, map_location="cpu", weights_only=True)["metrics"])
    write_tables(records)


if __name__ == "__main__":
    main()
