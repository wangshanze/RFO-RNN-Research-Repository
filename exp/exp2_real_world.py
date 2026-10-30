import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import pandas as pd
import torch

from exp.common import cpu_state, device_for, evaluate, fit, load_forecasting_data, set_seed
from exp.config import DATASETS, INPUT_LENGTHS, MODELS, RESULTS, ROOT, SEEDS, model_config
from figure.paper_tables import write_tables
from model.factory import make_model


def run(models=MODELS, datasets=tuple(DATASETS), lengths=INPUT_LENGTHS, seeds=SEEDS, epochs=100, device="auto", resume=False, search=False):
    device = device_for(device)
    full_run = (set(models) == set(MODELS) and set(datasets) == set(DATASETS)
                and set(lengths) == set(INPUT_LENGTHS) and list(seeds) == SEEDS and epochs == 100)
    output = RESULTS if full_run else ROOT / "results_single"
    records = []
    for name in models:
        for dataset in datasets:
            for length in lengths:
                x_train, y_train, x_test, y_test, scaler, normalization = load_forecasting_data(dataset, length, device)
                config = model_config(name, dataset, length)
                if search:
                    from exp.parameter_search import select_config
                    config = select_config(config, x_train, y_train, length, epochs)
                for seed in seeds:
                    folder = output / name / dataset / f"input_{length}"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"seed_{seed}.pt"
                    if resume and path.exists():
                        records.append(torch.load(path, map_location="cpu", weights_only=True)["metrics"])
                        continue
                    set_seed(seed)
                    model = make_model(config, x_train.shape[-1], y_train.shape[-1], length).to(device)
                    history, best_epoch, _, seconds = fit(model, x_train, y_train, epochs, config["learning_rate"])
                    metrics = evaluate(model, x_test, y_test, scaler)
                    metrics.update(model=name, dataset=dataset, input_length=length, seed=seed,
                                   best_epoch=best_epoch, epochs=epochs, training_seconds=seconds,
                                   size_mb=sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad) / 1024 ** 2)
                    checkpoint = {"state_dict": cpu_state(model), "model_config": config,
                                  "input_dim": x_train.shape[-1], "output_dim": y_train.shape[-1],
                                  "normalization": normalization, "metrics": metrics}
                    torch.save(checkpoint, path)
                    if not full_run:
                        pd.DataFrame([metrics]).to_csv(folder / f"metrics_seed_{seed}.csv", index=False)
                    history.to_csv(folder / f"training_loss_seed_{seed}.csv", index=False)
                    records.append(metrics)
                    print(f"{name} {dataset} input={length} seed={seed}: RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}", flush=True)
                    del model, checkpoint
                del x_train, y_train, x_test, y_test
    if full_run:
        write_tables(records, MODELS, tuple(DATASETS), lengths)
    else:
        frame = pd.DataFrame(records)
        for (name, dataset, length), group in frame.groupby(["model", "dataset", "input_length"], sort=False):
            summary = {"model": name, "dataset": dataset, "input_length": length,
                       "runs": len(group), "rmse_mean": group["rmse"].mean(),
                       "rmse_std": group["rmse"].std(ddof=1), "mae_mean": group["mae"].mean(),
                       "mae_std": group["mae"].std(ddof=1), "size_mb": group["size_mb"].mean(),
                       "training_seconds_mean": group["training_seconds"].mean()}
            folder = output / name / dataset / f"input_{length}"
            pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--input-lengths", nargs="+", type=int, choices=INPUT_LENGTHS, default=INPUT_LENGTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    run(args.models, args.datasets, args.input_lengths, args.seeds, args.epochs, args.device, args.resume, args.search)


if __name__ == "__main__":
    main()
