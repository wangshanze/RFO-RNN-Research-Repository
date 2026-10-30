import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch

from exp.common import cpu_state, device_for, set_seed
from exp.config import MEMORY_LENGTHS, MG_SEEDS, RESULTS
from figure.fig3_fig4_convergence import plot_convergence
from figure.fig5_memory_sensitivity import plot_sensitivity
from model.learnable_convergence import Caputo_FractionalRNN as ConvergenceRNN
from model.learnable_rfo_memory import LearnableRFOMemory


def mackey_glass(constant_initial=True):
    series = np.full(1017, 1.2) if constant_initial else np.zeros(1017)
    series[:17] = 1.2
    for t in range(17, 1016):
        delayed = series[t - 17]
        series[t + 1] = series[t] + 0.2 * delayed / (1 + delayed ** 10) - 0.1 * series[t]
    return series[17:]


def training_windows(series, length, targets, device):
    x = torch.tensor(np.stack([series[t - length:t] for t in targets]), dtype=torch.float32, device=device).unsqueeze(-1)
    y = torch.tensor(series[targets, None], dtype=torch.float32, device=device)
    return x, y


def train_setting(model, alpha_raw, x, y, seed, length, memory, epochs, folder, variant, targets):
    optimizer = torch.optim.Adam([
        {"params": [p for p in model.parameters() if p is not alpha_raw], "lr": 0.001},
        {"params": [alpha_raw], "lr": 0.2},
    ])
    initial_alpha = float(alpha_raw.sigmoid().detach().reshape(-1)[0])
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x).reshape_as(y)
        loss = torch.nn.functional.mse_loss(prediction, y)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "alpha": float(alpha_raw.sigmoid().detach().reshape(-1)[0])})
    model.eval()
    with torch.no_grad():
        errors = model(x).reshape_as(y) - y
        metrics = {"rmse": float(errors.square().mean().sqrt()), "mae": float(errors.abs().mean()),
                   "initial_alpha": initial_alpha, "final_alpha": float(alpha_raw.sigmoid().reshape(-1)[0])}
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": cpu_state(model), "metrics": metrics,
                "model_config": {"variant": variant, "seed": seed, "hidden_size": 32,
                                 "memory_length": memory, "input_length": length, "epochs": epochs,
                                 "weight_learning_rate": 0.001, "alpha_learning_rate": 0.2,
                                 "target_indices": torch.tensor(targets), "prediction_horizon": 1}},
               folder / f"seed_{seed}.pt")
    pd.DataFrame(history).to_csv(folder / f"training_loss_seed_{seed}.csv", index=False)
    print(f"Mackey-Glass input={length} L={memory} seed={seed}: alpha={metrics['final_alpha']:.6f}", flush=True)


def run(epochs=800, device="auto", resume=False, part="all"):
    device = device_for(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if part in ["all", "convergence"]:
        series = mackey_glass(constant_initial=False)
        generator = torch.Generator().manual_seed(123)
        targets = (torch.randperm(len(series) - 20, generator=generator)[:128] + 20).numpy()
        x, y = training_windows(series, 20, targets, device)
        folder = RESULTS / "RFO-RNN" / "MackeyGlass" / "convergence" / "input_20" / "memory_30"
        for seed in MG_SEEDS:
            if resume and (folder / f"seed_{seed}.pt").exists():
                continue
            set_seed(seed)
            model = ConvergenceRNN(1, 32, 1, memory_length=30).to(device)
            train_setting(model, model.cell.alpha_raw, x, y, seed, 20, 30, epochs, folder, "convergence", targets)
            del model
        plot_convergence()
    if part in ["all", "sensitivity"]:
        series = mackey_glass()
        generator = torch.Generator().manual_seed(123)
        targets = (torch.randperm(len(series) - 150, generator=generator)[:128] + 150).numpy()
        for length in [60, 100, 150]:
            x, y = training_windows(series, length, targets, device)
            for memory in MEMORY_LENGTHS:
                folder = RESULTS / "RFO-RNN" / "MackeyGlass" / "sensitivity" / f"input_{length}" / f"memory_{memory}"
                for seed in MG_SEEDS:
                    if resume and (folder / f"seed_{seed}.pt").exists():
                        continue
                    set_seed(seed)
                    model = LearnableRFOMemory([seed], memory).to(device)
                    train_setting(model, model.alpha_raw, x, y, seed, length, memory, epochs, folder, "sensitivity", targets)
                    del model
            plot_sensitivity(length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--part", choices=["all", "convergence", "sensitivity"], default="all")
    args = parser.parse_args()
    run(args.epochs, args.device, args.resume, args.part)


if __name__ == "__main__":
    main()
