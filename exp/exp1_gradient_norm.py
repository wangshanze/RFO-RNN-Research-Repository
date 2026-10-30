import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

import torch

from exp.common import cpu_state, set_seed
from exp.config import RESULTS
from figure.fig2_gradient_norm import plot_gradient
from model.Caputo_FractionalRNN import Caputo_FractionalRNN
from model.GRUModel import GRUModel
from model.LSTMModel import LSTMModel
from model.StandardRNN import StandardRNN


def gradient_curve(model, device, hidden_size=32, sequence_length=200):
    model.eval()
    x = torch.zeros(1, sequence_length, 1, device=device)
    h = x.new_zeros(1, hidden_size)
    c = x.new_zeros(1, hidden_size)
    states = []
    history = None
    for t in range(sequence_length):
        if isinstance(model, StandardRNN):
            cell = model.rnn_layers[0]
            h = torch.tanh(x[:, t] @ cell.weight_ih_l0.T + h @ cell.weight_hh_l0.T + cell.bias_ih_l0 + cell.bias_hh_l0)
        elif isinstance(model, GRUModel):
            _, h = model.gru_layers[0](x[:, t:t + 1], h.unsqueeze(0))
            h = h.squeeze(0)
        elif isinstance(model, LSTMModel):
            _, (h, c) = model.lstm_layers[0](x[:, t:t + 1], (h.unsqueeze(0), c.unsqueeze(0)))
            h = h.squeeze(0)
            c = c.squeeze(0)
        else:
            h, history = model.cells[0](x[:, t], h, history)
        states.append(h)
    terminal = states[-1].sum()
    gradients = [torch.autograd.grad(terminal, states[-1 - k], retain_graph=True)[0].norm().item() for k in range(1, 101)]
    return torch.tensor(gradients)


def run(resume=False):
    device = torch.device("cpu")
    set_seed(123)
    baselines = {"RNN": StandardRNN(1, [32], 1), "GRU": GRUModel(1, [32], 1), "LSTM": LSTMModel(1, [32], 1)}
    for name, model in baselines.items():
        path = RESULTS / name / "gradient" / "seed_123.pt"
        if resume and path.exists():
            continue
        set_seed(123)
        model = model.to(device)
        values = gradient_curve(model, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": cpu_state(model), "gradient_norm": values,
                    "lags": torch.arange(1, 101), "model": name, "seed": 123,
                    "hidden_size": 32, "sequence_length": 200}, path)
        model.cpu()
        print(f"Gradient analysis: {name}", flush=True)
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        path = RESULTS / "RFO-RNN" / "gradient" / f"alpha_{alpha:.1f}_seed_123.pt"
        if resume and path.exists():
            continue
        set_seed(123)
        model = Caputo_FractionalRNN(1, [32], 1, alpha=alpha, memory_length=150).to(device)
        values = gradient_curve(model, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": cpu_state(model), "gradient_norm": values,
                    "lags": torch.arange(1, 101), "model": "RFO-RNN", "alpha": alpha,
                    "seed": 123, "hidden_size": 32, "sequence_length": 200,
                    "memory_buffer_states": 150, "max_memory_increments": 149}, path)
        del model
        print(f"Gradient analysis: RFO-RNN alpha={alpha}", flush=True)
    plot_gradient()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.resume)


if __name__ == "__main__":
    main()
