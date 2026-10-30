import random
import time

import numpy as np
import pandas as pd
import scipy.io
import torch
from sklearn.preprocessing import MinMaxScaler

from exp.config import DATA, DATASETS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(name):
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_forecasting_data(dataset, length, device):
    raw = scipy.io.loadmat(DATA / DATASETS[dataset])
    inputs = raw["u"][:3500]
    targets = raw["y"][:3500]
    input_scaler = MinMaxScaler().fit(inputs)
    target_scaler = MinMaxScaler().fit(targets)
    u = input_scaler.transform(inputs)
    y = target_scaler.transform(targets)
    windows = np.lib.stride_tricks.sliding_window_view(u, length, axis=0).transpose(0, 2, 1)[:-1]
    x = torch.tensor(np.ascontiguousarray(windows), dtype=torch.float32, device=device)
    y = torch.tensor(y[length:], dtype=torch.float32, device=device)
    split = int(len(x) * 0.7)
    normalization = {
        "input_scale": torch.tensor(input_scaler.scale_),
        "input_min": torch.tensor(input_scaler.min_),
        "target_scale": torch.tensor(target_scaler.scale_),
        "target_min": torch.tensor(target_scaler.min_),
        "series_rows": len(inputs),
        "split_index": split,
    }
    return x[:split], y[:split], x[split:], y[split:], target_scaler, normalization


def fit(model, x, y, epochs, learning_rate, batch_size=128, validation=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    best_loss = float("inf")
    synchronize(x.device)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(x), device=x.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        training_loss = total / len(x)
        record = {"epoch": epoch, "train_mse": training_loss}
        score = training_loss
        if validation is not None:
            model.eval()
            vx, vy = validation
            with torch.no_grad():
                prediction = torch.cat([model(batch) for batch in vx.split(batch_size)])
                score = float(torch.nn.functional.mse_loss(prediction, vy))
            record["validation_mse"] = score
        history.append(record)
        if score < best_loss:
            best_loss = score
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    synchronize(x.device)
    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch, best_loss, seconds


def evaluate(model, x, y, scaler):
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(batch) for batch in x.split(128)]).cpu().numpy()
    predictions = scaler.inverse_transform(predictions)
    truth = scaler.inverse_transform(y.cpu().numpy())
    errors = predictions.astype(np.float64) - truth.astype(np.float64)
    return {"rmse": float(np.sqrt(np.mean(errors ** 2))), "mae": float(np.mean(np.abs(errors)))}


def cpu_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}
