import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import time
from torch.utils.data import TensorDataset, DataLoader
import random
import os
from model.Caputo_FractionalRNN import Caputo_FractionalRNN
from model.StandardRNN import StandardRNN
from model.LSTMModel import LSTMModel
from model.GRUModel import GRUModel
from model.TransformerModel import Transformer
from model.TransformerxlModel import TransformerXL
from model.InformerModel import InformerModel
from model.utils import count_parameters, set_seed, load_data_to_tensorloader
from model.utils import model_size_in_mb, print_model_info
from model.FractionalRNNFX1Model import FractionalRNN1
from model.FractionalRNNFX2Model import FractionalRNN2
from model.utils import train_model, evaluate_model
import pandas as pd

def search_fornns(model_name = 'Proposed',
                save_name = 'results_MG',
                data_name = 'MG',
                in_len = 7,
                out_len = 0, 
                in_dim = 1 , 
                out_dim = 1):
    set_seed(42)
    input_history_length = in_len
    output_history_length = out_len 

    input_dim = in_dim 
    output_dim = out_dim

    train_loader, X_test, y_test, output_scaler = load_data_to_tensorloader(f"./data/{data_name}.mat", data_name=data_name,batch_size=128, input_len=input_history_length, output_len= output_history_length)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.MSELoss()
    hidden_sizes = [64,]


    if model_name == "Caputo":
        alpha_values = [0.1,0.2, 0.3,0.4, 0.5,0.6, 0.7,0.8, 0.9, 1.0]
        memory_values = [10, 20, 30, 50]
        search_space = [(a, m) for a in alpha_values for m in memory_values]
        param_names = ["alpha", "memory_length"]

    elif model_name == "FX1":
        alpha_values = np.round(np.arange(0.1, 1.1, 0.1), 1)
        search_space = [(a,) for a in alpha_values]
        param_names = ["alpha"]

    elif model_name == "FX2":
        gamma_values = np.round(np.arange(0.1, 1.0, 0.1), 1)
        search_space = [(g,) for g in gamma_values]
        param_names = ["gamma"]

    else:
        raise ValueError("model_name 必须为 'Caputo' / 'FX1' / 'FX2'")   

    print("搜索空间：", search_space)
    print(f"开始 {model_name} 网格搜索...")

    best = {"mse": 1e9, "params": None}
    results = []
    
    for params in search_space:


        if model_name == "Caputo":
            alpha, mem = params
            model = Caputo_FractionalRNN(input_dim, hidden_sizes, output_dim, alpha, mem).to(device)

        elif model_name == "FX1":
            alpha = params[0]
            model = FractionalRNN1(input_dim, hidden_sizes, output_dim, alpha=alpha).to(device)

        elif model_name == "FX2":
            gamma = params[0]
            model = FractionalRNN2(input_dim, hidden_sizes, output_dim, gamma=gamma).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        num_epochs = 100
        best_epoch_loss = 1e30

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            epoch_loss /= len(train_loader)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} Loss={epoch_loss:.6f}")

            if epoch_loss < best_epoch_loss:
                best_epoch_loss = epoch_loss
                best_state = model.state_dict()

        model.load_state_dict(best_state)
        X_test_d = X_test.to(device)
        y_test_d = y_test.to(device)

        _, _, mse, rmse, mae, mape = evaluate_model(
            model,
            model_name,
            X_test_d,
            y_test_d,
            save_name=save_name,
            load_model=False,
            device=device,
            output_scaler=output_scaler
        )


        results.append(list(params) + [mse, rmse, mae, mape])


        if mse < best["mse"]:
            best["mse"] = mse
            best["params"] = params
            best["state"] = best_state


    os.makedirs(f"./{save_name}/grid_search", exist_ok=True)

    csv_path = f"./{save_name}/grid_search/{model_name}_grid_search_results.csv"

    df_cols = param_names + ["mse", "rmse", "mae", "mape"]
    df = pd.DataFrame(results, columns=df_cols)
    df.to_csv(csv_path, index=False)

    best_model_path = f"./{save_name}/best_models/best_{model_name}.pth"
    os.makedirs(f"./{save_name}/best_models", exist_ok=True)
    torch.save(best["state"], best_model_path)
    print(f"最佳模型已保存：{best_model_path}")

    txt_path = f"./{save_name}/grid_search/best_params_{model_name}.txt"
    with open(txt_path, "w") as f:
        f.write(f"Best Model: {model_name}\n")
        for name, value in zip(param_names, best["params"]):
            f.write(f"{name}: {value}\n")
        f.write(f"MSE: {best['mse']:.6f}\n")

    print(f"最佳超参数已保存：{txt_path}")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_choice", type=str, required=True)
    parser.add_argument("--save_name", type=str, default="results")
    parser.add_argument("--data_name", type=str, default="MG")
    parser.add_argument("--in_len", type=int, default=5)
    parser.add_argument("--out_len", type=int, default=0)
    parser.add_argument("--in_dim", type=int, default=1)
    parser.add_argument("--out_dim", type=int, default=1)

    args = parser.parse_args()

    search_fornns(
        model_name=args.model_choice,
        save_name=args.save_name,
        data_name=args.data_name,
        in_len=args.in_len,
        out_len=args.out_len,
        in_dim=args.in_dim,
        out_dim=args.out_dim
    )
