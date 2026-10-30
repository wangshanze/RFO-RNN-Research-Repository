import os
from pathlib import Path


ROOT = Path(os.path.relpath(Path(__file__).parent.parent))
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ["RNN", "LSTM", "GRU", "FORNN1", "FORNN2", "Transformer", "Transformer-XL", "Informer", "DMU", "roaRNN", "RFO-RNN"]
DATASETS = {"ETTh": "ETTh.mat", "ECL": "ECL.mat", "Weather": "WTH.mat", "ELD": "ELD.mat"}
INPUT_LENGTHS = [24, 48, 96, 192]
SEEDS = list(range(42, 52))
MG_SEEDS = list(range(5))
MEMORY_LENGTHS = [10, 20, 30, 40, 50]
RFO_SETTINGS = {
    "ETTh": [(0.5, 30, 0.001), (0.4, 50, 0.001), (0.8, 30, 0.001), (0.3, 30, 0.001)],
    "ECL": [(0.9, 50, 0.001), (0.9, 50, 0.001), (0.8, 30, 0.003), (0.8, 30, 0.001)],
    "Weather": [(0.9, 50, 0.001), (0.6, 50, 0.003), (0.5, 50, 0.001), (0.5, 30, 0.001)],
    "ELD": [(0.9, 20, 0.004), (0.3, 20, 0.001), (0.9, 50, 0.002), (0.3, 20, 0.001)],
}
TABLE_NAMES = {24: "table_I_input_24.csv", 48: "table_II_input_48.csv", 96: "table_III_input_96.csv", 192: "table_IV_input_192.csv"}


def model_config(name, dataset, length):
    config = {"name": name, "hidden_sizes": [64], "learning_rate": 0.001}
    if name == "RFO-RNN":
        alpha, memory, rate = RFO_SETTINGS[dataset][INPUT_LENGTHS.index(length)]
        config.update(alpha=alpha, memory_length=memory, learning_rate=rate)
    if name == "FORNN1":
        config.update(alpha=0.8, step=0.01)
    if name == "FORNN2":
        config.update(gamma=0.3)
    if name == "Transformer":
        config.update(d_model=64, num_layers=2, num_heads=4, dim_ff=2048)
    if name == "Transformer-XL":
        config.update(d_model=64, n_heads=4, n_layers=4, d_ff=256, mem_len=20)
    if name == "Informer":
        config.update(d_model=64, n_heads=4, e_layers=2, d_layers=1, d_ff=256)
    if name == "DMU":
        config.update(num_delays=30, dilation=1)
    if name == "roaRNN":
        config.update(rho=3.0, input_length=length)
    return config
