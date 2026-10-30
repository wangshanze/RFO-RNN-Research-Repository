# RFO-RNN: Residual Fractional-Order Recurrent Neural Network

This repository is the official implementation and experiment code for RFO-RNN. RFO-RNN builds a history memory term from Caputo fractional-order differences and adds it to the standard recurrent hidden state together with an input residual, allowing the model to capture long-range dependencies in single-step forecasting tasks.

The repository also provides a **unified benchmark of 11 models**, **multi-seed experiments**, and **figure/table export scripts**, so the full set of results can be reproduced with a single command.

## 1. Key Features 💡

- **Fractional-order memory**: explicitly aggregates historical hidden states using Caputo fractional-order difference weights
- **Residual connection**: adds an input projection residual to the hidden state update, easing optimization of deep recurrent networks
- **Unified model factory**: `model/factory.py` constructs all 11 models from a configuration dictionary
- **Complete benchmark**: 4 datasets × 4 input lengths × 10 random seeds × 11 models
- **Three experiment suites**: gradient decay analysis, real-world benchmarking, and fractional-order/memory-length analysis
- **One-command reproduction**: `exp/run_all.py` runs all experiments and automatically exports figures and tables
- **Resumable runs**: every experiment supports `--resume`, skipping checkpoints that already exist

## 2. Project Structure 📁

```
RFO-RNN-Research-Repository/
├── data/                              # Datasets
│   ├── ECL.mat                        # Electricity Consuming Load
│   ├── ELD.mat                        # Electricity Load Demand
│   ├── ETTh.mat                       # Electricity Transformer Temperature
│   ├── WTH.mat                        # Weather
│   ├── ETTh1.csv                      # CSV version of ETT (not read directly by current scripts)
│   └── MG.mat / MG2.mat / MG3.mat     # Mackey-Glass data (Experiment 3 generates it analytically)
├── model/                             # Model implementations
│   ├── Caputo_FractionalRNN.py        # RFO-RNN (main model)
│   ├── FractionalRNNFX1Model.py       # FORNN1 (Adams–Bashforth–Moulton fractional solver)
│   ├── FractionalRNNFX2Model.py       # FORNN2 (Grünwald–Letnikov memory)
│   ├── StandardRNN.py                 # Standard RNN
│   ├── LSTMModel.py                   # LSTM
│   ├── GRUModel.py                    # GRU
│   ├── TransformerModel.py            # Transformer
│   ├── TransformerxlModel.py          # Transformer-XL
│   ├── InformerModel.py               # Informer
│   ├── dmu.py                         # DMU (Delayed Memory Unit)
│   ├── roarnn.py                      # roaRNN (orthogonal-filter recurrent network)
│   ├── learnable_convergence.py       # RFO-RNN with learnable α (Experiment 3)
│   ├── learnable_rfo_memory.py        # Parallel multi-memory-length variant (Experiment 3)
│   ├── server_benchmarks.py           # Self-contained reference implementations (PaperRFORNN / FractionalABM / FractionalGL)
│   └── factory.py                     # Unified model construction entry point
├── exp/                               # Experiment scripts
│   ├── config.py                      # Global config: models, datasets, input lengths, seeds, hyperparameters
│   ├── common.py                      # Data loading, training, evaluation, seeding, device selection
│   ├── exp1_gradient_norm.py          # Experiment 1: gradient decay
│   ├── exp2_real_world.py             # Experiment 2: real-world benchmark
│   ├── exp3_fractional_order.py       # Experiment 3: fractional order and memory length analysis
│   ├── parameter_search.py            # Optional grid search
│   └── run_all.py                     # Reproduce all experiments in one command
├── figure/                            # Plotting and table export
│   ├── Neural.png                     # Architecture diagram
│   ├── fig1_architecture.py           # Export the architecture diagram
│   ├── fig2_gradient_norm.py          # Gradient decay curves
│   ├── fig3_fig4_convergence.py       # α convergence and training loss curves
│   ├── fig5_memory_sensitivity.py     # Memory-length sensitivity
│   └── paper_tables.py                # Generate paper table CSVs
├── results/                           # Run outputs (checkpoints, curves, tables, figures)
├── requirements.txt                   # Python dependencies
└── README.md
```

## 3. Installation 🛠️

Python 3.9+ is required. A Conda environment is recommended.

```bash
pip install -r requirements.txt
```

Dependencies:

```
numpy>=1.24,<2
pandas>=1.5
scipy>=1.10
scikit-learn>=1.2
torch>=2.3
matplotlib>=3.7
```

> GPU is optional. Scripts detect CUDA automatically via `--device auto`; `cpu` or `cuda` can also be specified explicitly.

## 4. Quick Start 🚀

### 4.1 Reproduce All Experiments

```bash
python exp/run_all.py --device auto
```

Available options:

| Option | Description |
|--------|-------------|
| `--device {auto,cpu,cuda}` | Execution device, default `auto` |
| `--resume` | Skip existing checkpoints and continue unfinished experiments |
| `--search` | Run inner-validation grid search per model in Experiment 2 (significantly slower) |

`run_all.py` executes in order: export architecture diagram → Experiment 1 (gradient decay) → Experiment 2 (real-world benchmark) → Experiment 3 (fractional-order analysis).

### 4.2 Run a Single Experiment

```bash
# Experiment 1: gradient decay (CPU is sufficient)
python exp/exp1_gradient_norm.py

# Experiment 2: real-world benchmark (subset of models/datasets/lengths/seeds is allowed)
python exp/exp2_real_world.py \
    --models RFO-RNN GRU LSTM \
    --datasets ECL ETTh \
    --input-lengths 24 96 \
    --seeds 42 43 \
    --epochs 100 \
    --device cuda

# Experiment 3: fractional-order analysis (run one part at a time)
python exp/exp3_fractional_order.py --part convergence   # α convergence
python exp/exp3_fractional_order.py --part sensitivity   # memory-length sensitivity
```

> Only the "full configuration" (all 11 models × 4 datasets × 4 lengths × seeds 42–51 × 100 epochs) writes to `results/` and produces paper tables. Partial runs write to `results_single/` to avoid polluting the official results.

### 4.3 Regenerate Figures and Tables

Given existing checkpoints, figures can be redrawn independently:

```bash
python figure/fig1_architecture.py
python figure/fig2_gradient_norm.py
python figure/fig3_fig4_convergence.py
python figure/fig5_memory_sensitivity.py
python figure/paper_tables.py
```

## 5. Model List 🔍

| Config name | Implementation | Description |
|-------------|----------------|-------------|
| `RFO-RNN` | `Caputo_FractionalRNN` | Proposed method: Caputo fractional memory + residual |
| `FORNN1` | `FractionalRNN1` | Fractional RNN based on the Adams–Bashforth–Moulton solver |
| `FORNN2` | `FractionalRNN2` | Fractional RNN based on Grünwald–Letnikov coefficients |
| `RNN` | `StandardRNN` | Standard recurrent neural network |
| `LSTM` | `LSTMModel` | Long short-term memory network |
| `GRU` | `GRUModel` | Gated recurrent unit |
| `Transformer` | `Transformer` | Standard Transformer encoder |
| `Transformer-XL` | `TransformerXL` | Transformer-XL with segment memory |
| `Informer` | `InformerModel` | Informer long-sequence forecasting model |
| `DMU` | `DMU` | Delayed Memory Unit |
| `roaRNN` | `RoaRNN` | Orthogonal-filter recurrent network (ρ=3.0) |

## 6. Experiments 📊

### 6.1 Experiment 1: Gradient Decay (`exp1_gradient_norm.py`)

- Builds a zero-input sequence of length 200 with hidden size 32
- Compares RNN / GRU / LSTM against RFO-RNN with α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}
- Computes the gradient norm `g(k)` of the final hidden state with respect to hidden states 1–100 steps earlier
- Outputs: `results/{RNN,GRU,LSTM}/gradient/seed_123.pt`, `results/RFO-RNN/gradient/alpha_*.pt`, and `results/gradient_decay_plot.pdf`

### 6.2 Experiment 2: Real-World Benchmark (`exp2_real_world.py`)

- 11 models × 4 datasets × input lengths {24, 48, 96, 192} × seeds {42…51}
- Each configuration is trained for 100 epochs (Adam, batch size 128); the checkpoint with the lowest training loss is kept
- Records RMSE, MAE, best epoch, training time, and model size
- Outputs: `results/{model}/{dataset}/input_{length}/seed_{seed}.pt` and `training_loss_seed_{seed}.csv`
- Summary tables: `results/table_I_input_24.csv`, `table_II_input_48.csv`, `table_III_input_96.csv`, `table_IV_input_192.csv`

> RMSE/MAE in the tables are mean ± standard deviation over 10 seeds; model size (MB) and mean training time (seconds) are reported as well.

### 6.3 Experiment 3: Fractional-Order Analysis (`exp3_fractional_order.py`)

Based on an analytically generated Mackey–Glass sequence, with a single-step prediction task:

- **α convergence** (`--part convergence`): α is a learnable parameter (sigmoid-parameterized), with input length 20, memory length 30, 5 seeds, and 800 epochs
  - Outputs `results/alpha_convergence_mackey_glass.png` and `results/training_loss_mackey_glass.png`
- **Memory-length sensitivity** (`--part sensitivity`): memory length L ∈ {10, 20, 30, 40, 50}, input length ∈ {60, 100, 150}
  - Outputs `results/memory_length_sensitivity_input_{60,100,150}.png`

The corresponding checkpoints are stored under `results/RFO-RNN/MackeyGlass/`.

## 7. Data and Metrics 📈

### 7.1 Datasets

| Config name | File | Domain |
|-------------|------|--------|
| `ETTh` | `data/ETTh.mat` | Electric transformer temperature |
| `ECL` | `data/ECL.mat` | Electricity consuming load |
| `Weather` | `data/WTH.mat` | Meteorology |
| `ELD` | `data/ELD.mat` | Electricity load demand |

### 7.2 Data Processing

- Reads `u` (input) and `y` (target) from each `.mat` file, taking the first 3500 rows
- Applies MinMax normalization to inputs and targets separately
- Builds samples with a sliding window and splits temporally into 70% / 30% train/test
- Input lengths (history windows): 24 / 48 / 96 / 192; **prediction horizon is fixed at 1 step**

### 7.3 Metrics

- **RMSE**: root mean squared error
- **MAE**: mean absolute error

Metrics are computed on the original scale after inverse normalization.

## 8. Output Structure 📂

```
results/
├── {model}/{dataset}/input_{length}/
│   ├── seed_{seed}.pt                 # Checkpoint (state_dict, config, normalization, metrics)
│   └── training_loss_seed_{seed}.csv  # Per-epoch training loss
├── RNN|GRU|LSTM/gradient/seed_123.pt  # Experiment 1 gradient data
├── RFO-RNN/gradient/alpha_{a}_seed_123.pt
├── RFO-RNN/MackeyGlass/
│   ├── convergence/input_20/memory_30/
│   └── sensitivity/input_{len}/memory_{L}/
├── table_I_input_24.csv … table_IV_input_192.csv
├── gradient_decay_plot.pdf
├── alpha_convergence_mackey_glass.png
├── training_loss_mackey_glass.png
├── memory_length_sensitivity_input_{60,100,150}.png
└── Neural.png
```

The `metrics` field in each checkpoint contains: `rmse`, `mae`, `best_epoch`, `epochs`, `training_seconds`, `size_mb`, `model`, `dataset`, `input_length`, `seed`.

## 9. Hyperparameters ⚙️

### 9.1 RFO-RNN

`exp/config.py` specifies `(alpha, memory_length, learning_rate)` per dataset and input length:

| Dataset | input=24 | input=48 | input=96 | input=192 |
|---------|----------|----------|----------|-----------|
| ETTh | (0.5, 30, 1e-3) | (0.4, 50, 1e-3) | (0.8, 30, 1e-3) | (0.3, 30, 1e-3) |
| ECL | (0.9, 50, 1e-3) | (0.9, 50, 1e-3) | (0.8, 30, 3e-3) | (0.8, 30, 1e-3) |
| Weather | (0.9, 50, 1e-3) | (0.6, 50, 3e-3) | (0.5, 50, 1e-3) | (0.5, 30, 1e-3) |
| ELD | (0.9, 20, 4e-3) | (0.3, 20, 1e-3) | (0.9, 50, 2e-3) | (0.3, 20, 1e-3) |

### 9.2 Baseline Defaults

| Model | Default hyperparameters |
|-------|-------------------------|
| RNN / LSTM / GRU | hidden=[64], lr=1e-3 |
| FORNN1 | alpha=0.8, step=0.01 |
| FORNN2 | gamma=0.3 |
| Transformer | d_model=64, layers=2, heads=4, dim_ff=2048 |
| Transformer-XL | d_model=64, heads=4, layers=4, d_ff=256, mem_len=20 |
| Informer | d_model=64, heads=4, e_layers=2, d_layers=1, d_ff=256 |
| DMU | num_delays=30, dilation=1 |
| roaRNN | rho=3.0 |

### 9.3 Optional Grid Search

`exp/parameter_search.py` provides an inner-validation grid search (80/20 split within the training set), enabled via `--search`:

- RNN / LSTM / GRU: hidden ∈ {8…128}, lr ∈ {1e-3, 1e-2}
- RFO-RNN: alpha ∈ {0.1…0.9}, memory ∈ {10, 20, 30, 50}
- FORNN1 / FORNN2: hidden, lr, alpha/gamma
- Transformer / Transformer-XL / Informer: width, heads, layers, feedforward dimension, memory length

### 9.4 Reproducibility

- Global random seeds: training seeds 42–51, Experiment 1 fixed at 123, Mackey–Glass at 0–4
- `cudnn.deterministic = True` and benchmark disabled
- TF32 is disabled in `exp3` so GPU and CPU produce consistent numerics

## 10. Citation 📚

This repository accompanies an unpublished journal paper. Citation information will be updated after acceptance.

## 11. Contributing 🤝

Contributions are welcome — feel free to suggest new features, open pull requests, or improve the documentation.

---

⭐ If you find this repository helpful, please give us a star!
