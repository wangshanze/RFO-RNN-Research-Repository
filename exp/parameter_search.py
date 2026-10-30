from itertools import product

from exp.common import fit, set_seed
from model.factory import make_model


def candidates(config):
    name = config["name"]
    if name in ["DMU", "roaRNN"]:
        yield config.copy()
    elif name in ["RNN", "LSTM", "GRU"]:
        for size, rate in product([8, 16, 32, 64, 128], [0.001, 0.01]):
            yield dict(config, hidden_sizes=[size], learning_rate=rate)
    elif name == "RFO-RNN":
        for alpha, memory in product([i / 10 for i in range(1, 10)], [10, 20, 30, 50]):
            yield dict(config, alpha=alpha, memory_length=memory)
    elif name == "FORNN1":
        for size, rate, alpha in product([8, 16, 32, 64, 128], [0.001, 0.01], [i / 10 for i in range(1, 10)]):
            yield dict(config, hidden_sizes=[size], learning_rate=rate, alpha=alpha)
    elif name == "FORNN2":
        for size, rate, gamma in product([8, 16, 32, 64, 128], [0.001, 0.01], [i / 10 for i in range(1, 10)]):
            yield dict(config, hidden_sizes=[size], learning_rate=rate, gamma=gamma)
    elif name == "Transformer":
        for width, heads, layers in product([32, 64, 128], [2, 4, 8], [1, 2, 3]):
            yield dict(config, d_model=width, num_heads=heads, num_layers=layers)
    elif name == "Transformer-XL":
        for width, heads, layers, feedforward, memory in product([32, 64, 128], [2, 4, 8], [2, 4, 6], [128, 256, 512], [10, 20, 40]):
            yield dict(config, d_model=width, n_heads=heads, n_layers=layers, d_ff=feedforward, mem_len=memory)
    elif name == "Informer":
        for width, heads, encoders, decoders, feedforward in product([32, 64, 128], [2, 4, 8], [1, 2, 3], [1, 2], [128, 256, 512]):
            yield dict(config, d_model=width, n_heads=heads, e_layers=encoders, d_layers=decoders, d_ff=feedforward)


def select_config(config, x, y, input_length, epochs):
    split = int(len(x) * 0.8)
    best_score = float("inf")
    for candidate in candidates(config):
        set_seed(42)
        model = make_model(candidate, x.shape[-1], y.shape[-1], input_length).to(x.device)
        _, _, score, _ = fit(model, x[:split], y[:split], epochs, candidate["learning_rate"], validation=(x[split:], y[split:]))
        if score < best_score:
            best_score = score
            best_config = candidate.copy()
        del model
    return best_config
