from .StandardRNN import StandardRNN
from .LSTMModel import LSTMModel
from .GRUModel import GRUModel
from .FractionalRNNFX1Model import FractionalRNN1
from .FractionalRNNFX2Model import FractionalRNN2
from .Caputo_FractionalRNN import Caputo_FractionalRNN
from .TransformerModel import Transformer
from .TransformerxlModel import TransformerXL
from .InformerModel import InformerModel
from .dmu import DMU
from .roarnn import RoaRNN


def make_model(config, input_dim, output_dim, input_length):
    name = config["name"]
    sizes = config["hidden_sizes"]
    if name in ["RNN", "LSTM", "GRU"]:
        return {"RNN": StandardRNN, "LSTM": LSTMModel, "GRU": GRUModel}[name](input_dim, sizes, output_dim)
    if name == "RFO-RNN":
        return Caputo_FractionalRNN(input_dim, sizes, output_dim, config["alpha"], config["memory_length"])
    if name == "FORNN1":
        return FractionalRNN1(input_dim, sizes, output_dim, config["alpha"], config["step"])
    if name == "FORNN2":
        return FractionalRNN2(input_dim, sizes, output_dim, config["gamma"])
    if name == "Transformer":
        return Transformer(input_dim, config["d_model"], config["num_layers"], config["num_heads"], output_dim, dim_ff=config["dim_ff"])
    if name == "Transformer-XL":
        return TransformerXL(input_dim, output_dim, config["d_model"], config["n_heads"], config["n_layers"], config["d_ff"], config["mem_len"])
    if name == "Informer":
        return InformerModel(input_dim, output_dim, input_length, d_model=config["d_model"], n_heads=config["n_heads"], e_layers=config["e_layers"], d_layers=config["d_layers"], d_ff=config["d_ff"])
    if name == "DMU":
        return DMU(input_dim, sizes[-1], output_dim, config["num_delays"], config["dilation"])
    if name == "roaRNN":
        return RoaRNN(input_dim, sizes[-1], output_dim, input_length, config["rho"])
    raise ValueError(name)
