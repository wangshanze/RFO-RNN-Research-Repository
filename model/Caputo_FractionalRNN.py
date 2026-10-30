import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

class Caputo_FractionalMemoryRNNCell(nn.Module):

    def __init__(self, input_size, hidden_size, alpha=0.5, memory_length=6):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.memory_length = memory_length
        self.weight_ih = nn.Parameter(torch.randn(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.input_projection = None
        if input_size != hidden_size:
            self.input_projection = nn.Linear(input_size, hidden_size)
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        self.history = None

    def calculate_caputo_weights(self, k, alpha):
        if k == 0:
            return 1.0
        else:
            return (k ** (1 - alpha) - (k - 1) ** (1 - alpha)) / math.gamma(2 - alpha)

    def forward(self, input, hidden, hidden_history=None):
        if hidden_history is None:
            hidden_history = [hidden.clone()]
        else:
            if len(hidden_history) >= self.memory_length:
                hidden_history = hidden_history[-self.memory_length + 1:]
            hidden_history.append(hidden.clone())
        frac_diff = torch.zeros_like(hidden)
        alpha_val = self.alpha
        if len(hidden_history) > 1:
            for k in range(1, min(len(hidden_history), self.memory_length)):
                weight = self.calculate_caputo_weights(k, alpha_val)
                frac_diff += weight * (hidden_history[-k] - hidden_history[-(k + 1)])
            frac_diff /= max(1, len(hidden_history) - 1) ** alpha_val
        standard_hidden = torch.tanh(input @ self.weight_ih.t() + hidden @ self.weight_hh.t() + self.bias)
        if self.input_projection is not None:
            residual = self.input_projection(input)
        else:
            residual = input
        new_hidden = standard_hidden + frac_diff + residual
        return (new_hidden, hidden_history)

class Caputo_FractionalRNN(nn.Module):

    def __init__(self, input_dim, hidden_sizes, output_dim, alpha=0.5, memory_length=10):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.alpha = alpha
        self.memory_length = memory_length
        self.cells = nn.ModuleList()
        self.cells.append(Caputo_FractionalMemoryRNNCell(input_dim, hidden_sizes[0], alpha, memory_length))
        for i in range(1, self.num_layers):
            self.cells.append(Caputo_FractionalMemoryRNNCell(hidden_sizes[i - 1], hidden_sizes[i], alpha, memory_length))
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        hiddens = [torch.zeros(batch_size, size, device=x.device) for size in self.hidden_sizes]
        hidden_histories = [None] * self.num_layers
        for t in range(seq_len):
            x_t = x[:, t, :]
            hiddens[0], hidden_histories[0] = self.cells[0](x_t, hiddens[0], hidden_histories[0])
            for i in range(1, self.num_layers):
                hiddens[i], hidden_histories[i] = self.cells[i](hiddens[i - 1], hiddens[i], hidden_histories[i])
        output = self.linear(hiddens[-1])
        return output
