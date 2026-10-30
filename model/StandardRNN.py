import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

class StandardRNN(nn.Module):

    def __init__(self, input_dim, hidden_sizes, output_dim):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.rnn_layers = nn.ModuleList()
        self.rnn_layers.append(nn.RNN(input_dim, hidden_sizes[0], batch_first=True))
        for i in range(1, self.num_layers):
            self.rnn_layers.append(nn.RNN(hidden_sizes[i - 1], hidden_sizes[i], batch_first=True))
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)

    def forward(self, x):
        h = x
        for i in range(self.num_layers):
            h, _ = self.rnn_layers[i](h)
        output = self.linear(h[:, -1, :])
        return output
