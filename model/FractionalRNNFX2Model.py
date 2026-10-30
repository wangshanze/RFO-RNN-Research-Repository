import torch
import torch.nn as nn
import math

def fractional_coefficient(gamma, k):
    return (-1) ** k * (math.gamma(gamma + 1) / (math.gamma(k + 1) * math.gamma(gamma - k + 1)))

class FractionalRNNCell(nn.Module):

    def __init__(self, input_dim, hidden_dim, gamma=0.8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.weight = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.c = nn.Parameter(torch.ones(hidden_dim) * 0.5)
        self.act = nn.Tanh()
        self.max_history = 20
        self.history = []

    def forward(self, x_t, h_t):
        inp = torch.cat([x_t, h_t], dim=-1)
        F_t = -self.c * h_t + self.weight(inp)
        F_t = self.act(F_t)
        frac_sum = F_t.clone()
        history_len = len(self.history)
        for k in range(1, min(history_len, self.max_history)):
            coef = fractional_coefficient(self.gamma, k)
            frac_sum += coef * self.history[-k]
        h_next = h_t + frac_sum
        self.history.append(F_t.detach())
        if len(self.history) > self.max_history:
            self.history.pop(0)
        return h_next

class FractionalRNN2(nn.Module):

    def __init__(self, input_dim, hidden_sizes, output_dim, gamma=0.8):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.gamma = gamma
        self.rnn_layers = nn.ModuleList()
        self.rnn_layers.append(FractionalRNNCell(input_dim, hidden_sizes[0], gamma))
        for i in range(1, self.num_layers):
            self.rnn_layers.append(FractionalRNNCell(hidden_sizes[i - 1], hidden_sizes[i], gamma))
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        for cell in self.rnn_layers:
            cell.history = []
        h = [torch.zeros(batch, self.hidden_sizes[i], device=x.device) for i in range(self.num_layers)]
        for t in range(seq_len):
            xt = x[:, t, :]
            for layer in range(self.num_layers):
                xt = h[layer] = self.rnn_layers[layer](xt, h[layer])
        out = self.linear(h[-1])
        return out
