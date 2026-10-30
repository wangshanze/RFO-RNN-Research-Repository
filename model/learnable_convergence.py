import math
import torch
from torch import nn

class Caputo_FractionalMemoryRNNCell(nn.Module):

    def __init__(self, input_size, hidden_size, memory_length=20, eps=0.05):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.memory_length = memory_length
        alpha_init = eps + (1 - 2 * eps) * torch.rand(1).item()
        alpha_raw = math.log(alpha_init / (1 - alpha_init))
        self.alpha_raw = nn.Parameter(torch.tensor(alpha_raw))
        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.input_projection = None
        if input_size != hidden_size:
            self.input_projection = nn.Linear(input_size, hidden_size)
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)

    def alpha(self):
        return torch.sigmoid(self.alpha_raw)

    def caputo_weight(self, k, alpha):
        return (k ** (1 - alpha) - (k - 1) ** (1 - alpha)) / math.gamma(2 - alpha)

    def forward(self, x, h, history=None):
        if history is None:
            history = [h.clone()]
        else:
            if len(history) >= self.memory_length:
                history = history[-self.memory_length + 1:]
            history.append(h.clone())
        alpha = self.alpha()
        frac = torch.zeros_like(h)
        if len(history) > 1:
            for k in range(1, min(len(history), self.memory_length)):
                w = self.caputo_weight(k, alpha)
                frac += w * (history[-(k + 1)] - history[-k])
            frac /= max(1, len(history) - 1) ** alpha
        h_std = torch.tanh(x @ self.weight_ih.T + h @ self.weight_hh.T + self.bias)
        res = self.input_projection(x) if self.input_projection else x
        h_new = h_std + frac + res
        return (h_new, history)

class Caputo_FractionalRNN(nn.Module):

    def __init__(self, input_dim, hidden_size, output_dim, memory_length=20):
        super().__init__()
        self.cell = Caputo_FractionalMemoryRNNCell(input_dim, hidden_size, memory_length)
        self.fc = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        batch, T, _ = x.shape
        h = x.new_zeros(batch, self.cell.hidden_size)
        history = None
        for t in range(T):
            h, history = self.cell(x[:, t], h, history)
        return self.fc(h)
