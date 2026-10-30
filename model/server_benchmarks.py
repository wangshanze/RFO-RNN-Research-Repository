import math
from typing import List
import torch
from torch import nn

class RecurrentBaseline(nn.Module):

    def __init__(self, kind, input_dim, hidden_size=64):
        super().__init__()
        self.recurrent = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[kind](input_dim, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.readout(sequence[:, -1])

class PaperRFORNN(nn.Module):

    def __init__(self, input_dim, length, alpha=0.5, memory_length=30, hidden_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.input = nn.Linear(input_dim, hidden_size, bias=False)
        self.recurrent = nn.Linear(hidden_size, hidden_size)
        self.projection = nn.Linear(input_dim, hidden_size)
        self.readout = nn.Linear(hidden_size, 1)
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.orthogonal_(self.recurrent.weight)
        nn.init.zeros_(self.recurrent.bias)
        coefficients = torch.zeros(length, length)
        for t in range(length):
            m = min(t, memory_length)
            for k in range(1, m + 1):
                weight = (k ** (1 - alpha) - (k - 1) ** (1 - alpha)) / math.gamma(2 - alpha) / max(1, m ** alpha)
                coefficients[t, t - k] += weight
                if t - k - 1 >= 0:
                    coefficients[t, t - k - 1] -= weight
        self.register_buffer('memory_coefficients', coefficients)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros((x.size(0), self.hidden_size))
        history = torch.jit.annotate(List[torch.Tensor], [])
        inputs = self.input(x)
        residual = self.projection(x)
        for t in range(x.size(1)):
            memory = torch.zeros_like(h)
            if t > 0:
                states = torch.stack(history, dim=-1)
                memory = torch.matmul(states, self.memory_coefficients[t, :t])
            h = torch.tanh(inputs[:, t] + self.recurrent(h)) + memory + residual[:, t]
            history.append(h)
        return self.readout(h)

class FractionalABM(nn.Module):

    def __init__(self, input_dim, length, hidden_size=64, alpha=0.8, step=0.01):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_size)
        self.weight = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        self.tau = nn.Parameter(torch.ones(hidden_size))
        self.readout = nn.Linear(hidden_size, 1)
        predictor = torch.zeros(length - 1, length - 1)
        corrector = torch.zeros_like(predictor)
        future = torch.zeros(length - 1)
        gamma = math.gamma(alpha)

        def a(j, k):
            factor = step ** alpha / (alpha * (alpha + 1))
            if j == 0:
                return factor * (k ** (alpha + 1) - (k - alpha) * (k + 1) ** alpha)
            if j == k:
                return factor
            return factor * ((k - j + 2) ** (alpha + 1) + (k - j) ** (alpha + 1) - 2 * (k - j + 1) ** (alpha + 1))
        for k in range(length - 1):
            for j in range(k + 1):
                predictor[k, j] = step ** alpha / alpha * ((k - j + 2) ** alpha - (k - j + 1) ** alpha) / gamma
                corrector[k, j] = a(j, k + 1) / gamma
            future[k] = a(k + 1, k + 1) / gamma
        self.register_buffer('predictor', predictor)
        self.register_buffer('corrector', corrector)
        self.register_buffer('future', future)

    def field(self, z: torch.Tensor) -> torch.Tensor:
        return -z / self.tau + torch.sigmoid(z) @ self.weight.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z0 = torch.tanh(self.input(x[:, 0]))
        z = z0
        fields = torch.jit.annotate(List[torch.Tensor], [self.field(z0)])
        for k in range(x.size(1) - 1):
            stacked = torch.stack(fields, dim=-1)
            pred = z0 + torch.matmul(stacked, self.predictor[k, :k + 1])
            z = z0 + torch.matmul(stacked, self.corrector[k, :k + 1]) + self.future[k] * self.field(pred)
            fields.append(self.field(z))
        return self.readout(z)

class FractionalGL(nn.Module):

    def __init__(self, input_dim, length, hidden_size=64, gamma=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Linear(input_dim + hidden_size, hidden_size)
        self.c = nn.Parameter(torch.ones(hidden_size) * 0.5)
        self.readout = nn.Linear(hidden_size, 1)
        coefficients = torch.zeros(length, length)
        for t in range(length):
            for k in range(1, min(t, 20)):
                coefficients[t, t - k] = (-1) ** k * math.gamma(gamma + 1) / (math.gamma(k + 1) * math.gamma(gamma - k + 1))
        self.register_buffer('coefficients', coefficients)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros((x.size(0), self.hidden_size))
        history = torch.jit.annotate(List[torch.Tensor], [])
        for t in range(x.size(1)):
            field = torch.tanh(-self.c * h + self.weight(torch.cat((x[:, t], h), dim=-1)))
            update = field
            if t > 1:
                update = update + torch.matmul(torch.stack(history, dim=-1), self.coefficients[t, :t])
            h = h + update
            history.append(field.detach())
        return self.readout(h)
