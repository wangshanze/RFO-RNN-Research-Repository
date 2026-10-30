import math
import torch
from torch import nn

class LearnableRFOMemory(nn.Module):

    def __init__(self, seeds, memory_length, hidden_size=32):
        super().__init__()
        self.memory_length = memory_length
        self.hidden_size = hidden_size
        values = {name: [] for name in ('alpha_raw', 'weight_ih', 'weight_hh', 'bias', 'projection_weight', 'projection_bias', 'output_weight', 'output_bias')}
        for seed in seeds:
            torch.manual_seed(seed)
            initial_alpha = 0.05 + 0.9 * torch.rand(()).item()
            weight_ih = torch.empty(hidden_size, 1)
            weight_hh = torch.empty(hidden_size, hidden_size)
            projection = nn.Linear(1, hidden_size)
            nn.init.xavier_uniform_(weight_ih)
            nn.init.orthogonal_(weight_hh)
            output = nn.Linear(hidden_size, 1)
            initialized = dict(alpha_raw=torch.tensor(math.log(initial_alpha / (1 - initial_alpha))), weight_ih=weight_ih, weight_hh=weight_hh, bias=torch.zeros(hidden_size), projection_weight=projection.weight.detach().clone(), projection_bias=projection.bias.detach().clone(), output_weight=output.weight.detach().clone(), output_bias=output.bias.detach().clone())
            for name, value in initialized.items():
                values[name].append(value)
        for name, entries in values.items():
            self.register_parameter(name, nn.Parameter(torch.stack(entries)))
        self.register_buffer('lags', torch.arange(2, memory_length + 1).float())

    def memory_weights(self):
        alpha = self.alpha_raw.sigmoid().unsqueeze(1)
        first = torch.exp(-torch.lgamma(2 - alpha))
        tail = (self.lags.pow(1 - alpha) - (self.lags - 1).pow(1 - alpha)) * first
        return torch.cat((first, tail), dim=1)

    def forward(self, x):
        runs = self.alpha_raw.shape[0]
        batch, length, _ = x.shape
        alpha = self.alpha_raw.sigmoid().unsqueeze(1)
        weights = self.memory_weights()
        coefficients = []
        for m in range(1, min(length - 1, self.memory_length) + 1):
            c = torch.cat((weights[:, :1], weights[:, 1:m] - weights[:, :m - 1], -weights[:, m - 1:m]), dim=1)
            coefficients.append((c / float(m) ** alpha).flip(1).unsqueeze(1))
        inputs = x[:, :, 0].unsqueeze(0).unsqueeze(-1)
        standard_input = inputs * self.weight_ih[:, None, None, :, 0]
        residual = inputs * self.projection_weight[:, None, None, :, 0] + self.projection_bias[:, None, None, :]
        h = x.new_zeros(runs, batch, self.hidden_size)
        history = [h]
        for t in range(length):
            memory = torch.zeros_like(h)
            m = min(t, self.memory_length)
            if m:
                states = torch.stack(history[-(m + 1):], dim=1)
                memory = torch.bmm(coefficients[m - 1], states.flatten(2)).reshape_as(h)
            h = torch.tanh(standard_input[:, :, t] + torch.bmm(h, self.weight_hh.transpose(1, 2)) + self.bias[:, None, :]) + memory + residual[:, :, t]
            history.append(h)
        return torch.bmm(h, self.output_weight.transpose(1, 2)) + self.output_bias[:, None, :]
