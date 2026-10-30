import torch
from torch import nn

class RoaRNN(nn.Module):

    def __init__(self, input_dim: int, hidden_size: int=64, output_dim: int=1, input_length: int=24, rho: float=3.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = rho / (input_length - 1)
        self.input_hidden = nn.Linear(input_dim, hidden_size, bias=False)
        self.recurrent_hidden = nn.Linear(hidden_size, hidden_size)
        self.readout = nn.Linear(hidden_size, output_dim)
        q, _ = torch.linalg.qr(torch.empty(hidden_size, hidden_size).uniform_(-1, 1))
        self.register_buffer('orthogonal_filter', q)
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0, std=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros((x.size(0), self.hidden_size))
        inputs = self.input_hidden(x)
        for t in range(x.size(1)):
            nonlinear = torch.relu(inputs[:, t] + self.recurrent_hidden(h))
            h = self.alpha * nonlinear + (1.0 - self.alpha) * (h @ self.orthogonal_filter.t())
        return self.readout(h)
