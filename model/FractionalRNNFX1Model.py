import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class FractionalABMSolver:

    def __init__(self, alpha, h):
        self.alpha = alpha
        self.h = h
        self.gamma = math.gamma(alpha)

    def b(self, j, k):
        return self.h ** self.alpha / self.alpha * ((k - j + 1) ** self.alpha - (k - j) ** self.alpha)

    def a(self, j, k):
        if j == 0:
            return self.h ** self.alpha / (self.alpha * (self.alpha + 1)) * (k ** (self.alpha + 1) - (k - self.alpha) * (k + 1) ** self.alpha)
        elif j == k:
            return self.h ** self.alpha / (self.alpha * (self.alpha + 1))
        else:
            return self.h ** self.alpha / (self.alpha * (self.alpha + 1)) * ((k - j + 2) ** (self.alpha + 1) + (k - j) ** (self.alpha + 1) - 2 * (k - j + 1) ** (self.alpha + 1))

    def solve(self, z0, T, f):
        z_list = [z0]
        f_list = []
        f_list.append(f(z0))
        for k in range(T):
            z_pred = z0 + sum((self.b(j, k + 1) * f_list[j] for j in range(k + 1))) / self.gamma
            f_pred = f(z_pred)
            z_new = z0 + (sum((self.a(j, k + 1) * f_list[j] for j in range(k + 1))) + self.a(k + 1, k + 1) * f_pred) / self.gamma
            z_list.append(z_new)
            f_list.append(f(z_new))
        return torch.stack(z_list, dim=1)

class FractionalRNNCell(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.W = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.tau = nn.Parameter(torch.ones(dim) * 1.0)

    def f(self, z):
        return -z / self.tau + torch.matmul(torch.sigmoid(z), self.W.T)

    def forward(self, z0, T, solver):
        return solver.solve(z0, T, self.f)

class FractionalRNN1(nn.Module):

    def __init__(self, input_dim, hidden_sizes, output_dim, alpha=0.8, h=0.01):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.input_layer = nn.Linear(input_dim, hidden_sizes[0])
        self.cells = nn.ModuleList([FractionalRNNCell(hidden_sizes[i]) for i in range(self.num_layers)])
        self.inter_layers = nn.ModuleList([nn.Linear(hidden_sizes[i], hidden_sizes[i + 1]) for i in range(self.num_layers - 1)])
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)
        self.solver = FractionalABMSolver(alpha=alpha, h=h)

    def forward(self, x):
        batch = x.size(0)
        T = x.size(1) - 1
        z = torch.tanh(self.input_layer(x[:, 0, :]))
        for i in range(self.num_layers):
            z_traj = self.cells[i](z, T, self.solver)
            z = z_traj[:, -1, :]
            if i < self.num_layers - 1:
                z = self.inter_layers[i](z)
        out = self.linear(z)
        return out
