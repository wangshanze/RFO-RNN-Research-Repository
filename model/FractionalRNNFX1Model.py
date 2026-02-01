import torch
import torch.nn as nn
import math
import torch.nn.functional as F


# ---------------------------------------------------------
#     Fractional ABM (Predictor–Corrector) Solver
# ---------------------------------------------------------
class FractionalABMSolver:
    def __init__(self, alpha, h):
        self.alpha = alpha
        self.h = h
        self.gamma = math.gamma(alpha)

    # predictor weights
    def b(self, j, k):
        return (self.h ** self.alpha) / self.alpha * (
            (k - j + 1)**self.alpha - (k - j)**self.alpha
        )

    # corrector weights
    def a(self, j, k):
        if j == 0:
            return (self.h**self.alpha) / (self.alpha * (self.alpha + 1)) * \
                   (k**(self.alpha + 1) - (k - self.alpha) * (k + 1)**(self.alpha))
        elif j == k:
            return (self.h**self.alpha) / (self.alpha * (self.alpha + 1))
        else:
            return (self.h ** self.alpha) / (self.alpha * (self.alpha + 1)) * (
                (k-j+2)**(self.alpha+1)
                + (k-j)**(self.alpha+1)
                - 2*(k-j+1)**(self.alpha+1)
            )

    # solve z(t0) → z(T) for T steps
    def solve(self, z0, T, f):
        z_list = [z0]
        f_list = []

        # initial f(t0,z0)
        f_list.append(f(z0))

        # time-stepping
        for k in range(T):
            # predictor
            z_pred = z0 + sum(
                self.b(j, k+1) * f_list[j] for j in range(k+1)
            ) / self.gamma

            # corrector
            f_pred = f(z_pred)
            z_new = z0 + (
                sum(self.a(j, k+1) * f_list[j] for j in range(k+1))
                + self.a(k+1, k+1) * f_pred
            ) / self.gamma

            z_list.append(z_new)
            f_list.append(f(z_new))

        return torch.stack(z_list, dim=1)  # [batch, T+1, dim]


# ---------------------------------------------------------
#           Fractional RNN Cell (Eq. 3 in paper)
#           dz/dt = -z/tau + W σ(z)
# ---------------------------------------------------------
class FractionalRNNCell(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.W = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.tau = nn.Parameter(torch.ones(dim) * 1.0)

    def f(self, z):
        # z: [batch, dim]
        return -z / self.tau + torch.matmul(torch.sigmoid(z), self.W.T)

    def forward(self, z0, T, solver):
        return solver.solve(z0, T, self.f)


# ---------------------------------------------------------
#          Final FractionalRNN Module (multi-layer)
# ---------------------------------------------------------
class FractionalRNN1(nn.Module):
    def __init__(self, input_dim, hidden_sizes, output_dim,
                 alpha=0.8, h=0.01):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)

        # 输入映射到第一个隐层
        self.input_layer = nn.Linear(input_dim, hidden_sizes[0])

        # 多层 Fractional RNN cells
        self.cells = nn.ModuleList([
            FractionalRNNCell(hidden_sizes[i]) for i in range(self.num_layers)
        ])

        self.inter_layers = nn.ModuleList([
            nn.Linear(hidden_sizes[i], hidden_sizes[i+1])
            for i in range(self.num_layers - 1)
        ])

        # 输出层
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)

        # Fractional ABM solver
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


if __name__ == "__main__":
    model = FractionalRNN1(
    input_dim=3,
    hidden_sizes=[32, 32],
    output_dim=1,
    alpha=0.8
)

    x = torch.randn(4, 50, 3)
    y = model(x)
    print(y.shape)