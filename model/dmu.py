import torch
from torch import nn

class DMU(nn.Module):

    def __init__(self, input_dim: int, hidden_size: int=64, output_dim: int=1, num_delays: int=30, dilation: int=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_delays = num_delays
        self.dilation = dilation
        self.input_hidden = nn.Linear(input_dim, hidden_size)
        self.recurrent_hidden = nn.Linear(hidden_size, hidden_size, bias=False)
        self.input_gate = nn.Linear(input_dim, num_delays)
        self.recurrent_gate = nn.Linear(num_delays, num_delays, bias=False)
        self.readout = nn.Linear(hidden_size, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.size(0)
        h = x.new_zeros((batch, self.hidden_size))
        gate_state = x.new_zeros((batch, self.num_delays))
        memory = x.new_zeros((batch, self.num_delays * self.dilation, self.hidden_size))
        inputs = self.input_hidden(x)
        gate_inputs = self.input_gate(x)
        for t in range(x.size(1)):
            candidate = torch.tanh(inputs[:, t] + self.recurrent_hidden(h))
            gate_logits = gate_inputs[:, t] + self.recurrent_gate(gate_state)
            gates = torch.softmax(gate_logits, dim=-1)
            gate_state = torch.tanh(gate_logits)
            h = candidate + memory[:, 0]
            memory = torch.cat((memory[:, 1:], torch.zeros_like(memory[:, :1])), dim=1)
            deliveries = gates.unsqueeze(-1) * candidate.unsqueeze(1)
            schedule = torch.zeros_like(memory)
            schedule[:, self.dilation - 1::self.dilation] = deliveries
            memory = memory + schedule
        return self.readout(h)
