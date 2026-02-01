import torch
import torch.nn as nn
import math


class Transformer(nn.Module):
    def __init__(self, input_dim, d_model, num_layers, num_heads, output_dim, dim_ff=2048, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 输出层：使用最后一个时间步
        self.output_linear = nn.Linear(d_model, output_dim)

    def forward(self, x):

        h = self.input_proj(x)


        h = self.pos_encoder(h)


        h = self.transformer_encoder(h)  # (B, T, d_model)


        out = self.output_linear(h[:, -1, :])

        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)


        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
