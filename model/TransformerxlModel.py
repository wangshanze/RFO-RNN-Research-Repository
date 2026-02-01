import torch
import torch.nn as nn
import math


class RelPosEmb(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        positions = torch.arange(max_len).unsqueeze(1)
        dims = torch.arange(d_model).unsqueeze(0)
        angle_rates = 1 / torch.pow(10000, (2 * (dims // 2)) / d_model)

        pe = positions * angle_rates
        pe[:, 0::2] = torch.sin(pe[:, 0::2])
        pe[:, 1::2] = torch.cos(pe[:, 1::2])

        self.pe = nn.Parameter(pe, requires_grad=False)  # (max_len, d_model)

    def forward(self, length):
        return self.pe[:length]   # (T, d_model)


class RelMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.drop = nn.Dropout(dropout)

        self.r_r_bias = nn.Parameter(torch.randn(n_heads, self.d_head))
        self.r_w_bias = nn.Parameter(torch.randn(n_heads, self.d_head))

    def _shape(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, q_in, k_in, v_in, r):
        B, T, D = q_in.shape
        _, TL, _ = k_in.shape


        q = self._shape(self.q_proj(q_in))           # (B,H,T,dh)
        k = self._shape(self.k_proj(k_in))           # (B,H,TL,dh)
        v = self._shape(self.v_proj(v_in))           # (B,H,TL,dh)


        r = r.view(T, self.n_heads, self.d_head).transpose(0, 1)  # (H, T, dh)


        ac = torch.matmul(q + self.r_w_bias.unsqueeze(1), k.transpose(-2, -1))


        bd = torch.matmul(q + self.r_r_bias.unsqueeze(1), r.transpose(-2, -1))


        bd = self._rel_shift(bd)


        B, H, T, TL = ac.shape
        _, _, _, T2 = bd.shape

        pad_len = TL - T2 
        bd = torch.nn.functional.pad(bd, (pad_len, 0)) 

        att = (ac + bd) / math.sqrt(self.d_head)
        att = torch.softmax(att, dim=-1)
        att = self.drop(att)


        out = torch.matmul(att, v)  # (B, H, T, dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)

    # Transformer-XL 的 rel_shift 操作
    def _rel_shift(self, x):
        B, H, T, TL = x.shape
        zero_pad = torch.zeros((B, H, T, 1), device=x.device)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_shifted = x_padded.view(B, H, TL + 1, T)[:, :, 1:, :]
        return x_shifted.transpose(-2, -1)


class TXLBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = RelMultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mem, r):
        cat = torch.cat([mem, x], dim=1)
        out = self.attn(x, cat, cat, r)
        x = self.norm1(x + out)
        x2 = self.ff(x)
        return self.norm2(x + x2)


class TransformerXL(nn.Module):
    def __init__(self,
                 input_dim,
                 output_dim,
                 d_model=64,
                 n_heads=4,
                 n_layers=4,
                 d_ff=256,
                 mem_len=20):
        super().__init__()

        self.mem_len = mem_len
        self.input_proj = nn.Linear(input_dim, d_model)
        self.rpe = RelPosEmb(d_model)

        self.layers = nn.ModuleList([
            TXLBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])

        self.out = nn.Linear(d_model, output_dim)

    def forward(self, x):
        B, T, _ = x.shape

        h = self.input_proj(x)
        r = self.rpe(T)

        mems = [torch.zeros(B, self.mem_len, h.size(-1), device=h.device)
                for _ in range(len(self.layers))]

        new_mems = []

        for layer, mem in zip(self.layers, mems):
            h = layer(h, mem, r)

            new_mem = torch.cat([mem, h], dim=1)[:, -self.mem_len:]
            new_mems.append(new_mem)

        return self.out(h[:, -1, :])
