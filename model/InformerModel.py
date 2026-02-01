import torch
import torch.nn as nn
import math


# ---------------- Positional Encoding ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, T, d_model)
        """
        T = x.size(1)
        return x + self.pe[:, :T, :]


class ProbSparseMultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads, dropout=0.1, sparsity=0.5):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.sparsity = sparsity

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,T,dh)

    def forward(self, x):
        """
        x: (B, T, d_model)
        """
        B, T, D = x.shape

        q = self._shape(self.q_proj(x))  # (B,H,T,dh)
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        k_num = max(1, int(self.sparsity * T))

        topk_vals, topk_idx = torch.topk(scores, k=k_num, dim=-1)  # (B,H,T,k)
        mask = torch.full_like(scores, float('-inf'))  # (B,H,T,T)
        mask.scatter_(-1, topk_idx, topk_vals)
        scores = mask

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # (B,H,T,dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)  # (B,T,D)

        return self.o_proj(out)


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, sparsity=0.5):
        super().__init__()
        self.attn = ProbSparseMultiHeadAttention(d_model, n_heads, dropout, sparsity)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        attn_out = self.attn(x)
        x = self.norm1(x + self.dropout(attn_out))

        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class InformerModel(nn.Module):
    """
    输入: (B, seq_len, input_dim)
    输出: (B, output_dim)
    Informer-lite: Encoder-only + ProbSparse Attention
    """

    def __init__(self,
                 input_dim,
                 output_dim,
                 seq_len,
                 pred_len=1,
                 d_model=64,
                 n_heads=4,
                 e_layers=2,
                 d_layers=1,
                 d_ff=256,
                 device='cpu'):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.device = device

        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)

        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.1, sparsity=0.5)
            for _ in range(e_layers)
        ])

        self.out_proj = nn.Linear(d_model, output_dim)

    def forward(self, x):
        """
        x: (B, seq_len, input_dim)
        """
        h = self.in_proj(x)           # (B,T,d_model)
        h = self.pos_enc(h)        

        for layer in self.layers:
            h = layer(h)              # (B,T,d_model)

        last = h[:, -1, :]            # (B,d_model)
        out = self.out_proj(last)     # (B,output_dim)

        return out
