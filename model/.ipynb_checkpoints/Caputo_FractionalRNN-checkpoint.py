import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

class Caputo_FractionalMemoryRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size, alpha=0.5, memory_length=6):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.memory_length = memory_length
        
        # 定义权重矩阵
        self.weight_ih = nn.Parameter(torch.randn(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        
        # 输入->隐藏状态的线性变换，用于残差连接
        self.input_projection = None
        if input_size != hidden_size:
            self.input_projection = nn.Linear(input_size, hidden_size)
        
        # 初始化参数
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        
        # 历史隐藏状态缓存
        self.history = None

    def calculate_caputo_weights(self, k, alpha):
        """计算Caputo分数阶导数的权重"""
        if k == 0:
            return 1.0
        else:
            # 使用Caputo分数阶导数公式的离散近似
            # w_k = (k^(1-alpha) - (k-1)^(1-alpha)) / Gamma(2-alpha)
            return (k ** (1 - alpha) - (k - 1) ** (1 - alpha)) / math.gamma(2 - alpha)
        
    def forward(self, input, hidden, hidden_history=None):
        # 初始化或更新历史记录
        if hidden_history is None:
            # 首次调用，创建历史缓存
            hidden_history = [hidden.clone()]
        else:
            # 保持历史长度不超过memory_length
            if len(hidden_history) >= self.memory_length:
                hidden_history = hidden_history[-self.memory_length+1:]
            hidden_history.append(hidden.clone())
            
        # 计算Caputo分数阶导数
        frac_diff = torch.zeros_like(hidden)
        alpha_val = self.alpha
        
        # 仅当有足够的历史时才计算
        if len(hidden_history) > 1:
            # 使用差分近似Caputo导数
            for k in range(1, min(len(hidden_history), self.memory_length)):
                weight = self.calculate_caputo_weights(k, alpha_val)
                frac_diff += weight * (hidden_history[-(k+1)] - hidden_history[-k])
                
            # 归一化因子
            frac_diff /= max(1, len(hidden_history) - 1) ** alpha_val
        
        # 计算标准RNN输出
        standard_hidden = torch.tanh(
            input @ self.weight_ih.t() + 
            hidden @ self.weight_hh.t() + 
            self.bias
        )
        
        # 添加残差连接
        if self.input_projection is not None:
            residual = self.input_projection(input)
        else:
            residual = input
            
        # 结合Caputo分数阶导数和残差连接
        # 使用分数阶导数调整隐藏状态
        # new_hidden = standard_hidden + alpha_val * frac_diff + residual
        new_hidden = standard_hidden + frac_diff + residual
        
        return new_hidden, hidden_history

class Caputo_FractionalRNN(nn.Module):
    def __init__(self, input_dim, hidden_sizes, output_dim, alpha=0.5, memory_length=10):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.alpha = alpha  # 保存为普通属性
        self.memory_length = memory_length
        
        # 创建分数阶RNN单元
        self.cells = nn.ModuleList()
        
        # 第一层
        self.cells.append(Caputo_FractionalMemoryRNNCell(input_dim, hidden_sizes[0], alpha, memory_length))
        
        # 后续层
        for i in range(1, self.num_layers):
            self.cells.append(Caputo_FractionalMemoryRNNCell(hidden_sizes[i-1], hidden_sizes[i], alpha, memory_length))
            
        # 输出层
        self.linear = nn.Linear(hidden_sizes[-1], output_dim)
        
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        batch_size, seq_len, _ = x.shape
        
        # 初始化每层的隐藏状态和历史记录
        hiddens = [torch.zeros(batch_size, size, device=x.device) for size in self.hidden_sizes]
        hidden_histories = [None] * self.num_layers
        
        # 遍历序列
        for t in range(seq_len):
            x_t = x[:, t, :]
            
            # 第一层
            hiddens[0], hidden_histories[0] = self.cells[0](x_t, hiddens[0], hidden_histories[0])
            
            # 后续层
            for i in range(1, self.num_layers):
                hiddens[i], hidden_histories[i] = self.cells[i](hiddens[i-1], hiddens[i], hidden_histories[i])
                
        # 使用最后一个时间步的最后一层隐藏状态进行预测
        output = self.linear(hiddens[-1])
        return output
