import torch
import torch.nn as nn
import time
import numpy as np
import os
import random
import scipy.io
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import time
from torch.utils.data import TensorDataset, DataLoader

# 导入数据，待扩充
# def load_data_to_tensorloader(file_path,data_name, batch_size=16, input_len=3, output_len=4):

#     if data_name == "Camera":
#         data = scipy.io.loadmat(file_path)
#         input = data["u"]      # shape (N, 6)
#         output = data["y"]     # shape (N, 2)

#     elif data_name == "MG":
#         data = scipy.io.loadmat(file_path)
#         series = data["y"].reshape(-1, 1)  # MG: 单变量 y(t)
#         input = series    # 视为输入
#         output = series   # 视为输出
#         print("[INFO] Loading Mackey–Glass data...")
#     elif data_name == "MR":
#         data = scipy.io.loadmat(file_path)
#         input = data['V']
#         output = data['F']
#     # elif data_name =="AQ":
#     #     data = scipy.io.loadmat(file_path)
#     #     input = data['u']
#     #     output = data['y']
#     # elif data_name =="ELD":
#     #     data = scipy.io.loadmat(file_path)
#     #     input = data['u']
#     #     output = data['y']
#     elif data_name =="ETTh":
#         data = scipy.io.loadmat(file_path)
#         input = data['u']
#         output = data['y']
#     else:
#         raise ValueError("Unknown data_name! Use 'Camera' or 'MG'.")
    
#     max_len = 3500
#     input = input[:max_len]
#     output = output[:max_len]
    
#     input_scaler = MinMaxScaler()
#     output_scaler = MinMaxScaler()

#     input_normalized = input_scaler.fit_transform(input)
#     output_normalized = output_scaler.fit_transform(output)

#     input_history_length = input_len  # 总共3个输入：当前输入加上前两个时刻的输入
#     output_history_length = output_len  # 历史输出长度
#     X, y = [], []
#     max_history_length = max(input_history_length-1, output_history_length)
#     for i in range(max_history_length, len(input_normalized) - 1):
#         # 收集当前输入和历史输入序列（总共3个）
#         input_sequence = input_normalized[i-input_history_length+1:i+1]  # 包含当前输入(i)和前两个时刻(i-2, i-1)
#         # 收集历史输出序列
#         output_history = output_normalized[i-output_history_length:i]
        
#         # 将输入序列和历史输出合并为一个特征序列
#         feature_sequence = np.zeros((input_history_length + output_history_length, max(input_normalized.shape[1], output_normalized.shape[1])))
        
#         # 添加输入特征（包括当前输入）
#         for j, inp in enumerate(input_sequence):
#             # 对于6维输入，填充前6个位置
#             feature_sequence[j, :len(inp)] = inp
        
#         # 添加历史输出特征
#         for j, out in enumerate(output_history):
#             # 对于2维输出，填充前2个位置
#             feature_sequence[j + input_history_length, :len(out)] = out
        
#         X.append(feature_sequence)
#         y.append(output_normalized[i])

#     X = np.array(X)
#     y = np.array(y)

#     print(f"输入序列形状: {X.shape}")  # 预期形状: [样本数, 输入历史长度+输出历史长度, max(输入维度,输出维度)]
#     print(f"输出形状: {y.shape}")      # 预期形状: [样本数, 输出维度]

#     # 划分训练集和测试集
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False, random_state=42)

#     # 转换为PyTorch张量
#     X_train = torch.FloatTensor(X_train)
#     y_train = torch.FloatTensor(y_train)
#     X_test = torch.FloatTensor(X_test)
#     y_test = torch.FloatTensor(y_test)

#     # 创建数据加载器
#     train_dataset = TensorDataset(X_train, y_train)
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#     return train_loader, X_test, y_test, output_scaler
def load_data_to_tensorloader(file_path,data_name, batch_size=16, input_len=3, output_len=4):

    if data_name == "Camera":
        data = scipy.io.loadmat(file_path)
        input = data["u"]      # shape (N, 6)
        output = data["y"]     # shape (N, 2)

    elif data_name == "MG":
        data = scipy.io.loadmat(file_path)
        series = data["y"].reshape(-1, 1)  # MG: 单变量 y(t)
        input = series    # 视为输入
        output = series   # 视为输出
        print("[INFO] Loading Mackey–Glass data...")
    elif data_name == "MG2":
        data = scipy.io.loadmat(file_path)
        series = data["y"].reshape(-1, 1)  # MG: 单变量 y(t)
        input = series    # 视为输入
        output = series   # 视为输出
        print("[INFO] Loading Mackey–Glass data...")
    elif data_name == "MG3":
        data = scipy.io.loadmat(file_path)
        series = data["y"].reshape(-1, 1)  # MG: 单变量 y(t)
        input = series    # 视为输入
        output = series   # 视为输出
        print("[INFO] Loading Mackey–Glass data...")
    elif data_name == "MR":
        data = scipy.io.loadmat(file_path)
        input = data['V']
        output = data['F']
    elif data_name =="ECL":
        data = scipy.io.loadmat(file_path)
        input = data['u']
        output = data['y']
    elif data_name =="ELD":
        data = scipy.io.loadmat(file_path)
        input = data['u']
        output = data['y']
    elif data_name =="ETTh":
        data = scipy.io.loadmat(file_path)
        input = data['u']
        output = data['y']
    elif data_name =="WTH":
        data = scipy.io.loadmat(file_path)
        input = data['u']
        output = data['y']
    else:
        raise ValueError("Unknown data_name! Use 'Camera' or 'MG'.")
    
    max_len = 3500
    input = input[:max_len]
    output = output[:max_len]
    
    input_scaler = MinMaxScaler()
    output_scaler = MinMaxScaler()

    input_normalized = input_scaler.fit_transform(input)
    output_normalized = output_scaler.fit_transform(output)

    input_history_length = input_len  # 总共3个输入：当前输入加上前两个时刻的输入
    output_history_length = output_len  # 历史输出长度
    X, y = [], []
    N = len(input_normalized)

    for i in range(input_len, N):
        # 过去 input_len 步的输入序列
        input_seq = input_normalized[i-input_len : i]     # shape: (input_len, in_dim)

        # 当前时刻的输出（单步预测）
        output_value = output_normalized[i]               # shape: (out_dim,)

        X.append(input_seq)
        y.append(output_value)

    X = np.array(X)
    y = np.array(y)

    print(f"输入序列形状: {X.shape}")  # (samples, input_len, input_dim)
    print(f"输出形状: {y.shape}")      # (samples, output_dim)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False, random_state=42)

    # 转换为PyTorch张量
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)

    # 创建数据加载器
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    return train_loader, X_test, y_test, output_scaler
# 训练模型
def train_model(model, model_name, train_loader, save_name, num_epochs=100, device='cpu'):

    params,size_mb=print_model_info(model=model,name=model_name)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    best_loss = float('inf')
    train_losses = []
    start_time = time.time()
    
    print(f"开始训练 {model_name} 模型...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.8f}')
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f'./{save_name}/best_models/{model_name}.pth')
    
    training_time = time.time() - start_time
    print(f'{model_name} 训练完成，耗时: {training_time:.2f}秒')
    print(f'最佳损失: {best_loss:.6f}')
    
    return train_losses, params, size_mb, training_time

# 评估模型
def evaluate_model(model, model_name, X_test, y_test, save_name,load_model=False, device='cpu', output_scaler=None):
    if load_model:
        model.load_state_dict(torch.load(f'./{save_name}/best_models/{model_name}.pth', map_location=device))

    model.eval()

    with torch.no_grad():
        y_pred = model(X_test).cpu().numpy()

    # y_test 先转 numpy
    y_test_np = y_test.cpu().numpy()

    # 反归一化
    y_pred_original = output_scaler.inverse_transform(y_pred)
    y_test_original = output_scaler.inverse_transform(y_test_np)

    # compute metrics
    mse = np.mean((y_pred_original - y_test_original) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred_original - y_test_original))
    epsilon = 1e-10
    mape = np.mean(np.abs((y_test_original - y_pred_original) / (np.abs(y_test_original) + epsilon))) * 100

    print(f'{model_name} 测试集 MSE: {mse:.10f}')
    print(f'{model_name} 测试集 RMSE: {rmse:.10f}')
    print(f'{model_name} 测试集 MAE: {mae:.10f}')
    print(f'{model_name} 测试集 MAPE: {mape:.10f}%')

    return y_pred_original, y_test_original, mse, rmse, mae, mape


# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# 计算参数
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 计算模型大小
def model_size_in_mb(model):
    total_params = count_parameters(model)
    return total_params * 4 / (1024 * 1024)

# 打印参数量
def print_model_info(model, name):
    params = count_parameters(model)
    size_mb = model_size_in_mb(model)
    print(f"{name:<25} 参数量: {params:>10,} 个\t 大小: {size_mb:8.8f} MB")
    return params, size_mb

