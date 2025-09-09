import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 1. 生成数据
np.random.seed(0)
time_steps = np.linspace(0, np.pi*10, 200, dtype=np.float32)
data = np.sin(time_steps) + np.random.randn(200) * 0.1

plt.figure(figsize=(12, 5))
plt.title("Sine Wave with Noise")
plt.plot(time_steps, data)
plt.show()

# 2. 创建训练序列
def create_sequences(input_data, seq_length):
    inout_seq = []
    L = len(input_data)
    for i in range(L - seq_length):
        train_seq = input_data[i:i+seq_length]
        train_label = input_data[i+seq_length:i+seq_length+1]
        inout_seq.append((train_seq, train_label))
    return inout_seq

seq_length = 10 # 使用前10个点预测第11个点
train_data = create_sequences(data, seq_length)

# 转换为 Tensor
train_sequences = [ (torch.FloatTensor(seq).view(-1, 1), torch.FloatTensor(label).view(-1, 1)) for seq, label in train_data ]


class SimpleGRU(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size

        # 把 nn.LSTM 换成 nn.GRU
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)

        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # GRU 和 RNN 一样，只有一个隐藏状态
        h_0 = torch.zeros(1, x.size(0), self.hidden_size)

        gru_out, h_n = self.gru(x, h_0)

        last_time_step_out = gru_out[:, -1, :]
        out = self.linear(last_time_step_out)
        return out


# 实例化模型、损失函数和优化器
model = SimpleGRU()
criterion = nn.MSELoss()  # 均方误差损失，适合回归问题
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 100

for i in range(epochs):
    for seq, labels in train_sequences:
        # 调整数据维度以匹配模型输入 (batch_size, seq_len, input_size)
        # 这里我们的batch_size是1
        seq = seq.unsqueeze(0)

        optimizer.zero_grad()  # 清空梯度

        y_pred = model(seq)

        single_loss = criterion(y_pred, labels)
        single_loss.backward()  # 反向传播
        optimizer.step()  # 更新权重

    if (i + 1) % 10 == 0:
        print(f'Epoch: {i + 1:2} Loss: {single_loss.item():.8f}')

# 预测
model.eval() # 切换到评估模式
predictions = []
with torch.no_grad():
    for seq, _ in train_sequences:
        seq = seq.unsqueeze(0)
        pred = model(seq)
        predictions.append(pred.item())

# 绘制结果
plt.figure(figsize=(12, 5))
plt.title("RNN Prediction")
# 绘制原始数据（除去用于序列的前几个点）
plt.plot(time_steps[seq_length:], data[seq_length:], label='Original Data')
# 绘制预测结果
plt.plot(time_steps[seq_length:], predictions, label='RNN Predictions', alpha=0.7)
plt.legend()
plt.show()

#GRU (Gated Recurrent Unit) 是对 LSTM 的一个简化。
# 核心思想：简化门
# GRU 认为 LSTM 的门太多了，有点冗余。于是它做了两个改变：
# 合并遗忘门和输入门：用一个“更新门”（Update Gate）来同时控制遗忘和输入。
# 移除了细胞状态：直接在隐藏状态上传递信息，用一个“重置门”（Reset Gate）来控制历史信息对当前候选隐藏状态的影响。
# GRU 的参数更少，计算更快，但在很多任务上效果和 LSTM 旗鼓相当。

# RNN 是基础：它引入了“状态传递”的思想，让网络有了“短期记忆”。但它的记忆是脆弱的，像一个只记得几秒钟前事情的人。
# LSTM 是升级：它通过精巧的“门控”机制，学会了有选择地遗忘、记忆和输出。它像一个会记笔记的人，知道什么信息重要（写入细胞状态），什么信息可以暂时忘记（通过遗忘门），以及在回答问题时该参考哪部分笔记（通过输出门）。这让它拥有了“长期记忆”的能力。
# GRU 是优化：它简化了 LSTM 的笔记系统，发现用更少的步骤也能达到类似的效果。它像一个会用缩写和符号记笔记的人，更高效，但在处理极其复杂的依赖时可能不如 LSTM 精细。