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


class SimpleRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size

        # 定义RNN层
        # input_size: 每个时间步输入的特征数 (我们的数据是1维的)
        # hidden_size: 隐藏状态的维度 (可以理解为记忆的“容量”)
        # num_layers: RNN的层数，我们先用1层
        # batch_first=True: 让输入的维度是 (batch, seq_len, features)，更直观
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=1, batch_first=True)

        # 定义一个全连接层，将RNN的输出映射到我们想要的预测值
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 初始化隐藏状态 h_0
        # 维度是 (num_layers, batch_size, hidden_size)
        h_0 = torch.zeros(1, x.size(0), self.hidden_size)

        # RNN的输出包括所有时间步的输出(out)和最后一个时间步的隐藏状态(h_n)
        rnn_out, h_n = self.rnn(x, h_0)

        # 我们只关心序列最后一个时间步的输出，用它来做预测
        # rnn_out 的维度是 (batch_size, seq_len, hidden_size)
        # rnn_out[:, -1, :] 选取了最后一个时间步的输出
        last_time_step_out = rnn_out[:, -1, :]

        # 将最后一个时间步的输出送入全连接层
        out = self.linear(last_time_step_out)
        return out


# 实例化模型、损失函数和优化器
model = SimpleRNN()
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

# 你会看到，RNN 能够大致学习到正弦波的趋势。但如果序列非常长，或者模式很复杂，它的表现就会下降。这就是长期依赖问题。
# 为什么 RNN 有长期依赖问题？
# 在反向传播时，梯度需要穿过所有的时间步。如果序列很长，梯度会进行很多次连乘。如果连乘的数字（雅可比矩阵的范数）小于1，梯度会趋近于0（梯度消失），模型学不到远距离的依赖。如果大于1，梯度会指数级增大（梯度爆炸）。

# 核心思想：什么是时序数据？为什么需要“记忆”？
# 第一站：循环神经网络 (Recurrent Neural Network, RNN)
# 原理：最简单的“记忆”形式。
# 问题：为什么它记不长？（梯度消失/爆炸）
# 复现：用 PyTorch 实现一个简单的 RNN 来预测正弦波。
# 第二站：长短期记忆网络 (Long Short-Term Memory, LSTM)
# 原理：如何通过“门”机制来解决长期记忆问题。
# 复现：将 RNN 模型替换为 LSTM，看看效果有何不同。
# 第三站：门控循环单元 (Gated Recurrent Unit, GRU)
# 原理：LSTM 的一个更简洁、高效的变体。
# 复现：再将模型替换为 GRU，对比三者的差异。
# 总结与展望