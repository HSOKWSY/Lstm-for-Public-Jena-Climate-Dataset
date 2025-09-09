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


class SimpleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size

        # 把 nn.RNN 换成 nn.LSTM
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)

        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # LSTM的隐藏状态有两个部分：h_0 (hidden state) 和 c_0 (cell state)
        h_0 = torch.zeros(1, x.size(0), self.hidden_size)
        c_0 = torch.zeros(1, x.size(0), self.hidden_size)

        # LSTM的输出也多了一个 cell state
        lstm_out, (h_n, c_n) = self.lstm(x, (h_0, c_0))

        last_time_step_out = lstm_out[:, -1, :]
        out = self.linear(last_time_step_out)
        return out


# 实例化模型、损失函数和优化器
model = SimpleLSTM()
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

# LSTM (Long Short-Term Memory) 就是为了解决这个问题而生的。
# 核心思想：门 (Gates)
# LSTM 引入了一个“细胞状态”（Cell State），像一条传送带，让信息可以很顺畅地传递下去。然后，它设计了三个精巧的“门”来控制这条传送带上的信息：
# 遗忘门 (Forget Gate)：决定从细胞状态中丢弃哪些旧信息。
# 输入门 (Input Gate)：决定让哪些新信息更新到细胞状态中。
# 输出门 (Output Gate)：决定从细胞状态中输出什么作为当前时间步的隐藏状态。