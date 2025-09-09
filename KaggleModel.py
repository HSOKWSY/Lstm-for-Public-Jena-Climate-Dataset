import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# ==============================================================================
# 将所有类和函数的定义放在脚本的顶层，不要放在 if __name__ == '__main__' 内部
# ==============================================================================

class TimeSeriesDataset(Dataset):
    def __init__(self, data, lookback, delay, target_col='T (degC)'):
        self.data = data
        self.lookback = lookback
        self.delay = delay
        self.target_idx = data.columns.get_loc(target_col)

    def __len__(self):
        return len(self.data) - self.lookback - self.delay + 1

    def __getitem__(self, idx):
        x = self.data.iloc[idx: idx + self.lookback].values
        y = self.data.iloc[idx + self.lookback + self.delay - 1, self.target_idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=32, output_size=1, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.rnn.num_layers, x.size(0), self.rnn.hidden_size).to(x.device)
        rnn_out, h_n = self.rnn(x, h0)
        out = self.fc(rnn_out[:, -1, :])
        return out.squeeze()


class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32, output_size=1, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        lstm_out, _ = self.lstm(x, (h0, c0))
        out = self.fc(lstm_out[:, -1, :])
        return out.squeeze()


class SimpleGRU(nn.Module):
    def __init__(self, input_size, hidden_size=32, output_size=1, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.gru.num_layers, x.size(0), self.gru.hidden_size).to(x.device)
        gru_out, _ = self.gru(x, h0)
        out = self.fc(gru_out[:, -1, :])
        return out.squeeze()


def train_model(model, train_loader, val_loader, device, epochs=10):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(x_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                output = model(x_batch)
                loss = criterion(output, y_batch)
                total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")


def get_predictions(model, data_loader, device):
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            x_batch = x_batch.to(device)
            outputs = model(x_batch)
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(y_batch.cpu().numpy())
    return np.array(predictions), np.array(actuals)


def inverse_transform(scaler, data, col_name, df_cols):
    dummy_array = np.zeros((len(data), len(df_cols)))
    col_idx = df_cols.get_loc(col_name)
    dummy_array[:, col_idx] = data
    return scaler.inverse_transform(dummy_array)[:, col_idx]


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


# ==============================================================================
# if __name__ == '__main__' 块中只保留执行代码
# ==============================================================================

if __name__ == '__main__':
    # --- 步骤 1: 加载和基础预处理 ---
    df = pd.read_csv('jena_climate_2009_2016.csv')
    df['Date Time'] = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S')
    df.set_index('Date Time', inplace=True)
    df = df.resample('1H').mean()
    df.interpolate(inplace=True)

    wv = df.pop('wv (m/s)')
    max_wv = df.pop('max. wv (m/s)')
    wd_rad = df.pop('wd (deg)') * np.pi / 180
    df['Wx'] = wv * np.cos(wd_rad)
    df['Wy'] = wv * np.sin(wd_rad)
    df['max Wx'] = max_wv * np.cos(wd_rad)
    df['max Wy'] = max_wv * np.sin(wd_rad)

    # --- 步骤 2: 数据集划分与缩放 ---
    n = len(df)
    train_df = df[0:int(n * 0.7)]
    val_df = df[int(n * 0.7):int(n * 0.9)]
    test_df = df[int(n * 0.9):]

    scaler = StandardScaler()
    train_df_scaled = scaler.fit_transform(train_df)
    val_df_scaled = scaler.transform(val_df)
    test_df_scaled = scaler.transform(test_df)

    train_df_scaled = pd.DataFrame(train_df_scaled, index=train_df.index, columns=train_df.columns)
    val_df_scaled = pd.DataFrame(val_df_scaled, index=val_df.index, columns=val_df.columns)
    test_df_scaled = pd.DataFrame(test_df_scaled, index=test_df.index, columns=test_df.columns)

    # --- 步骤 3: 创建 Dataset 和 DataLoader 实例 ---
    LOOKBACK = 120
    DELAY = 24
    BATCH_SIZE = 256

    train_dataset = TimeSeriesDataset(train_df_scaled, LOOKBACK, DELAY)
    val_dataset = TimeSeriesDataset(val_df_scaled, LOOKBACK, DELAY)
    test_dataset = TimeSeriesDataset(test_df_scaled, LOOKBACK, DELAY)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # --- 步骤 4 & 5: 实例化、训练和评估模型 ---
    input_features = train_df.shape[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    print("\n--- Training RNN ---")
    rnn_model = SimpleRNN(input_size=input_features)
    train_model(rnn_model, train_loader, val_loader, device, epochs=5)

    print("\n--- Training LSTM ---")
    lstm_model = SimpleLSTM(input_size=input_features)
    train_model(lstm_model, train_loader, val_loader, device, epochs=5)

    print("\n--- Training GRU ---")
    gru_model = SimpleGRU(input_size=input_features)
    train_model(gru_model, train_loader, val_loader, device, epochs=5)

    # --- 步骤 6: 结果可视化与比较 ---
    rnn_preds, test_actuals = get_predictions(rnn_model, test_loader, device)
    lstm_preds, _ = get_predictions(lstm_model, test_loader, device)
    gru_preds, _ = get_predictions(gru_model, test_loader, device)

    df_columns = train_df.columns
    test_actuals_inv = inverse_transform(scaler, test_actuals, 'T (degC)', df_columns)
    rnn_preds_inv = inverse_transform(scaler, rnn_preds, 'T (degC)', df_columns)
    lstm_preds_inv = inverse_transform(scaler, lstm_preds, 'T (degC)', df_columns)
    gru_preds_inv = inverse_transform(scaler, gru_preds, 'T (degC)', df_columns)

    plt.figure(figsize=(18, 8))
    plot_len = 200
    plt.plot(test_actuals_inv[:plot_len], label='Actual Temperature', color='black', linewidth=2)
    plt.plot(rnn_preds_inv[:plot_len], label='RNN Predictions', color='red', linestyle='--')
    plt.plot(lstm_preds_inv[:plot_len], label='LSTM Predictions', color='blue', linestyle='--')
    plt.plot(gru_preds_inv[:plot_len], label='GRU Predictions', color='green', linestyle='--')
    plt.title('Temperature Prediction Comparison (Next 24 Hours)')
    plt.xlabel('Time Steps (Hours)')
    plt.ylabel('Temperature (degC)')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"RNN Test RMSE: {rmse(test_actuals_inv, rnn_preds_inv):.4f} degC")
    print(f"LSTM Test RMSE: {rmse(test_actuals_inv, lstm_preds_inv):.4f} degC")
    print(f"GRU Test RMSE: {rmse(test_actuals_inv, gru_preds_inv):.4f} degC")