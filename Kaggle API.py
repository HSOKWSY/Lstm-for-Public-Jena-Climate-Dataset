import pandas as pd
import zipfile
import os

# --- 使用 Kaggle API 下载数据集 ---
# 注意：你需要先完成上面的 Kaggle API 配置
# 如果不想用 API，也可以手动从 Kaggle 网站下载并解压
dataset_ref = 'mnassrib/jena-climate'
download_path = './jena_climate'

if not os.path.exists(download_path):
    os.makedirs(download_path)
    print(f"Downloading dataset to {download_path}...")
    # 在命令行中运行，或者使用 os.system
    os.system(f'kaggle datasets download -d {dataset_ref} -p {download_path}')

    # --- 解压文件 ---
    zip_file_path = os.path.join(download_path, 'jena-climate.zip')
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall(download_path)
    print("Unzipped successfully.")

# --- 加载数据并进行基础预处理 ---
csv_path = os.path.join(download_path, 'jena_climate_2009_2016.csv')
df = pd.read_csv(csv_path)

print("--- 原始数据信息 ---")
print(df.head())
print(df.info())

# --- 关键预处理步骤：处理时间列 ---
# 1. 将 'Date Time' 列转换为 datetime 对象
df['Date Time'] = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S')

# 2. 将 'Date Time' 设置为索引，这对于时间序列分析至关重要
df.set_index('Date Time', inplace=True)

# 3. 检查是否有缺失值
print(f"\n--- 缺失值统计 ---\n{df.isnull().sum()}")

# 4. 选择我们关心的几个特征进行可视化
features_to_plot = ['T (degC)', 'p (mbar)', 'rh (%)']
df[features_to_plot].plot(subplots=True, figsize=(15, 8))
plt.suptitle('Jena Climate Data Overview', size=16)
plt.show()

print("\n--- 处理后的数据信息 (时间已设为索引) ---")
print(df.head())