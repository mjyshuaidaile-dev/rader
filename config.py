# 配置文件
import os

# 数据路径
DATA_DIR = "events_128/events_128"
INDEX_FILE = "events_128/EventsIndex.csv"

# 模型参数
INPUT_FRAMES = 10  # 输入时间步长
OUTPUT_FRAMES = 3  # 预测未来3帧（对应1-3小时）
HIDDEN_SIZE = 32  # 保持较小以确保训练速度
NUM_LAYERS = 1  # 单层以加快训练
DROPOUT = 0.2

# 训练参数
BATCH_SIZE = 2  # 128x128需要更小的批次
LEARNING_RATE = 0.001
EPOCHS = 30  # 适当增加轮数
TRAIN_SPLIT = 0.8

# 数据参数
IMAGE_SIZE = 128  # 恢复到128x128
CHANNELS = 1

# 噪声处理参数
STATIC_NOISE_THRESHOLD = 0.15  # 静态噪声阈值
SUDDEN_CHANGE_THRESHOLD = 3.0  # 突变检测阈值（标准差倍数）

# 可视化参数
FPS_TARGET = 30
VISUALIZATION_PORT = 8080

# 模型保存路径
MODEL_SAVE_PATH = "models"
RESULTS_SAVE_PATH = "results"

# 普通 ConvLSTM（基线）与改进版权重路径（用于三列对比图）
BASELINE_MODEL_FILE = "baseline_convslstm.pth"
IMPROVED_MODEL_FILE = "improved_convslstm.pth"
BASELINE_MODEL_PATH = os.path.join(MODEL_SAVE_PATH, BASELINE_MODEL_FILE)
IMPROVED_MODEL_PATH = os.path.join(MODEL_SAVE_PATH, IMPROVED_MODEL_FILE)

# 改进版训练：可用略少轮次配合残差头更快收敛（可按需调整）
IMPROVED_EPOCHS = 20

# 创建必要的目录
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(RESULTS_SAVE_PATH, exist_ok=True)
