"""项目配置文件"""

import torch

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据集配置
DATA_DIR = "./data"
BATCH_SIZE = 64
NUM_WORKERS = 4

# 模型配置
INPUT_SIZE = 28 * 28  # MNIST 图像尺寸
HIDDEN_SIZE = 128
NUM_CLASSES = 10      # 数字 0-9
DROPOUT_RATE = 0.2

# 训练配置
EPOCHS = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# 保存配置
MODEL_SAVE_PATH = "./models/mnist_model.pth"
BEST_MODEL_PATH = "./models/mnist_best.pth"

# 日志配置
LOG_INTERVAL = 100  # 每多少个 batch 打印一次日志
