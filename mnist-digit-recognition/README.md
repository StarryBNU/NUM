# MNIST 数字识别深度学习项目

基于 PyTorch 实现的 MNIST 手写数字识别项目，包含两种模型架构（全连接网络和 CNN），以及完整的训练、评估和预测流程。

## 项目结构

```
mnist-digit-recognition/
├── config.py              # 项目配置文件
├── main.py                # 主入口脚本
├── requirements.txt       # 依赖包
├── README.md              # 项目说明
├── data/                  # 数据集目录（自动下载）
├── models/                # 模型保存目录
│   ├── mnist_model.pth    # 最后保存的模型
│   └── mnist_best.pth     # 最佳模型
├── src/                   # 源代码
│   ├── model.py           # 模型定义
│   ├── data_loader.py     # 数据加载
│   ├── train.py           # 训练脚本
│   ├── evaluate.py        # 评估脚本
│   ├── predict.py         # 预测脚本
│   └── utils.py           # 工具函数
└── notebooks/             # Jupyter Notebooks
```

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0
- torchvision
- matplotlib
- numpy
- scikit-learn
- tqdm

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 训练模型

```bash
# 使用 CNN 模型训练（推荐，准确率 ~99%+）
python main.py train --model cnn

# 使用简单的全连接网络训练
python main.py train --model simple

# 从上次保存的模型继续训练
python main.py train --model cnn --resume
```

### 2. 评估模型

```bash
# 基础评估
python main.py evaluate --model cnn

# 评估并分析错误样本
python main.py evaluate --model cnn --analyze
```

### 3. 预测

```bash
# 交互式预测（随机选取测试集样本）
python main.py predict --model cnn --interactive

# 对单张图片进行预测
python main.py predict --model cnn --image path/to/your/image.png
```

## 模型架构

### 1. SimpleNN（全连接网络）
- 输入层: 784 (28×28)
- 隐藏层1: 128 + ReLU + Dropout
- 隐藏层2: 128 + ReLU + Dropout
- 输出层: 10 (数字 0-9)

### 2. CNN（卷积神经网络） ⭐推荐
- Conv2d(1→32) + BN + ReLU
- Conv2d(32→32) + BN + ReLU + MaxPool + Dropout
- Conv2d(32→64) + BN + ReLU
- Conv2d(64→64) + BN + ReLU + MaxPool + Dropout
- FC(3136→512) + BN + ReLU + Dropout
- FC(512→10)

## 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| Epochs | 10 | 训练轮数 |
| Batch Size | 64 | 批次大小 |
| Learning Rate | 0.001 | 学习率 |
| Optimizer | Adam | 优化器 |
| Weight Decay | 1e-4 | L2 正则化 |

可在 `config.py` 中修改这些参数。

## 预期性能

| 模型 | 参数量 | 测试准确率 |
|------|--------|-----------|
| SimpleNN | ~100K | ~97-98% |
| CNN | ~500K | ~99.3-99.5% |

## 可视化输出

训练过程中会生成以下图表：
- `training_history.png`: 损失和准确率曲线
- `confusion_matrix.png`: 混淆矩阵
- `predictions.png`: 预测结果展示
- `error_analysis.png`: 错误样本分析（可选）
- `single_prediction.png`: 单张图片预测结果

## 使用自定义图片预测

图片要求：
- 格式: PNG, JPG, JPEG
- 内容: 单个手写数字
- 背景: 白色或浅色背景，黑色或深色数字
- 尺寸: 任意（会自动调整为 28×28）

```python
from src.predict import predict, load_model, visualize_prediction

model = load_model("./models/mnist_best.pth", model_type="cnn")
result = predict(model, "your_image.png")
print(f"预测结果: {result['prediction']}")
visualize_prediction(result)
```

## 许可证

MIT License
