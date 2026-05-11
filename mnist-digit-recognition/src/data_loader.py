"""
MNIST 数据加载器
自动下载并预处理 MNIST 数据集
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_data_loaders(data_dir="./data", batch_size=64, num_workers=4):
    """
    获取 MNIST 训练和测试数据加载器
    
    Args:
        data_dir: 数据存储目录
        batch_size: 批次大小
        num_workers: 数据加载的线程数
        
    Returns:
        train_loader, test_loader
    """
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),  # 转换为张量，并归一化到 [0, 1]
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 的标准化参数
    ])
    
    # 加载训练集
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    # 加载测试集
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载
    train_loader, test_loader = get_data_loaders()
    
    print(f"训练集批次数量: {len(train_loader)}")
    print(f"测试集批次数量: {len(test_loader)}")
    
    # 查看一个批次的数据
    images, labels = next(iter(train_loader))
    print(f"图像张量形状: {images.shape}")  # [batch_size, 1, 28, 28]
    print(f"标签张量形状: {labels.shape}")  # [batch_size]
    print(f"标签示例: {labels[:10]}")
