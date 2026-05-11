"""
工具函数
"""

import os
import torch
import matplotlib.pyplot as plt
import numpy as np


def save_checkpoint(state, filepath):
    """保存模型检查点"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)


def plot_training_history(history, save_path="training_history.png"):
    """绘制训练历史曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 损失曲线
    ax1.plot(epochs, history['train_loss'], 'b-', label='训练损失', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('损失曲线', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 准确率曲线
    ax2.plot(epochs, history['train_acc'], 'b-', label='训练准确率', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='验证准确率', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('准确率曲线', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([80, 100])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"训练历史图已保存: {save_path}")


def plot_confusion_matrix(cm, save_path="confusion_matrix.png"):
    """绘制混淆矩阵"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 归一化
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title('混淆矩阵 (归一化)', fontsize=14)
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_yticklabels([str(i) for i in range(10)])
    
    # 在每个格子里显示数值
    thresh = cm_normalized.max() / 2.
    for i in range(10):
        for j in range(10):
            val = cm[i, j]
            pct = cm_normalized[i, j]
            ax.text(j, i, f'{val}\n({pct:.1%})',
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > thresh else "black",
                    fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"混淆矩阵已保存: {save_path}")


def count_parameters(model):
    """计算模型参数数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


def visualize_dataset_samples(save_path="dataset_samples.png"):
    """可视化数据集中的样本"""
    from torchvision import datasets, transforms
    
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.flatten()
    
    for digit in range(10):
        # 找到每个数字的第一个样本
        idx = [i for i, (_, label) in enumerate(dataset) if label == digit][0]
        image, label = dataset[idx]
        
        ax = axes[digit]
        ax.imshow(image.squeeze().numpy(), cmap='gray')
        ax.set_title(f"标签: {label}", fontsize=12)
        ax.axis('off')
    
    plt.suptitle("MNIST 数据集样本", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"数据集样本图已保存: {save_path}")


if __name__ == "__main__":
    # 测试可视化数据集
    visualize_dataset_samples()
