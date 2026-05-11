"""
模型评估脚本
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

import config
from src.model import get_model
from src.data_loader import get_data_loaders
from src.utils import plot_confusion_matrix


def evaluate(model_path=None, model_type="cnn"):
    """
    评估模型性能
    
    Args:
        model_path: 模型文件路径，默认使用最佳模型
        model_type: 模型类型
    """
    if model_path is None:
        model_path = config.BEST_MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 train.py 训练模型")
        return
    
    print(f"使用设备: {config.DEVICE}")
    print(f"加载模型: {model_path}")
    
    # 加载数据
    _, test_loader = get_data_loaders(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    
    # 加载模型
    model = get_model(model_type).to(config.DEVICE)
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 收集所有预测和真实标签
    all_preds = []
    all_labels = []
    all_probs = []
    test_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 计算总体指标
    accuracy = (all_preds == all_labels).mean() * 100
    avg_loss = test_loss / len(test_loader)
    
    print(f"\n{'='*50}")
    print("评估结果")
    print(f"{'='*50}")
    print(f"测试样本数: {len(all_labels)}")
    print(f"平均损失: {avg_loss:.4f}")
    print(f"总体准确率: {accuracy:.2f}%")
    
    # 分类报告
    print(f"\n{'='*50}")
    print("分类报告")
    print(f"{'='*50}")
    print(classification_report(
        all_labels, all_preds,
        target_names=[str(i) for i in range(10)],
        digits=4
    ))
    
    # 每个数字的准确率
    print(f"\n{'='*50}")
    print("每个数字的准确率")
    print(f"{'='*50}")
    for i in range(10):
        mask = all_labels == i
        if mask.sum() > 0:
            digit_acc = (all_preds[mask] == all_labels[mask]).mean() * 100
            print(f"数字 {i}: {digit_acc:.2f}% ({mask.sum()} 个样本)")
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm)
    
    return accuracy, cm


def analyze_errors(model_path=None, model_type="cnn", num_samples=16):
    """
    分析错误预测样本
    
    Args:
        model_path: 模型路径
        model_type: 模型类型
        num_samples: 显示的样本数
    """
    if model_path is None:
        model_path = config.BEST_MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    import matplotlib.pyplot as plt
    from torchvision import datasets, transforms
    
    print("分析错误预测样本...")
    
    # 加载模型
    model = get_model(model_type).to(config.DEVICE)
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载测试集（不做归一化，方便可视化）
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(
        root=config.DATA_DIR, train=False, download=True, transform=transform
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False
    )
    
    # 收集错误样本
    errors = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images_norm = transforms.Normalize((0.1307,), (0.3081,))(images)
            images_norm = images_norm.to(config.DEVICE)
            outputs = model(images_norm)
            _, predicted = outputs.max(1)
            
            mask = predicted.cpu() != labels
            if mask.any():
                for i in range(len(mask)):
                    if mask[i]:
                        errors.append({
                            'image': images[i],
                            'true': labels[i].item(),
                            'pred': predicted[i].item(),
                            'prob': torch.softmax(outputs[i], dim=0)[predicted[i]].item()
                        })
            if len(errors) >= num_samples:
                break
    
    errors = errors[:num_samples]
    
    # 可视化错误样本
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    
    for i, err in enumerate(errors):
        ax = axes[i]
        img = err['image'].squeeze().numpy()
        ax.imshow(img, cmap='gray')
        ax.set_title(f"真实: {err['true']}, 预测: {err['pred']}\n置信度: {err['prob']:.2%}",
                     color='red', fontsize=10)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(len(errors), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle("错误预测样本分析", fontsize=14)
    plt.tight_layout()
    plt.savefig("error_analysis.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("错误分析图已保存为 error_analysis.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="评估 MNIST 模型")
    parser.add_argument("--model", type=str, default="cnn", choices=["simple", "cnn"],
                        help="模型类型")
    parser.add_argument("--weights", type=str, default=None,
                        help="模型权重文件路径")
    parser.add_argument("--analyze", action="store_true",
                        help="分析错误样本")
    args = parser.parse_args()
    
    evaluate(model_path=args.weights, model_type=args.model)
    
    if args.analyze:
        analyze_errors(model_path=args.weights, model_type=args.model)
