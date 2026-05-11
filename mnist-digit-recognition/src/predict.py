"""
预测/推理脚本
支持单张图片预测和批量预测
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import config
from src.model import get_model


def load_model(model_path=None, model_type="cnn"):
    """加载训练好的模型"""
    if model_path is None:
        model_path = config.BEST_MODEL_PATH
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model = get_model(model_type).to(config.DEVICE)
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def preprocess_image(image_path):
    """
    预处理图像
    支持文件路径、PIL Image 或 numpy 数组
    """
    from torchvision import transforms
    
    # 加载图像
    if isinstance(image_path, str):
        image = Image.open(image_path).convert('L')  # 转为灰度图
    elif isinstance(image_path, np.ndarray):
        image = Image.fromarray(image_path).convert('L')
    elif isinstance(image_path, Image.Image):
        image = image_path.convert('L')
    else:
        raise ValueError("不支持的图像类型")
    
    # 调整大小为 28x28
    image = image.resize((28, 28))
    
    # 转换为张量并归一化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    tensor = transform(image).unsqueeze(0)  # 添加 batch 维度
    return tensor, image


def predict(model, image_input):
    """
    对单张图像进行预测
    
    Args:
        model: 加载的模型
        image_input: 图像路径、PIL Image 或 numpy 数组
        
    Returns:
        prediction: 预测的数字
        confidence: 置信度
        probabilities: 所有数字的概率分布
    """
    tensor, original_image = preprocess_image(image_input)
    tensor = tensor.to(config.DEVICE)
    
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = probabilities.max(1)
    
    return {
        'prediction': prediction.item(),
        'confidence': confidence.item(),
        'probabilities': probabilities.squeeze().cpu().numpy(),
        'original_image': original_image
    }


def visualize_prediction(result, save_path=None):
    """可视化预测结果"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # 显示图像
    ax1.imshow(result['original_image'], cmap='gray')
    ax1.set_title(f"预测结果: {result['prediction']}\n置信度: {result['confidence']:.2%}",
                  fontsize=14, color='green' if result['confidence'] > 0.9 else 'orange')
    ax1.axis('off')
    
    # 显示概率分布
    digits = list(range(10))
    probs = result['probabilities']
    colors = ['green' if p == result['prediction'] else 'gray' for p in digits]
    
    ax2.bar(digits, probs, color=colors, edgecolor='black')
    ax2.set_xlabel("数字", fontsize=12)
    ax2.set_ylabel("概率", fontsize=12)
    ax2.set_title("概率分布", fontsize=14)
    ax2.set_xticks(digits)
    ax2.set_ylim(0, 1)
    
    # 在柱子上标注概率值
    for i, p in enumerate(probs):
        ax2.text(i, p + 0.02, f'{p:.2%}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"预测结果已保存: {save_path}")
    
    plt.show()
    return fig


def predict_batch(model, image_paths):
    """批量预测"""
    results = []
    for path in image_paths:
        result = predict(model, path)
        results.append(result)
    return results


def interactive_predict(model_path=None, model_type="cnn"):
    """交互式预测：从测试集中随机选取样本进行预测"""
    from torchvision import datasets, transforms
    
    print("加载模型...")
    model = load_model(model_path, model_type)
    
    # 加载测试集
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(
        root=config.DATA_DIR, train=False, download=True, transform=transform
    )
    
    print("\n随机选取 9 个测试样本进行预测...")
    indices = np.random.choice(len(test_dataset), 9, replace=False)
    
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        image, label = test_dataset[idx]
        
        # 预测（使用归一化后的图像）
        image_norm = transforms.Normalize((0.1307,), (0.3081,))(image)
        image_input = (image_norm.unsqueeze(0)).to(config.DEVICE)
        
        with torch.no_grad():
            output = model(image_input)
            probs = torch.softmax(output, dim=1)
            confidence, pred = probs.max(1)
        
        # 显示结果
        ax = axes[i]
        img_display = image.squeeze().numpy()
        ax.imshow(img_display, cmap='gray')
        
        color = 'green' if pred.item() == label else 'red'
        ax.set_title(f"真实: {label}, 预测: {pred.item()}\n置信度: {confidence.item():.2%}",
                     color=color, fontsize=10)
        ax.axis('off')
    
    plt.suptitle("MNIST 数字识别预测结果", fontsize=14)
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("预测结果图已保存为 predictions.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MNIST 数字识别预测")
    parser.add_argument("--model", type=str, default="cnn", choices=["simple", "cnn"],
                        help="模型类型")
    parser.add_argument("--weights", type=str, default=None,
                        help="模型权重文件路径")
    parser.add_argument("--image", type=str, default=None,
                        help="单张图片路径")
    parser.add_argument("--interactive", action="store_true",
                        help="交互式预测（随机选取测试样本）")
    args = parser.parse_args()
    
    if args.image:
        # 单张图片预测
        model = load_model(args.weights, args.model)
        result = predict(model, args.image)
        print(f"\n预测结果: {result['prediction']}")
        print(f"置信度: {result['confidence']:.2%}")
        visualize_prediction(result, save_path="single_prediction.png")
    elif args.interactive:
        # 交互式预测
        interactive_predict(args.weights, args.model)
    else:
        # 默认执行交互式预测
        interactive_predict(args.weights, args.model)
