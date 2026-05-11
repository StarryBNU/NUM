"""
模型单元测试
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from src.model import SimpleNN, CNN, get_model


def test_simple_nn_forward():
    """测试全连接网络前向传播"""
    model = SimpleNN()
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10), f"输出形状错误: {out.shape}"


def test_cnn_forward():
    """测试 CNN 前向传播"""
    model = CNN()
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10), f"输出形状错误: {out.shape}"


def test_get_model():
    """测试模型工厂函数"""
    simple = get_model("simple")
    cnn = get_model("cnn")
    assert isinstance(simple, SimpleNN)
    assert isinstance(cnn, CNN)


def test_model_parameters():
    """测试模型参数数量"""
    simple = SimpleNN()
    cnn = CNN()
    
    simple_params = sum(p.numel() for p in simple.parameters())
    cnn_params = sum(p.numel() for p in cnn.parameters())
    
    assert simple_params > 0, "SimpleNN 没有参数"
    assert cnn_params > 0, "CNN 没有参数"
    print(f"\nSimpleNN 参数量: {simple_params:,}")
    print(f"CNN 参数量: {cnn_params:,}")


def test_model_gradient():
    """测试梯度回传"""
    model = CNN()
    x = torch.randn(4, 1, 28, 28)
    target = torch.randint(0, 10, (4,))
    
    output = model(x)
    loss = torch.nn.CrossEntropyLoss()(output, target)
    loss.backward()
    
    # 检查是否有梯度
    has_grad = any(p.grad is not None for p in model.parameters())
    assert has_grad, "模型没有计算梯度"


if __name__ == "__main__":
    print("运行模型测试...")
    test_simple_nn_forward()
    print("✓ SimpleNN 前向传播测试通过")
    
    test_cnn_forward()
    print("✓ CNN 前向传播测试通过")
    
    test_get_model()
    print("✓ 模型工厂函数测试通过")
    
    test_model_parameters()
    print("✓ 模型参数量测试通过")
    
    test_model_gradient()
    print("✓ 梯度回传测试通过")
    
    print("\n所有测试通过！")
