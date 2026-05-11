"""
模型训练脚本
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import config
from src.model import get_model
from src.data_loader import get_data_loaders
from src.utils import save_checkpoint, plot_training_history


def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # 更新进度条
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            pbar.set_postfix({
                'loss': f'{running_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def validate(model, test_loader, criterion, device):
    """验证模型"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Validating", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'acc': f'{100. * correct / total:.2f}%'})
    
    epoch_loss = running_loss / len(test_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def train(model_type="cnn", resume=False):
    """
    训练模型
    
    Args:
        model_type: 模型类型 ('simple' 或 'cnn')
        resume: 是否从上次保存的模型继续训练
    """
    print(f"使用设备: {config.DEVICE}")
    print(f"模型类型: {model_type}")
    
    # 加载数据
    print("\n加载数据集...")
    train_loader, test_loader = get_data_loaders(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"测试样本数: {len(test_loader.dataset)}")
    
    # 创建模型
    print("\n初始化模型...")
    model = get_model(model_type).to(config.DEVICE)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    start_epoch = 0
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    # 恢复训练
    if resume and os.path.exists(config.MODEL_SAVE_PATH):
        print(f"\n从 {config.MODEL_SAVE_PATH} 恢复训练...")
        checkpoint = torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint['best_acc']
        history = checkpoint.get('history', history)
        print(f"从 epoch {start_epoch} 继续训练")
    
    # 训练循环
    print(f"\n开始训练，共 {config.EPOCHS} 个 epoch...")
    for epoch in range(start_epoch, config.EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{config.EPOCHS}]")
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE
        )
        
        # 验证
        val_loss, val_acc = validate(
            model, test_loader, criterion, config.DEVICE
        )
        
        # 学习率调整
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'history': history,
            }, config.BEST_MODEL_PATH)
            print(f"✓ 最佳模型已保存 (Acc: {best_acc:.2f}%)")
        
        # 定期保存
        if (epoch + 1) % 5 == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'history': history,
            }, config.MODEL_SAVE_PATH)
    
    # 保存最终模型
    save_checkpoint({
        'epoch': config.EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'history': history,
    }, config.MODEL_SAVE_PATH)
    
    print(f"\n{'='*50}")
    print(f"训练完成！最佳验证准确率: {best_acc:.2f}%")
    print(f"{'='*50}")
    
    # 绘制训练曲线
    plot_training_history(history)
    
    return model, history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="训练 MNIST 数字识别模型")
    parser.add_argument("--model", type=str, default="cnn", choices=["simple", "cnn"],
                        help="模型类型: simple (全连接) 或 cnn (卷积网络)")
    parser.add_argument("--resume", action="store_true", help="从上次保存的模型继续训练")
    args = parser.parse_args()
    
    train(model_type=args.model, resume=args.resume)
