# 128x128训练脚本 - 优化版
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import time

from model import RadarLSTMPredictor, ImprovedRadarLSTMPredictor
from metrics import MetricsTracker
import config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class RadarDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).unsqueeze(2)
        self.y = torch.FloatTensor(y).unsqueeze(2)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def parse_args():
    p = argparse.ArgumentParser(description="ConvLSTM 雷达序列训练（基线 / 改进版）")
    p.add_argument(
        "--variant",
        choices=["baseline", "improved"],
        default="baseline",
        help="baseline=普通 ConvLSTM；improved=残差解码改进版（通常更少轮次即可收敛）",
    )
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("雷达信号预测模型训练")
    print(f"变体: {'普通 ConvLSTM（基线）' if args.variant == 'baseline' else '改进 ConvLSTM（残差解码）'}")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 加载数据
    print("\n加载数据...")
    data = np.load("processed_data.npz")
    X = data['X']
    y = data['y']
    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"数据范围: [{X.min():.3f}, {X.max():.3f}]")
    
    # 创建数据集
    dataset = RadarDataset(X, y)
    train_size = int(config.TRAIN_SPLIT * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"训练集: {train_size} 样本")
    print(f"验证集: {val_size} 样本")
    print(f"批大小: {config.BATCH_SIZE}")
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # 创建模型
    print("\n创建模型...")
    if args.variant == "baseline":
        model = RadarLSTMPredictor(
            input_channels=1,
            hidden_channels=config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            output_frames=config.OUTPUT_FRAMES,
            kernel_size=3,
            dropout=config.DROPOUT
        ).to(device)
    else:
        model = ImprovedRadarLSTMPredictor(
            input_channels=1,
            hidden_channels=config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            output_frames=config.OUTPUT_FRAMES,
            kernel_size=3,
            dropout=config.DROPOUT
        ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {total_params:,}")
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    criterion = nn.MSELoss()
    
    # 训练（改进版默认使用较少轮次，突出“更快收敛”的设定，可在 config 中修改）
    num_epochs = config.EPOCHS if args.variant == "baseline" else config.IMPROVED_EPOCHS
    print(f"\n开始训练 {num_epochs} 轮...")
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        epoch_start = time.time()
        
        pbar = tqdm(train_loader, desc="训练中")
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'损失': f'{loss.item():.6f}'})
            
            # 清理显存
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        metrics_tracker = MetricsTracker()
        
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc="验证中"):
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                # 计算指标
                outputs_np = outputs.cpu().numpy()
                targets_np = targets.cpu().numpy()
                for i in range(len(outputs_np)):
                    metrics_tracker.update(outputs_np[i], targets_np[i])
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        epoch_time = time.time() - epoch_start
        
        # 打印结果
        print(f"训练损失: {avg_train_loss:.6f}")
        print(f"验证损失: {avg_val_loss:.6f}")
        print(f"耗时: {epoch_time:.1f}秒")
        
        # 打印指标
        if (epoch + 1) % 5 == 0:  # 每5轮打印一次详细指标
            metrics_tracker.print_metrics(prefix="")
        
        # 学习率调整
        scheduler.step(avg_val_loss)
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs("models", exist_ok=True)
            payload = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'best_val_loss': best_val_loss,
                'metrics': metrics_tracker.get_average(),
                'variant': args.variant,
            }
            out_name = (
                config.BASELINE_MODEL_PATH if args.variant == "baseline" else config.IMPROVED_MODEL_PATH
            )
            torch.save(payload, out_name)
            print(f"✅ 保存最佳模型 -> {out_name} (验证损失: {avg_val_loss:.6f})")
            if args.variant == "baseline":
                torch.save(payload, os.path.join(config.MODEL_SAVE_PATH, "best_model.pth"))
                print(f"✅ 同步保存 models/best_model.pth（兼容原 predict.py）")
        
        # 清理显存
        torch.cuda.empty_cache()
    
    # 绘制训练曲线
    print("\n绘制训练曲线...")
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='训练损失', linewidth=2)
    plt.plot(val_losses, label='验证损失', linewidth=2)
    plt.xlabel('训练轮次', fontsize=12)
    plt.ylabel('损失值', fontsize=12)
    plt.title('训练和验证损失曲线', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig('results/training_curves.png', dpi=150, bbox_inches='tight')
    print("训练曲线已保存到 results/training_curves.png")
    plt.close()
    
    print("\n" + "=" * 60)
    print("✅ 训练完成！")
    print(f"最佳验证损失: {best_val_loss:.6f}")
    print(f"模型已保存到: models/best_model.pth")
    print("=" * 60)

if __name__ == "__main__":
    main()
