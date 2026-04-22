# 128x128预测脚本
import torch
import numpy as np
import os
import json
from torch.utils.data import DataLoader
from model import RadarLSTMPredictor
from metrics import calculate_all_metrics
from visualization import RadarVisualizer
import matplotlib.pyplot as plt
import config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class SimpleDataset:
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).unsqueeze(2)
        self.y = torch.FloatTensor(y).unsqueeze(2)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def main():
    print("=" * 60)
    print("雷达信号预测与可视化")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    
    # 加载模型
    print("\n加载模型...")
    model = RadarLSTMPredictor(
        input_channels=1,
        hidden_channels=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        output_frames=config.OUTPUT_FRAMES,
        dropout=config.DROPOUT
    ).to(device)
    
    checkpoint = torch.load('models/best_model.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"模型已加载 (Epoch {checkpoint['epoch']+1})")
    print(f"最佳验证损失: {checkpoint['best_val_loss']:.6f}")
    
    # 加载测试数据
    print("\n加载测试数据...")
    data = np.load("processed_data.npz")
    X = data['X']
    y = data['y']
    
    # 使用最后20%作为测试集
    test_size = int(0.2 * len(X))
    X_test = X[-test_size:]
    y_test = y[-test_size:]
    print(f"测试集大小: {len(X_test)}")
    
    # 创建数据集
    test_dataset = SimpleDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
    
    # 预测
    print("\n开始预测...")
    all_predictions = []
    all_targets = []
    all_inputs = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            predictions = model(inputs)
            
            all_inputs.append(inputs.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.numpy())
    
    all_inputs = np.concatenate(all_inputs, axis=0)
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    print(f"预测形状: {all_predictions.shape}")
    
    # 计算指标
    print("\n计算评估指标...")
    metrics_list = []
    for i in range(len(all_predictions)):
        metrics = calculate_all_metrics(all_predictions[i], all_targets[i])
        metrics_list.append(metrics)
    
    # 平均指标
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = float(np.mean([m[key] for m in metrics_list]))
    
    print("\n测试集平均指标:")
    for key, value in avg_metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # 保存指标
    os.makedirs("results", exist_ok=True)
    with open('results/test_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(avg_metrics, f, indent=4, ensure_ascii=False)
    print("\n指标已保存到 results/test_metrics.json")
    
    # 可视化
    print("\n生成可视化...")
    visualizer = RadarVisualizer()
    
    # 选择5个样本进行可视化
    num_samples = min(5, len(all_predictions))
    for i in range(num_samples):
        print(f"  处理样本 {i+1}/{num_samples}...")
        
        inputs_np = all_inputs[i].squeeze()
        targets_np = all_targets[i].squeeze()
        predictions_np = all_predictions[i].squeeze()
        
        # 对比图
        save_path = f'results/comparison_sample_{i+1}.png'
        visualizer.plot_comparison(
            inputs_np, targets_np, predictions_np,
            uncertainty=None, save_path=save_path
        )
        
        # 动画
        combined_seq = np.concatenate([inputs_np, predictions_np], axis=0)
        anim_path = f'results/animation_sample_{i+1}.gif'
        visualizer.create_animation(combined_seq, anim_path, fps=2,
                                    title=f'雷达回波预测动画 (样本 {i+1})')
        
        # 3D表面图
        surface_path = f'results/3d_surface_sample_{i+1}.png'
        visualizer.plot_3d_surface(predictions_np[-1],
                                   title=f'预测帧3 - 3D视图 (样本 {i+1})',
                                   save_path=surface_path)
        
        # 剖面图
        section_path = f'results/cross_section_sample_{i+1}.png'
        visualizer.plot_cross_section(predictions_np[-1], save_path=section_path)
    
    # 导出Web可视化数据
    print("\n导出Web可视化数据...")
    sample_pred = all_predictions[0].squeeze()
    web_data = {
        'frames': sample_pred.tolist(),
        'shape': list(sample_pred.shape),
        'min_value': float(sample_pred.min()),
        'max_value': float(sample_pred.max()),
        'metrics': avg_metrics
    }
    
    with open('results/web_visualization_data.json', 'w', encoding='utf-8') as f:
        json.dump(web_data, f, ensure_ascii=False)
    print("Web可视化数据已导出")
    
    print("\n" + "=" * 60)
    print("✅ 预测和可视化完成！")
    print(f"所有结果已保存到 results/ 目录")
    print("=" * 60)
    print("\n📊 查看结果:")
    print("  - 训练曲线: results/training_curves.png")
    print("  - 预测对比: results/comparison_sample_*.png")
    print("  - 动画: results/animation_sample_*.gif")
    print("  - 3D视图: results/3d_surface_sample_*.png")
    print("  - 剖面分析: results/cross_section_sample_*.png")
    print("\n🌐 Web可视化:")
    print("  在浏览器中打开 web_visualization.html")

if __name__ == "__main__":
    main()
