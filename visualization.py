# 可视化模块
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
import os
import config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

class RadarVisualizer:
    """雷达信号可视化器"""
    
    def __init__(self, figsize=(15, 5)):
        self.figsize = figsize
        
        # 创建雷达配色方案（类似气象雷达）
        colors = ['#FFFFFF', '#00FFFF', '#0000FF', '#00FF00', 
                  '#FFFF00', '#FF0000', '#FF00FF']
        n_bins = 256
        self.cmap = LinearSegmentedColormap.from_list('radar', colors, N=n_bins)
    
    def plot_single_frame(self, data, title="雷达回波", save_path=None):
        """绘制单帧雷达图像"""
        plt.figure(figsize=(8, 8))
        plt.imshow(data, cmap=self.cmap, vmin=0, vmax=1)
        plt.colorbar(label='信号强度')
        plt.title(title)
        plt.xlabel('X')
        plt.ylabel('Y')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图像已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_sequence(self, sequence, titles=None, save_path=None):
        """绘制时间序列"""
        n_frames = len(sequence)
        cols = min(5, n_frames)
        rows = (n_frames + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
        if n_frames == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i in range(n_frames):
            im = axes[i].imshow(sequence[i], cmap=self.cmap, vmin=0, vmax=1)
            if titles and i < len(titles):
                axes[i].set_title(titles[i])
            else:
                axes[i].set_title(f'帧 {i+1}')
            axes[i].axis('off')
        
        # 隐藏多余的子图
        for i in range(n_frames, len(axes)):
            axes[i].axis('off')
        
        plt.colorbar(im, ax=axes, label='信号强度', fraction=0.046, pad=0.04)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"序列图像已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_comparison(self, input_seq, target_seq, pred_seq, 
                       uncertainty=None, save_path=None):
        """对比输入、真实值和预测值"""
        n_input = len(input_seq)
        n_output = len(target_seq)
        
        fig = plt.figure(figsize=(15, 10))
        
        # 输入序列
        for i in range(min(n_input, 5)):
            ax = plt.subplot(4, 5, i+1)
            im = ax.imshow(input_seq[i], cmap=self.cmap, vmin=0, vmax=1)
            ax.set_title(f'输入 t-{n_input-i}')
            ax.axis('off')
        
        # 真实值
        for i in range(n_output):
            ax = plt.subplot(4, 5, 6+i)
            im = ax.imshow(target_seq[i], cmap=self.cmap, vmin=0, vmax=1)
            ax.set_title(f'真实 t+{i+1}')
            ax.axis('off')
        
        # 预测值
        for i in range(n_output):
            ax = plt.subplot(4, 5, 11+i)
            im = ax.imshow(pred_seq[i], cmap=self.cmap, vmin=0, vmax=1)
            ax.set_title(f'预测 t+{i+1}')
            ax.axis('off')
        
        # 不确定性（如果提供）
        if uncertainty is not None:
            for i in range(n_output):
                ax = plt.subplot(4, 5, 16+i)
                im = ax.imshow(uncertainty[i], cmap='hot', vmin=0, vmax=uncertainty.max())
                ax.set_title(f'不确定性 t+{i+1}')
                ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"对比图已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_triple_comparison(
        self,
        target_seq,
        pred_baseline,
        pred_improved,
        save_path=None,
        titles=("真实值", "普通 ConvLSTM 预测", "改进 ConvLSTM 预测"),
    ):
        """
        三列对比：真实图 | 普通 ConvLSTM | 改进 ConvLSTM。
        target_seq / pred_* 形状均为 (T, H, W)，T 为预测帧数。
        仅使用 3 列子图；色条放在图下方横向绘制，避免与右侧子图争空间导致第三列不显示。
        """
        n_out = len(target_seq)
        fig = plt.figure(figsize=(12, 3.4 * n_out + 1.0))
        gs = gridspec.GridSpec(
            n_out,
            3,
            figure=fig,
            width_ratios=[1.0, 1.0, 1.0],
            wspace=0.22,
            hspace=0.5,
            left=0.06,
            right=0.98,
            top=0.90,
            bottom=0.14,
        )

        last_im = None
        for i in range(n_out):
            frames = (
                np.asarray(target_seq[i]),
                np.asarray(pred_baseline[i]),
                np.asarray(pred_improved[i]),
            )
            comb = np.stack(frames)
            vmin = float(np.nanmin(comb))
            vmax = float(np.nanmax(comb))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or (vmax - vmin) < 1e-8:
                vmin, vmax = 0.0, 1.0

            for j, (frame, title) in enumerate(zip(frames, titles)):
                ax = fig.add_subplot(gs[i, j])
                last_im = ax.imshow(
                    frame, cmap=self.cmap, vmin=vmin, vmax=vmax, aspect="equal"
                )
                ax.set_title(f"{title}\n(t+{i + 1})" if n_out > 1 else title, fontsize=11)
                ax.axis("off")

        fig.suptitle(
            "雷达外推对比：真实值 vs 普通 ConvLSTM vs 改进 ConvLSTM",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        cbar_ax = fig.add_axes([0.25, 0.04, 0.5, 0.025])
        fig.colorbar(last_im, cax=cbar_ax, orientation="horizontal", label="信号强度")

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
            print(f"三列对比图已保存到 {save_path}")
        else:
            plt.show()
        plt.close()
    
    def create_animation(self, sequence, save_path, fps=5, title="雷达回波动画"):
        """创建动画"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # 初始化
        im = ax.imshow(sequence[0], cmap=self.cmap, vmin=0, vmax=1, animated=True)
        ax.set_title(title)
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, label='信号强度')
        
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, 
                           color='white', fontsize=12, 
                           bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        
        def update(frame):
            im.set_array(sequence[frame])
            time_text.set_text(f'帧: {frame+1}/{len(sequence)}')
            return [im, time_text]
        
        anim = FuncAnimation(fig, update, frames=len(sequence), 
                           interval=1000/fps, blit=True, repeat=True)
        
        # 保存动画
        writer = PillowWriter(fps=fps)
        anim.save(save_path, writer=writer)
        print(f"动画已保存到 {save_path}")
        
        plt.close()
    
    def plot_3d_surface(self, data, title="雷达回波3D视图", save_path=None, threshold_percentile=30):
        """
        绘制3D表面图，只显示高于阈值的数据，让视图看起来像云彩
        右上角添加2D热图及其X/Y方向的投影图
        
        参数:
            data: 2D数组
            title: 图表标题
            save_path: 保存路径
            threshold_percentile: 阈值百分位数(0-100)，默认30表示只显示前70%的高值区域
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(16, 8))
        
        # 主3D图占据左侧大部分空间
        ax3d = fig.add_subplot(121, projection='3d')
        
        # 计算阈值，只保留高于阈值的数据
        threshold = np.percentile(data, threshold_percentile)
        
        # 创建掩码数据，低于阈值的设为NaN（不显示）
        masked_data = data.copy()
        masked_data[masked_data < threshold] = np.nan
        
        # 创建网格
        x = np.arange(data.shape[1])
        y = np.arange(data.shape[0])
        X, Y = np.meshgrid(x, y)
        
        # 计算显示范围（基于有效数据）
        valid_data = masked_data[~np.isnan(masked_data)]
        if len(valid_data) > 0:
            vmin = float(np.min(valid_data))
            vmax = float(np.max(valid_data))
        else:
            vmin, vmax = 0, 1
        
        # 绘制3D表面
        surf = ax3d.plot_surface(X, Y, masked_data, cmap=self.cmap, 
                                vmin=vmin, vmax=vmax, alpha=0.8,
                                antialiased=True, shade=True)
        
        ax3d.set_xlabel('X', fontsize=10)
        ax3d.set_ylabel('Y', fontsize=10)
        ax3d.set_zlabel('信号强度', fontsize=10)
        ax3d.set_title(title, pad=20, fontsize=12)
        
        # 设置Z轴范围
        if len(valid_data) > 0:
            ax3d.set_zlim(vmin, vmax)
        
        # 添加色条
        cbar = fig.colorbar(surf, ax=ax3d, label='信号强度', shrink=0.6, pad=0.08)
        
        # 右侧创建2D视图及投影图的组合
        # 使用GridSpec来精确控制布局
        from matplotlib.gridspec import GridSpec
        
        # 在右侧创建一个子网格
        gs_right = GridSpec(2, 2, left=0.58, right=0.95, top=0.88, bottom=0.12,
                           width_ratios=[4, 1], height_ratios=[1, 4],
                           wspace=0.02, hspace=0.02)
        
        # 主2D热图（右下）
        ax_main = fig.add_subplot(gs_right[1, 0])
        im2d = ax_main.imshow(data, cmap=self.cmap, vmin=0, vmax=1, 
                             aspect='equal', origin='upper')
        ax_main.set_xlabel('X', fontsize=9)
        ax_main.set_ylabel('Y', fontsize=9)
        ax_main.tick_params(labelsize=8)
        
        # X方向投影（上方）
        ax_top = fig.add_subplot(gs_right[0, 0], sharex=ax_main)
        x_projection = np.mean(data, axis=0)  # 沿Y轴求平均
        ax_top.fill_between(range(len(x_projection)), x_projection, 
                           alpha=0.6, color='steelblue', edgecolor='navy')
        ax_top.plot(x_projection, color='navy', linewidth=1.5)
        ax_top.set_ylabel('平均强度', fontsize=8)
        ax_top.tick_params(labelsize=7, labelbottom=False)
        ax_top.grid(True, alpha=0.3, linestyle='--')
        ax_top.set_xlim(0, len(x_projection)-1)
        
        # Y方向投影（右侧）
        ax_right = fig.add_subplot(gs_right[1, 1], sharey=ax_main)
        y_projection = np.mean(data, axis=1)  # 沿X轴求平均
        ax_right.fill_betweenx(range(len(y_projection)), y_projection,
                              alpha=0.6, color='coral', edgecolor='darkred')
        ax_right.plot(y_projection, range(len(y_projection)), 
                     color='darkred', linewidth=1.5)
        ax_right.set_xlabel('平均强度', fontsize=8)
        ax_right.tick_params(labelsize=7, labelleft=False)
        ax_right.grid(True, alpha=0.3, linestyle='--')
        ax_right.set_ylim(0, len(y_projection)-1)
        ax_right.invert_yaxis()
        
        # 右上角留空或添加统计信息
        ax_corner = fig.add_subplot(gs_right[0, 1])
        ax_corner.axis('off')
        stats_text = f'最大值: {data.max():.3f}\n平均值: {data.mean():.3f}\n标准差: {data.std():.3f}'
        ax_corner.text(0.5, 0.5, stats_text, transform=ax_corner.transAxes,
                      fontsize=8, ha='center', va='center',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 添加总标题
        fig.suptitle('雷达回波3D可视化与2D投影分析', fontsize=14, fontweight='bold', y=0.96)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"3D图像已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_cross_section(self, data, save_path=None):
        """绘制剖面图"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 水平剖面（中心）
        center_y = data.shape[0] // 2
        axes[0, 0].plot(data[center_y, :])
        axes[0, 0].set_title('水平剖面 (中心)')
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('信号强度')
        axes[0, 0].grid(True)
        
        # 垂直剖面（中心）
        center_x = data.shape[1] // 2
        axes[0, 1].plot(data[:, center_x])
        axes[0, 1].set_title('垂直剖面 (中心)')
        axes[0, 1].set_xlabel('Y')
        axes[0, 1].set_ylabel('信号强度')
        axes[0, 1].grid(True)
        
        # 对角线剖面
        diag = np.diag(data)
        axes[1, 0].plot(diag)
        axes[1, 0].set_title('对角线剖面')
        axes[1, 0].set_xlabel('位置')
        axes[1, 0].set_ylabel('信号强度')
        axes[1, 0].grid(True)
        
        # 2D热图
        im = axes[1, 1].imshow(data, cmap=self.cmap, vmin=0, vmax=1)
        axes[1, 1].set_title('2D热图')
        axes[1, 1].axhline(y=center_y, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].axvline(x=center_x, color='r', linestyle='--', alpha=0.5)
        plt.colorbar(im, ax=axes[1, 1], label='信号强度')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"剖面图已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_metrics_comparison(self, metrics_dict, save_path=None):
        """绘制指标对比图"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        metric_names = ['MSE', 'MAE', 'RMSE', 'PCC', 'SSIM', 'PSNR']
        
        for idx, metric_name in enumerate(metric_names):
            if metric_name in metrics_dict:
                values = metrics_dict[metric_name]
                axes[idx].bar(range(len(values)), values)
                axes[idx].set_title(metric_name)
                axes[idx].set_xlabel('样本')
                axes[idx].set_ylabel('值')
                axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"指标对比图已保存到 {save_path}")
        else:
            plt.show()
        
        plt.close()

def visualize_predictions(model, test_data, device, num_samples=5):
    """可视化模型预测结果"""
    import torch
    from metrics import calculate_all_metrics
    
    visualizer = RadarVisualizer()
    model.eval()
    
    results_dir = config.RESULTS_SAVE_PATH
    os.makedirs(results_dir, exist_ok=True)
    
    with torch.no_grad():
        for i in range(min(num_samples, len(test_data))):
            # 获取样本
            inputs, targets = test_data[i]
            inputs = inputs.unsqueeze(0).to(device)
            targets = targets.unsqueeze(0).to(device)
            
            # 预测
            predictions = model(inputs)
            
            # 不确定性估计
            mean_pred, std_pred = model.predict_with_uncertainty(inputs, num_samples=10)
            
            # 转换为numpy
            inputs_np = inputs[0].cpu().numpy().squeeze()
            targets_np = targets[0].cpu().numpy().squeeze()
            predictions_np = predictions[0].cpu().numpy().squeeze()
            uncertainty_np = std_pred[0].cpu().numpy().squeeze()
            
            # 计算指标
            metrics = calculate_all_metrics(predictions_np, targets_np)
            print(f"\n样本 {i+1} 指标:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.6f}")
            
            # 绘制对比图
            save_path = os.path.join(results_dir, f'comparison_sample_{i+1}.png')
            visualizer.plot_comparison(
                inputs_np, targets_np, predictions_np, 
                uncertainty_np, save_path
            )
            
            # 创建动画
            combined_seq = np.concatenate([inputs_np, predictions_np], axis=0)
            anim_path = os.path.join(results_dir, f'animation_sample_{i+1}.gif')
            visualizer.create_animation(combined_seq, anim_path, fps=2)
            
            # 绘制3D视图（最后一帧预测）
            surface_path = os.path.join(results_dir, f'3d_surface_sample_{i+1}.png')
            visualizer.plot_3d_surface(predictions_np[-1], 
                                      title=f'预测帧 3D视图 (样本 {i+1})',
                                      save_path=surface_path)
            
            # 绘制剖面图
            section_path = os.path.join(results_dir, f'cross_section_sample_{i+1}.png')
            visualizer.plot_cross_section(predictions_np[-1], save_path=section_path)

if __name__ == "__main__":
    # 测试可视化
    visualizer = RadarVisualizer()
    
    # 生成测试数据
    test_data = np.random.rand(10, 128, 128)
    
    # 测试各种可视化
    visualizer.plot_single_frame(test_data[0], title="测试帧")
    visualizer.plot_sequence(test_data[:5], save_path="test_sequence.png")
    visualizer.create_animation(test_data, "test_animation.gif", fps=5)
    visualizer.plot_3d_surface(test_data[0], save_path="test_3d.png")
    visualizer.plot_cross_section(test_data[0], save_path="test_section.png")
