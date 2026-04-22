# 评估指标模块
import numpy as np
import torch
from scipy import signal
from skimage.metrics import structural_similarity as ssim

def calculate_mse(pred, target):
    """计算均方误差 (MSE)"""
    return np.mean((pred - target) ** 2)

def calculate_mae(pred, target):
    """计算平均绝对误差 (MAE)"""
    return np.mean(np.abs(pred - target))

def calculate_rmse(pred, target):
    """计算均方根误差 (RMSE)"""
    return np.sqrt(calculate_mse(pred, target))

def calculate_pcc(pred, target):
    """计算皮尔逊相关系数 (PCC)"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    # 计算相关系数
    correlation = np.corrcoef(pred_flat, target_flat)[0, 1]
    
    return correlation

def calculate_ssim(pred, target, data_range=None):
    """计算结构相似性指数 (SSIM)
    
    Args:
        pred: 预测值 (H, W) 或 (T, H, W) 或 (T, C, H, W)
        target: 真实值 (H, W) 或 (T, H, W) 或 (T, C, H, W)
        data_range: 数据范围
    """
    if data_range is None:
        data_range = target.max() - target.min()
    
    if data_range < 1e-6:
        data_range = 1.0
    
    # 处理不同维度
    if pred.ndim == 4:
        # (T, C, H, W) - 去掉通道维度
        pred = pred.squeeze(1)
        target = target.squeeze(1)
    
    if pred.ndim == 2:
        # 单帧
        return ssim(target, pred, data_range=data_range)
    elif pred.ndim == 3:
        # 多帧，计算平均SSIM
        ssim_scores = []
        for t in range(pred.shape[0]):
            score = ssim(target[t], pred[t], data_range=data_range)
            ssim_scores.append(score)
        return np.mean(ssim_scores)
    else:
        raise ValueError(f"不支持的维度: {pred.ndim}")

def calculate_psnr(pred, target, data_range=None):
    """计算峰值信噪比 (PSNR)"""
    if data_range is None:
        data_range = target.max() - target.min()
    
    mse = calculate_mse(pred, target)
    if mse < 1e-10:
        return 100
    
    psnr = 20 * np.log10(data_range / np.sqrt(mse))
    return psnr

def calculate_all_metrics(pred, target):
    """计算所有评估指标
    
    Args:
        pred: 预测值 numpy array
        target: 真实值 numpy array
    
    Returns:
        dict: 包含所有指标的字典
    """
    metrics = {
        'MSE': calculate_mse(pred, target),
        'MAE': calculate_mae(pred, target),
        'RMSE': calculate_rmse(pred, target),
        'PCC': calculate_pcc(pred, target),
        'SSIM': calculate_ssim(pred, target),
        'PSNR': calculate_psnr(pred, target)
    }
    
    return metrics

class MetricsTracker:
    """指标跟踪器"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """重置所有指标"""
        self.metrics = {
            'MSE': [],
            'MAE': [],
            'RMSE': [],
            'PCC': [],
            'SSIM': [],
            'PSNR': []
        }
    
    def update(self, pred, target):
        """更新指标"""
        batch_metrics = calculate_all_metrics(pred, target)
        for key, value in batch_metrics.items():
            self.metrics[key].append(value)
    
    def get_average(self):
        """获取平均指标"""
        avg_metrics = {}
        for key, values in self.metrics.items():
            if len(values) > 0:
                avg_metrics[key] = np.mean(values)
            else:
                avg_metrics[key] = 0.0
        return avg_metrics
    
    def print_metrics(self, prefix=""):
        """打印指标"""
        avg_metrics = self.get_average()
        print(f"\n{prefix}评估指标:")
        print(f"  MSE:  {avg_metrics['MSE']:.6f}")
        print(f"  MAE:  {avg_metrics['MAE']:.6f}")
        print(f"  RMSE: {avg_metrics['RMSE']:.6f}")
        print(f"  PCC:  {avg_metrics['PCC']:.6f}")
        print(f"  SSIM: {avg_metrics['SSIM']:.6f}")
        print(f"  PSNR: {avg_metrics['PSNR']:.2f} dB")

if __name__ == "__main__":
    # 测试指标计算
    pred = np.random.rand(3, 128, 128)
    target = pred + np.random.randn(3, 128, 128) * 0.1
    
    metrics = calculate_all_metrics(pred, target)
    print("测试指标:")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")
