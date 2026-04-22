# 128x128分辨率预处理
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import medfilt
import os
from tqdm import tqdm
import config

class RadarDataPreprocessor:
    """雷达信号数据预处理器 - 128x128版本"""
    
    def __init__(self, data_dir, index_file):
        self.data_dir = data_dir
        self.index_file = index_file
        self.events_df = pd.read_csv(index_file)
        
    def load_event(self, event_idx):
        """加载单个事件数据"""
        file_path = os.path.join(self.data_dir, f"event_{event_idx:06d}.npy")
        return np.load(file_path)
    
    def remove_static_noise(self, data, threshold=0.15):
        """去除静态噪声"""
        temporal_variance = np.var(data, axis=0)
        static_mask = temporal_variance < threshold
        cleaned_data = data.copy()
        cleaned_data[:, static_mask] = 0
        return cleaned_data
    
    def remove_sudden_changes(self, data, threshold=3.0):
        """去除突变噪声"""
        cleaned_data = data.copy()
        temporal_diff = np.diff(data, axis=0)
        diff_mean = np.mean(temporal_diff, axis=0)
        diff_std = np.std(temporal_diff, axis=0)
        
        for t in range(1, data.shape[0]):
            diff = data[t] - data[t-1]
            sudden_change_mask = np.abs(diff - diff_mean) > (threshold * diff_std)
            if np.any(sudden_change_mask):
                cleaned_data[t][sudden_change_mask] = data[t-1][sudden_change_mask]
        
        return cleaned_data
    
    def apply_median_filter(self, data, kernel_size=3):
        """应用中值滤波去噪"""
        filtered_data = np.zeros_like(data)
        for t in range(data.shape[0]):
            filtered_data[t] = medfilt(data[t], kernel_size=kernel_size)
        return filtered_data
    
    def normalize_data(self, data):
        """数据归一化"""
        data_min = np.min(data)
        data_max = np.max(data)
        if data_max - data_min > 1e-6:
            normalized = (data - data_min) / (data_max - data_min)
        else:
            normalized = data
        return normalized
    
    def preprocess_event(self, event_data):
        """完整的事件预处理流程 - 简化版"""
        # 只做归一化，不做过度去噪
        data = self.normalize_data(event_data)
        return data
    
    def create_sequences(self, data, input_len, output_len):
        """创建时间序列样本"""
        T = data.shape[0]
        X, y = [], []
        
        for i in range(T - input_len - output_len + 1):
            X.append(data[i:i+input_len])
            y.append(data[i+input_len:i+input_len+output_len])
        
        return np.array(X), np.array(y)
    
    def process_all_events(self, save_path="processed_data.npz"):
        """处理所有事件并保存"""
        all_X = []
        all_y = []
        
        print("处理雷达事件数据 (128x128)...")
        for idx in tqdm(range(1, len(self.events_df) + 1)):
            try:
                event_data = self.load_event(idx)
                processed_data = self.preprocess_event(event_data)
                
                X, y = self.create_sequences(
                    processed_data, 
                    config.INPUT_FRAMES, 
                    config.OUTPUT_FRAMES
                )
                
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)
                    
            except Exception as e:
                print(f"处理事件 {idx} 时出错: {e}")
                continue
        
        all_X = np.concatenate(all_X, axis=0)
        all_y = np.concatenate(all_y, axis=0)
        
        print(f"\n总样本数: {len(all_X)}")
        print(f"输入形状: {all_X.shape}")
        print(f"输出形状: {all_y.shape}")
        print(f"数据范围: [{all_X.min():.3f}, {all_X.max():.3f}]")
        
        np.savez_compressed(save_path, X=all_X, y=all_y)
        print(f"数据已保存到 {save_path}")
        
        return all_X, all_y

if __name__ == "__main__":
    preprocessor = RadarDataPreprocessor(config.DATA_DIR, config.INDEX_FILE)
    X, y = preprocessor.process_all_events("processed_data.npz")
