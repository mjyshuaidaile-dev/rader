<<<<<<< HEAD
# 雷达信号时间序列预测与可视化系统

基于深度学习的雷达回波信号预测系统，实现未来1-3小时的雷达信号预测及三维可视化。

## 🌟 核心特性

- **高分辨率预测**: 128×128空间分辨率
- **时序建模**: ConvLSTM架构捕获时空依赖
- **不确定性估计**: Monte Carlo Dropout方法
- **多维评估**: MSE, MAE, RMSE, PCC, SSIM, PSNR
- **丰富可视化**: 静态图表、动画、3D交互式展示
- **中文支持**: 所有图表标签完美显示中文

## 📊 性能指标

| 指标 | 数值 | 说明 |
|------|------|------|
| **MSE** | 0.001280 | 均方误差 |
| **MAE** | 0.010520 | 平均绝对误差 |
| **SSIM** | 0.798 | 结构相似性（80%） |
| **PCC** | 0.631 | 皮尔逊相关系数 |
| **PSNR** | 26.84 dB | 峰值信噪比 |

## 🚀 快速开始

### 环境要求

- Python 3.12+
- PyTorch 2.0+
- CUDA（推荐，可选）
- 8GB+ 显存（GPU训练）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 一键运行

```bash
python main.py
```

这将自动执行：
1. 数据预处理（128×128）
2. 模型训练（约20分钟）
3. 预测与可视化

### 分步执行

```bash
# 步骤1: 数据预处理
python data_preprocessing.py

# 步骤2: 模型训练
python train.py

# 步骤3: 预测与可视化
python predict.py
```

## 📁 项目结构

```
rader1/
├── config.py                    # 配置参数
├── data_preprocessing.py        # 数据预处理
├── model.py                     # LSTM模型定义
├── train.py                     # 模型训练
├── predict.py                   # 预测与评估
├── metrics.py                   # 评估指标
├── visualization.py             # 可视化工具
├── main.py                      # 主程序入口
├── web_visualization.html       # 3D交互式可视化
├── requirements.txt             # 依赖包
├── README.md                    # 本文件
│
├── events_128/                  # 雷达数据
│   ├── EventsIndex.csv
│   └── events_128/
│       └── event_*.npy
│
├── models/                      # 训练模型
│   └── best_model.pth
│
└── results/                     # 结果输出
    ├── training_curves.png
    ├── test_metrics.json
    ├── comparison_sample_*.png
    ├── animation_sample_*.gif
    ├── 3d_surface_sample_*.png
    └── cross_section_sample_*.png
```

## 🎨 可视化功能

### Matplotlib静态可视化
- **训练曲线**: 训练和验证损失变化
- **预测对比**: 输入、真实值、预测值对比
- **3D表面图**: 雷达回波强度的三维展示
- **剖面分析**: 水平、垂直、对角线剖面
- **时序动画**: GIF格式的时间序列动画

### Three.js 3D交互式可视化
- 实时3D渲染（60 FPS）
- 多视图模式（表面/点云/线框）
- 时间轴控制与回放
- 自动旋转与交互控制
- 性能监控

打开 `web_visualization.html` 查看交互式3D可视化。

## ⚙️ 配置说明

在 `config.py` 中可调整以下参数：

```python
# 模型参数
INPUT_FRAMES = 10      # 输入时间步长
OUTPUT_FRAMES = 3      # 预测未来帧数
HIDDEN_SIZE = 32       # 隐藏层大小
NUM_LAYERS = 1         # LSTM层数
DROPOUT = 0.2          # Dropout率

# 训练参数
BATCH_SIZE = 2         # 批大小
LEARNING_RATE = 0.001  # 学习率
EPOCHS = 30            # 训练轮数
TRAIN_SPLIT = 0.8      # 训练集比例

# 数据参数
IMAGE_SIZE = 128       # 图像分辨率
CHANNELS = 1           # 通道数
```

## 📈 技术细节

### 数据预处理
- 雷达信号归一化
- 时间序列样本生成
- 训练/验证集划分

### 模型架构
- **ConvLSTM**: 卷积LSTM单元
- **编码器-解码器**: 多层堆叠结构
- **正则化**: Dropout防止过拟合
- **优化器**: Adam + 学习率自适应

### 评估指标
- **MSE/MAE/RMSE**: 预测精度
- **PCC**: 相关性分析
- **SSIM**: 结构相似性
- **PSNR**: 信号质量

## 🔧 故障排除

### 问题1: 显存不足
**解决方案**: 减小批大小
```python
# config.py
BATCH_SIZE = 1  # 从2改为1
```

### 问题2: 中文显示为方框
**解决方案**: 
1. 确认系统已安装中文字体（SimHei或微软雅黑）
2. 清除matplotlib缓存：删除 `~/.matplotlib` 文件夹
3. 重新运行脚本

### 问题3: 训练太慢
**解决方案**:
- 减少训练轮数：`EPOCHS = 20`
- 使用更强的GPU
- 确保CUDA正确安装

## 📊 输出文件

### 数据文件
- `processed_data.npz` - 预处理后的数据

### 模型文件
- `models/best_model.pth` - 训练好的最佳模型

### 可视化结果
- `results/training_curves.png` - 训练曲线
- `results/test_metrics.json` - 测试指标
- `results/comparison_sample_*.png` - 预测对比图
- `results/animation_sample_*.gif` - 时间序列动画
- `results/3d_surface_sample_*.png` - 3D表面图
- `results/cross_section_sample_*.png` - 剖面分析图

## 🎓 技术栈

- **深度学习**: PyTorch, ConvLSTM
- **数据处理**: NumPy, Pandas, SciPy
- **图像处理**: scikit-image
- **可视化**: Matplotlib, Three.js
- **评估**: scikit-learn

## 📝 引用

如果您在研究中使用了本项目，请引用：

```bibtex
@software{radar_prediction_2026,
  title = {雷达信号时间序列预测与可视化系统},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/radar-prediction}
}
```

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题或建议，请联系：your.email@example.com

---

**版本**: 1.0.0  
**更新时间**: 2026年1月25日  
**状态**: ✅ 稳定版本
=======
# rader
>>>>>>> 0c15d1445a5b2b89354fab67ea2eaa4e36f896eb
