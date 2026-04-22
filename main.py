# 雷达信号时间序列预测系统 - 主程序
import os
import sys

def print_header(title):
    """打印标题"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def run_step(step_name, script_name):
    """运行单个步骤"""
    print_header(step_name)
    
    result = os.system(f"python {script_name}")
    
    if result != 0:
        print(f"\n❌ 错误: {step_name} 失败")
        return False
    
    print(f"\n✅ {step_name} 完成")
    return True

def main():
    """主函数"""
    print_header("雷达信号时间序列预测与可视化系统")
    
    print("\n📋 系统配置:")
    print("  - 分辨率: 128×128")
    print("  - 输入序列: 10帧")
    print("  - 预测序列: 3帧 (1-3小时)")
    print("  - 模型: ConvLSTM")
    print("  - 评估指标: MSE, MAE, RMSE, PCC, SSIM, PSNR")
    
    print("\n🚀 执行流程:")
    print("  1. 数据预处理")
    print("  2. 模型训练")
    print("  3. 预测与可视化")
    
    input("\n按Enter键开始...")
    
    steps = [
        ("步骤1: 数据预处理", "data_preprocessing.py"),
        ("步骤2: 模型训练", "train.py"),
        ("步骤3: 预测与可视化", "predict.py")
    ]
    
    for step_name, script_name in steps:
        if not run_step(step_name, script_name):
            sys.exit(1)
    
    print_header("🎉 所有步骤完成")
    
    print("\n📁 生成的文件:")
    print("  数据:")
    print("    - processed_data.npz (预处理数据)")
    print("\n  模型:")
    print("    - models/best_model.pth (训练模型)")
    print("\n  可视化:")
    print("    - results/training_curves.png (训练曲线)")
    print("    - results/comparison_sample_*.png (预测对比)")
    print("    - results/animation_sample_*.gif (动画)")
    print("    - results/3d_surface_sample_*.png (3D视图)")
    print("    - results/cross_section_sample_*.png (剖面图)")
    print("\n  评估:")
    print("    - results/test_metrics.json (测试指标)")
    
    print("\n🌐 Web可视化:")
    print("  在浏览器中打开 web_visualization.html 查看3D交互式可视化")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断执行")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
