# 生成「真实 | 普通 ConvLSTM | 改进 ConvLSTM」三列对比图
import os
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import RadarLSTMPredictor, ImprovedRadarLSTMPredictor
from metrics import calculate_all_metrics
from visualization import RadarVisualizer
import config

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


class SimpleDataset:
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).unsqueeze(2)
        self.y = torch.FloatTensor(y).unsqueeze(2)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_checkpoint_state(path, device):
    if not os.path.isfile(path):
        return None
    return torch.load(path, map_location=device, weights_only=False)


def build_model(variant, device):
    if variant == "baseline":
        return RadarLSTMPredictor(
            input_channels=1,
            hidden_channels=config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            output_frames=config.OUTPUT_FRAMES,
            kernel_size=3,
            dropout=config.DROPOUT,
        ).to(device)
    return ImprovedRadarLSTMPredictor(
        input_channels=1,
        hidden_channels=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        output_frames=config.OUTPUT_FRAMES,
        kernel_size=3,
        dropout=config.DROPOUT,
    ).to(device)


def _metrics_for_json(d):
    """将指标字典中的 numpy 标量转为 Python float，便于 json 序列化。"""
    return {k: float(v) for k, v in d.items()}


def resolve_paths(baseline_ckpt, improved_ckpt):
    b = baseline_ckpt or config.BASELINE_MODEL_PATH
    imp = improved_ckpt or config.IMPROVED_MODEL_PATH
    fallback = os.path.join(config.MODEL_SAVE_PATH, "best_model.pth")
    if not os.path.isfile(b) and os.path.isfile(fallback):
        print(f"未找到 {b}，改用 {fallback} 作为普通 ConvLSTM 权重。")
        b = fallback
    return b, imp


def main():
    parser = argparse.ArgumentParser(description="三列对比图：真实 / 普通ConvLSTM / 改进ConvLSTM")
    parser.add_argument("--baseline_ckpt", type=str, default=None, help="基线模型权重路径")
    parser.add_argument("--improved_ckpt", type=str, default=None, help="改进模型权重路径")
    parser.add_argument("--num_samples", type=int, default=5, help="生成对比图的样本数量")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    baseline_path, improved_path = resolve_paths(args.baseline_ckpt, args.improved_ckpt)

    ck_b = load_checkpoint_state(baseline_path, device)
    if ck_b is None:
        raise FileNotFoundError(
            f"找不到基线权重: {baseline_path}\n请先运行: python train.py --variant baseline"
        )

    ck_i = load_checkpoint_state(improved_path, device)
    if ck_i is None:
        raise FileNotFoundError(
            f"找不到改进版权重: {improved_path}\n请先运行: python train.py --variant improved"
        )

    model_b = build_model("baseline", device)
    model_b.load_state_dict(ck_b["model_state_dict"])
    model_b.eval()

    model_i = build_model("improved", device)
    model_i.load_state_dict(ck_i["model_state_dict"])
    model_i.eval()

    print(f"已加载基线: {baseline_path} (epoch {ck_b.get('epoch', -1) + 1})")
    print(f"已加载改进: {improved_path} (epoch {ck_i.get('epoch', -1) + 1})")

    data = np.load("processed_data.npz")
    X, y = data["X"], data["y"]
    test_size = int(0.2 * len(X))
    X_test, y_test = X[-test_size:], y[-test_size:]

    test_ds = SimpleDataset(X_test, y_test)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    all_targets = []
    all_pb = []
    all_pi = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            pb = model_b(inputs)
            pi = model_i(inputs)
            all_targets.append(targets.numpy())
            all_pb.append(pb.cpu().numpy())
            all_pi.append(pi.cpu().numpy())

    all_targets = np.concatenate(all_targets, axis=0)
    all_pb = np.concatenate(all_pb, axis=0)
    all_pi = np.concatenate(all_pi, axis=0)

    os.makedirs(config.RESULTS_SAVE_PATH, exist_ok=True)
    visualizer = RadarVisualizer()

    n = min(args.num_samples, len(all_targets))
    summary = {"baseline": [], "improved": []}

    for i in range(n):
        tgt = all_targets[i].squeeze()
        pb = all_pb[i].squeeze()
        pi = all_pi[i].squeeze()

        m_b = calculate_all_metrics(pb, tgt)
        m_i = calculate_all_metrics(pi, tgt)
        summary["baseline"].append(_metrics_for_json(m_b))
        summary["improved"].append(_metrics_for_json(m_i))

        out = os.path.join(config.RESULTS_SAVE_PATH, f"triple_comparison_sample_{i + 1}.png")
        visualizer.plot_triple_comparison(tgt, pb, pi, save_path=out)
        print(f"样本 {i + 1}: SSIM 基线={m_b['SSIM']:.4f} 改进={m_i['SSIM']:.4f} 已保存 {out}")

    def avg_metrics(rows):
        keys = rows[0].keys()
        return {k: float(np.mean([float(r[k]) for r in rows])) for k in keys}

    summary["avg_baseline"] = avg_metrics(summary["baseline"]) if summary["baseline"] else {}
    summary["avg_improved"] = avg_metrics(summary["improved"]) if summary["improved"] else {}

    json_path = os.path.join(config.RESULTS_SAVE_PATH, "triple_comparison_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n指标摘要已写入 {json_path}")
    print("完成。")


if __name__ == "__main__":
    main()
