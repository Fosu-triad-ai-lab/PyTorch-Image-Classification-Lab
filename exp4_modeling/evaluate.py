"""实验4：Severstal 多标签分类评估。

流程（与数模论文的模型假设一致）：
1. 验证集上逐类搜索最优判定阈值（F1 最大）；
2. 验证集上做阈值灵敏度分析（全体阈值 ±0.05/±0.10）；
3. 测试集只在上面的搜索结果上评估一次，输出指标、混淆矩阵、错例图。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import CLASS_NAMES, NUM_CLASSES
from train import build_model, f1_per_class, set_seed

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"
THR_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
SENS_DELTAS = [-0.10, -0.05, 0.05, 0.10]


def search_thresholds(probs, targets):
    """逐类搜索使 F1 最大的阈值；返回 (阈值列表, 各类最优 F1 列表)。"""
    best_thr, best_f1 = [], []
    for k in range(NUM_CLASSES):
        p, t = probs[:, k], targets[:, k] > 0.5
        f1s = []
        for thr in THR_GRID:
            pred = p > thr
            tp = np.logical_and(pred, t).sum()
            fp = np.logical_and(pred, ~t).sum()
            fn = np.logical_and(~pred, t).sum()
            f1s.append(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0)
        i = int(np.argmax(f1s))
        best_thr.append(float(THR_GRID[i]))
        best_f1.append(f1s[i])
    return best_thr, best_f1


def apply_thresholds(probs, thresholds):
    """按逐类阈值得到 0/1 预测矩阵。"""
    return probs > np.asarray(thresholds, dtype=np.float32)


def cls_metrics(pred, tgt):
    """单类二分类 P/R/F1。"""
    tp = np.logical_and(pred, tgt).sum()
    fp = np.logical_and(pred, ~tgt).sum()
    fn = np.logical_and(~pred, tgt).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float(prec), float(rec), float(f1)


def full_report(pred, tgt):
    """整体指标：micro/macro F1、exact-match 准确率、有无缺陷判定。"""
    tp = np.logical_and(pred, tgt).sum(axis=0)
    fp = np.logical_and(pred, ~tgt).sum(axis=0)
    fn = np.logical_and(~pred, tgt).sum(axis=0)
    per = [cls_metrics(pred[:, k], tgt[:, k]) for k in range(NUM_CLASSES)]
    macro_f1 = float(np.mean([m[2] for m in per]))
    micro_f1 = float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()))
    exact = float((pred == tgt).all(axis=1).mean())
    has_pred, has_tgt = pred.any(axis=1), tgt.any(axis=1)
    any_acc = float((has_pred == has_tgt).mean())
    _, _, any_f1 = cls_metrics(has_pred, has_tgt)
    return {
        "per_class": per, "macro_f1": macro_f1, "micro_f1": micro_f1,
        "exact_match": exact, "any_defect_acc": any_acc, "any_defect_f1": any_f1,
    }


@torch.no_grad()
def infer(net, loader, device, amp=True):
    """返回 (probs, targets, sample_idx)。"""
    probs, targets, idxs = [], [], []
    for imgs, labels, idx in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = net(imgs)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(labels.numpy())
        idxs.append(idx.numpy())
    return np.concatenate(probs), np.concatenate(targets), np.concatenate(idxs)


def main():
    parser = argparse.ArgumentParser(description="Severstal 多标签评估")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    run_name = cfg["run_name"]
    img_width = cfg["args"].get("img_width") or None
    set_seed(cfg["args"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not cfg["args"].get("no_amp", False)

    from data import make_loaders
    _, val_loader, test_loader, (_, val_samples, test_samples) = make_loaders(
        batch_size=args.batch_size, num_workers=args.num_workers, img_width=img_width)
    net = build_model(cfg["args"]["arch"], img_width=img_width).to(device)
    net.load_state_dict(ckpt["model_state"])
    net.eval()

    # 1) 验证集阈值搜索 + 灵敏度
    v_probs, v_tgt, _ = infer(net, val_loader, device, amp)
    thresholds, best_f1s = search_thresholds(v_probs, v_tgt)
    val_report = full_report(apply_thresholds(v_probs, thresholds), v_tgt > 0.5)
    sens = []
    for d in SENS_DELTAS:
        thr_d = np.clip(np.asarray(thresholds) + d, 0.01, 0.99)
        rep = full_report(apply_thresholds(v_probs, thr_d), v_tgt > 0.5)
        sens.append((d, rep["macro_f1"]))
    f1_at_half = f1_per_class(v_probs, v_tgt, 0.5)

    lines = []
    lines.append(f"模型: {Path(args.checkpoint).resolve()}")
    lines.append(f"结构: {cfg['args']['arch']} | img_width: {img_width or 1600} | "
                 f"最优 epoch: {ckpt['best_epoch']} | 选择指标 val macro-F1@0.5: {ckpt['val_macro_f1']:.4f}")
    lines.append(f"验证集:")
    lines.append(f"  macro-F1@0.5: {float(np.mean(f1_at_half)):.4f} | "
                 f"macro-F1@搜索阈值: {val_report['macro_f1']:.4f}")
    lines.append("逐类阈值搜索结果（验证集）:")
    for k, c in enumerate(CLASS_NAMES):
        p, r, f1 = val_report["per_class"][k]
        lines.append(f"  {c}: thr={thresholds[k]:.2f}  P={p:.4f} R={r:.4f} F1={f1:.4f}")
    lines.append("阈值灵敏度（全体阈值平移，验证集 macro-F1）:")
    for d, f1 in sens:
        lines.append(f"  平移 {d:+.2f}: macro-F1 {f1:.4f}")
    lines.append("")

    # 2) 测试集（或指定 split）一次性评估
    if args.split == "test":
        loader, samples = test_loader, test_samples
    else:
        loader, samples = val_loader, val_samples
    probs, tgt, idxs = infer(net, loader, device, amp)
    pred = apply_thresholds(probs, thresholds)
    rep = full_report(pred, tgt > 0.5)
    lines.append(f"{args.split} 集评估（阈值来自验证集搜索，仅评估一次）:")
    lines.append(f"  样本数: {len(samples)}")
    lines.append(f"  macro-F1: {rep['macro_f1']:.4f} | micro-F1: {rep['micro_f1']:.4f} | "
                 f"exact-match acc: {rep['exact_match']:.4f}")
    lines.append(f"  有无缺陷判定: acc={rep['any_defect_acc']:.4f} F1={rep['any_defect_f1']:.4f}")
    lines.append("  每类指标:")
    for k, c in enumerate(CLASS_NAMES):
        p, r, f1 = rep["per_class"][k]
        n_pos = int((tgt[:, k] > 0.5).sum())
        lines.append(f"    {c}: P={p:.4f} R={r:.4f} F1={f1:.4f} (正样本 {n_pos})")
    lines.append("  每类混淆（TP/FP/FN/TN）:")
    for k, c in enumerate(CLASS_NAMES):
        tp = int(np.logical_and(pred[:, k], tgt[:, k] > 0.5).sum())
        fp = int(np.logical_and(pred[:, k], tgt[:, k] < 0.5).sum())
        fn = int(np.logical_and(~pred[:, k], tgt[:, k] > 0.5).sum())
        tn = int(np.logical_and(~pred[:, k], tgt[:, k] < 0.5).sum())
        lines.append(f"    {c}: TP={tp} FP={fp} FN={fn} TN={tn}")

    report = "\n".join(lines)
    print(report)
    LOG_DIR.mkdir(exist_ok=True)
    with open(LOG_DIR / f"{run_name}_{args.split}.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")

    # 3) 保存阈值与灵敏度 CSV
    with open(LOG_DIR / f"{run_name}_thresholds.csv", "w", encoding="utf-8") as f:
        f.write("class,threshold,val_precision,val_recall,val_f1\n")
        for k, c in enumerate(CLASS_NAMES):
            p, r, f1 = val_report["per_class"][k]
            f.write(f"{c},{thresholds[k]:.2f},{p:.4f},{r:.4f},{f1:.4f}\n")
    with open(LOG_DIR / f"{run_name}_sensitivity.csv", "w", encoding="utf-8") as f:
        f.write("delta,macro_f1\n")
        for d, f1 in sens:
            f.write(f"{d:+.2f},{f1:.4f}\n")

    # 4) 图表
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(exist_ok=True)

    # 阈值-F1 曲线（验证集）
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, c in enumerate(CLASS_NAMES):
        p, t = v_probs[:, k], v_tgt[:, k] > 0.5
        f1s = []
        for thr in THR_GRID:
            pr = p > thr
            tp = np.logical_and(pr, t).sum()
            fp = np.logical_and(pr, ~t).sum()
            fn = np.logical_and(~pr, t).sum()
            f1s.append(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0)
        ax.plot(THR_GRID, f1s, label=c)
        ax.axvline(thresholds[k], color="gray", alpha=0.2, linestyle=":")
    ax.set_xlabel("threshold")
    ax.set_ylabel("F1")
    ax.set_title(f"Threshold search on val ({cfg['args']['arch']})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run_name}_threshold_curves.png", dpi=150)
    plt.close(fig)

    # 灵敏度
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [0.0] + [d for d, _ in sens]
    ys = [val_report["macro_f1"]] + [f1 for _, f1 in sens]
    order = np.argsort(xs)
    ax.plot(np.array(xs)[order], np.array(ys)[order], "o-")
    ax.set_xlabel("threshold shift")
    ax.set_ylabel("macro-F1")
    ax.set_title("Threshold sensitivity (val)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run_name}_sensitivity.png", dpi=150)
    plt.close(fig)

    # 混淆矩阵（每类 2x2）
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(12, 3))
    for k, c in enumerate(CLASS_NAMES):
        cm = np.zeros((2, 2), dtype=int)
        t = tgt[:, k] > 0.5
        pr = pred[:, k]
        cm[0, 0] = np.logical_and(~pr, ~t).sum()
        cm[0, 1] = np.logical_and(pr, ~t).sum()
        cm[1, 0] = np.logical_and(~pr, t).sum()
        cm[1, 1] = np.logical_and(pr, t).sum()
        ax = axes[k]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(c, fontsize=10)
    fig.suptitle(f"Per-class confusion matrices ({args.split})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run_name}_confusion.png", dpi=150)
    plt.close(fig)

    # 错例图：每类 2 个 FN + 2 个 FP
    import matplotlib.pyplot as plt2
    from PIL import Image
    fig, axes = plt2.subplots(NUM_CLASSES, 4, figsize=(11, 8))
    for k, c in enumerate(CLASS_NAMES):
        col = 0
        for kind in ("FN", "FP"):
            picked = []
            for i in range(len(idxs)):
                if kind == "FN" and tgt[i, k] > 0.5 and not pred[i, k]:
                    picked.append(i)
                if kind == "FP" and tgt[i, k] < 0.5 and pred[i, k]:
                    picked.append(i)
                if len(picked) == 2:
                    break
            for i in picked:
                ax = axes[k][col]
                img = Image.open(samples[idxs[i]]["path"]).convert("L")
                ax.imshow(img, cmap="gray", aspect="auto")
                ax.set_title(f"{kind} p={probs[i, k]:.2f}", fontsize=8)
                ax.axis("off")
                col += 1
        for j in range(col, 4):
            axes[k][j].axis("off")
        axes[k][0].set_ylabel(c, fontsize=9)
    fig.suptitle(f"Error examples ({args.split})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run_name}_error_examples.png", dpi=120)
    plt2.close(fig)

    print(f"图表已保存到 {FIG_DIR}，报告在 {LOG_DIR / f'{run_name}_{args.split}.txt'}")


if __name__ == "__main__":
    main()
