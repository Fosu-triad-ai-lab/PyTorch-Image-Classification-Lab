"""实验4：传统 CV 对照组（Otsu 阈值分割 + 形态学/统计特征 + 逻辑回归）。

作为深度学习模型的同口径对照：同样只用官方 train 的 12568 张图、同样的
7:1.5:1.5 划分、同样的验证集阈值搜索、测试集只评估一次。

特征（全部基于灰度图，不含学习成分）：
- 灰度统计：均值、标准差、分位数；
- Otsu 双峰分割后的亮/暗两侧形态学清理结果：面积占比、连通域个数、最大连通域占比；
- 梯度（Sobel）强度统计；
- 行/列均值剖面的标准差（条纹、划痕类缺陷的线索）。

分类器：逐类标准化 + 逻辑回归（class_weight=balanced），OvR 结构。
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data import CLASS_NAMES, NUM_CLASSES, label_matrix, load_labeled_samples, get_splits
from evaluate import apply_thresholds, full_report, search_thresholds

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
FIG_DIR = ROOT / "figures"
FEAT_CACHE = ROOT / "data" / "classical_features.npz"


def otsu_threshold(gray):
    """256 档直方图的 Otsu 阈值。"""
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-12
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    return int(np.argmax(sigma_b))


def mask_features(mask):
    """"亮斑/暗斑"掩码的形态学特征：开运算去小噪点后统计连通域。"""
    from scipy import ndimage
    clean = ndimage.binary_opening(mask, structure=np.ones((3, 3)), iterations=1)
    area = clean.sum() / mask.size
    lab, n = ndimage.label(clean)
    if n > 0:
        sizes = np.bincount(lab.ravel())[1:]
        max_ratio = sizes.max() / mask.size
        mean_ratio = sizes.mean() / mask.size
    else:
        max_ratio = mean_ratio = 0.0
    return [area, float(n), max_ratio, mean_ratio]


def extract_one(path):
    """单图特征向量（固定 19 维）。"""
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    feats = [
        gray.mean() / 255, gray.std() / 255,
        np.percentile(gray, 1) / 255, np.percentile(gray, 5) / 255,
        np.percentile(gray, 50) / 255, np.percentile(gray, 95) / 255,
        np.percentile(gray, 99) / 255,
    ]
    t = otsu_threshold(gray)
    bright = gray > t
    dark = gray <= t
    feats += mask_features(bright) + mask_features(dark)
    # Sobel 梯度强度
    gx = np.abs(np.diff(gray, axis=1)).mean() / 255
    gy = np.abs(np.diff(gray, axis=0)).mean() / 255
    feats += [gx, gy]
    # 行列剖面变化（条纹缺陷线索）
    feats += [gray.mean(axis=1).std() / 255, gray.mean(axis=0).std() / 255]
    return np.asarray(feats, dtype=np.float32)


def compute_features(samples, workers=12):
    """并行提特征，带缓存（按 image_id 集合校验）。"""
    ids = [s["image_id"] for s in samples]
    if FEAT_CACHE.exists():
        cache = np.load(FEAT_CACHE, allow_pickle=False)
        if list(cache["ids"]) == ids:
            print(f"命中特征缓存 {FEAT_CACHE}")
            return cache["X"]
    t0 = time.time()
    paths = [s["path"] for s in samples]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(extract_one, paths, chunksize=32))
    X = np.stack(feats)
    FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEAT_CACHE, ids=np.array(ids, dtype=str), X=X)
    print(f"特征提完 {X.shape}，用时 {time.time()-t0:.1f} 秒")
    return X


def main():
    parser = argparse.ArgumentParser(description="传统方法对照组")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    samples = load_labeled_samples()
    by_id = {s["image_id"]: i for i, s in enumerate(samples)}
    splits = get_splits()
    X_all = compute_features(samples, workers=args.workers)
    Y_all = label_matrix(samples)

    idx = {p: np.array([by_id[i] for i in splits[p]]) for p in ("train", "val", "test")}
    X_tr, Y_tr = X_all[idx["train"]], Y_all[idx["train"]]
    X_va, Y_va = X_all[idx["val"]], Y_all[idx["val"]]
    X_te, Y_te = X_all[idx["test"]], Y_all[idx["test"]]

    # 逐类训练逻辑回归
    t0 = time.time()
    probs_va = np.zeros_like(Y_va)
    probs_te = np.zeros_like(Y_te)
    for k in range(NUM_CLASSES):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, n_jobs=1),
        )
        clf.fit(X_tr, Y_tr[:, k])
        probs_va[:, k] = clf.predict_proba(X_va)[:, 1]
        probs_te[:, k] = clf.predict_proba(X_te)[:, 1]
    train_sec = time.time() - t0

    thresholds, _ = search_thresholds(probs_va, Y_va)
    va_rep = full_report(apply_thresholds(probs_va, thresholds), Y_va > 0.5)
    te_rep = full_report(apply_thresholds(probs_te, thresholds), Y_te > 0.5)

    lines = [
        "传统方法对照组（Otsu + 形态学/统计特征 + 逻辑回归）",
        f"特征维度: {X_all.shape[1]} | 训练组数: {NUM_CLASSES} 个逐类 LR | 拟合耗时: {train_sec:.1f} 秒",
        f"验证集 macro-F1（搜索阈值）: {va_rep['macro_f1']:.4f}",
        "逐类阈值:",
    ]
    for k, c in enumerate(CLASS_NAMES):
        p, r, f1 = va_rep["per_class"][k]
        lines.append(f"  {c}: thr={thresholds[k]:.2f}  P={p:.4f} R={r:.4f} F1={f1:.4f}")
    lines += [
        f"测试集（仅评估一次）: macro-F1={te_rep['macro_f1']:.4f} micro-F1={te_rep['micro_f1']:.4f} "
        f"exact-match acc={te_rep['exact_match']:.4f}",
        f"有无缺陷判定: acc={te_rep['any_defect_acc']:.4f} F1={te_rep['any_defect_f1']:.4f}",
        "测试集每类:",
    ]
    for k, c in enumerate(CLASS_NAMES):
        p, r, f1 = te_rep["per_class"][k]
        lines.append(f"  {c}: P={p:.4f} R={r:.4f} F1={f1:.4f} (正样本 {int((Y_te[:, k] > 0.5).sum())})")

    report = "\n".join(lines)
    print(report)
    LOG_DIR.mkdir(exist_ok=True)
    with open(LOG_DIR / "classical_test.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(LOG_DIR / "classical_thresholds.csv", "w", encoding="utf-8") as f:
        f.write("class,threshold,val_precision,val_recall,val_f1\n")
        for k, c in enumerate(CLASS_NAMES):
            p, r, f1 = va_rep["per_class"][k]
            f.write(f"{c},{thresholds[k]:.2f},{p:.4f},{r:.4f},{f1:.4f}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(exist_ok=True)
    pred_te = apply_thresholds(probs_te, thresholds)
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(12, 3))
    for k, c in enumerate(CLASS_NAMES):
        cm = np.zeros((2, 2), dtype=int)
        t = Y_te[:, k] > 0.5
        pr = pred_te[:, k]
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
    fig.suptitle("Per-class confusion matrices (classical, test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "classical_confusion.png", dpi=150)
    plt.close(fig)
    print(f"结果已保存: logs/classical_test.txt, figures/classical_confusion.png")


if __name__ == "__main__":
    main()
