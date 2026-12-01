"""实验4：Severstal 钢板表面缺陷数据管线（Kaggle 原始格式 → 多标签 Dataset）。

数据说明：
- 来源：hf-mirror 上 rohanath/severstal-steel-detection 整包里的原始 Kaggle 数据
  （train.csv + train/val 图片，共 12568 张，1600x256 三通道 JPG）。
- train.csv 只有「有缺陷」的标注行（7095 行、6666 张图，含多类多行），列为
  ImageId / ClassId(1~4) / EncodedPixels(RLE，列优先 1 起)；无缺陷的 5902 张不在表里。
- 官方 test_images 5506 张无标签，不参与建模。
- 本文件做：解析 RLE 标注 → 固定种子 7:1.5:1.5 划分 → 多标签 Dataset/DataLoader；
  `python data.py --eda` 额外输出数据集审计与 EDA 图表。
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES = ["class1", "class2", "class3", "class4"]
NUM_CLASSES = 4
SEED = 42
SPLIT_RATIOS = (0.7, 0.15, 0.15)  # 官方训练集内部的 train/val/test（test 仅最终评估一次）
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
IMG_SHAPE = (256, 1600)  # (高, 宽)，RLE 解码用

ROOT = Path(__file__).resolve().parent
KAGGLE_DIR = ROOT / "data" / "severstal_kaggle" / "severstal-steel-defect-detection"
CSV_PATH = KAGGLE_DIR / "train.csv"
IMG_DIRS = [KAGGLE_DIR / "train" / "images", KAGGLE_DIR / "val" / "images"]
SPLIT_FILE = ROOT / "data" / "splits.json"


def rle_decode(rle, shape=IMG_SHAPE):
    """Kaggle RLE（列优先、1 起始、起点+长度对）解码为 (256, 1600) uint8。"""
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.asarray(rle.split(), dtype=np.int64)
        starts, lengths = s[0::2] - 1, s[1::2]
        for st, ln in zip(starts, lengths):
            flat[st:st + ln] = 1
    return flat.reshape(shape, order="F")


def load_labeled_samples():
    """解析 train.csv + 图片目录，返回样本列表。

    每项：image_id、图片路径、4 维多标签 0/1、has_defect、逐类 RLE（EDA 用）。
    """
    img_paths = {}
    for d in IMG_DIRS:
        for p in d.glob("*.jpg"):
            img_paths[p.name] = str(p)
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    rles = defaultdict(dict)
    for r in rows:
        img_id = r["ImageId       "].strip()
        cls = int(r["ClassId "].strip())
        rle = r["EncodedPixels"].strip()
        if rle:
            rles[img_id][cls] = rle
    samples = []
    for img_id in sorted(img_paths):
        labels = [0] * NUM_CLASSES
        for c in rles.get(img_id, {}):
            labels[c - 1] = 1
        samples.append({
            "image_id": img_id,
            "path": img_paths[img_id],
            "labels": labels,
            "has_defect": any(labels),
            "rles": dict(rles.get(img_id, {})),
        })
    missing = [i for i in rles if i not in img_paths]
    if missing:
        raise RuntimeError(f"CSV 中有 {len(missing)} 张图缺文件，例如 {missing[:3]}")
    return samples


def get_splits(refresh=False):
    """按固定种子划分 train/val/test，结果落盘到 data/splits.json 保证可复现。

    划分单位是 image_id；先按 image_id 排序再打乱，换机器/重跑结果一致。
    """
    if SPLIT_FILE.exists() and not refresh:
        import json
        with open(SPLIT_FILE, encoding="utf-8") as f:
            return json.load(f)
    import json
    samples = load_labeled_samples()
    ids = sorted(s["image_id"] for s in samples)
    perm = np.random.RandomState(SEED).permutation(len(ids))
    n = len(ids)
    n_train = int(round(n * SPLIT_RATIOS[0]))
    n_val = int(round(n * SPLIT_RATIOS[1]))
    splits = {
        "seed": SEED,
        "ratios": list(SPLIT_RATIOS),
        "train": [ids[i] for i in perm[:n_train]],
        "val": [ids[i] for i in perm[n_train:n_train + n_val]],
        "test": [ids[i] for i in perm[n_train + n_val:]],
    }
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_FILE, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=1)
    return splits


def build_transform(train, img_width=None):
    """训练：几何/亮度增强（不改变缺陷类别语义）；验证/测试：只归一化。

    img_width 给定时把 1600 宽的原图缩放到 (256, img_width)，用于 ViT 等
    全局注意力模型在可接受算力下训练；需为 32（CNN）/16（ViT）的倍数。
    """
    ops = []
    if img_width:
        ops.append(transforms.Resize((256, int(img_width))))
    if train:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD),
    ]
    return transforms.Compose(ops)


class SeverstalDataset(Dataset):
    """多标签数据集：返回 (图像, 4 维 float 标签, 样本下标)。"""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s["path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(s["labels"], dtype=torch.float32)
        return img, label, idx


def make_loaders(batch_size=32, num_workers=8, img_width=None, refresh_split=False):
    """返回 (train_loader, val_loader, test_loader, 各 split 的样本列表)。"""
    samples = load_labeled_samples()
    by_id = {s["image_id"]: s for s in samples}
    splits = get_splits(refresh=refresh_split)
    loaders = []
    split_samples = []
    for part, train in (("train", True), ("val", False), ("test", False)):
        subset = [by_id[i] for i in splits[part]]
        ds = SeverstalDataset(subset, build_transform(train, img_width))
        loaders.append(DataLoader(
            ds, batch_size=batch_size, shuffle=train,
            num_workers=num_workers, pin_memory=True, drop_last=train,
            persistent_workers=num_workers > 0,
        ))
        split_samples.append(subset)
    return loaders[0], loaders[1], loaders[2], split_samples


def label_matrix(samples):
    """把样本列表的标签堆成 (N, 4) 矩阵，用于统计正样本频率/pos_weight。"""
    return np.array([s["labels"] for s in samples], dtype=np.float32)


def eda():
    """数据集审计 + EDA：类别分布、共现、缺陷面积分布、示例图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = load_labeled_samples()
    splits = get_splits()
    lab = label_matrix(samples)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 基本审计
    n = len(samples)
    no_defect = sum(1 for s in samples if not s["has_defect"])
    print(f"官方 train 共 {n} 张：有缺陷 {n - no_defect}，无缺陷 {no_defect}")
    print(f"划分：train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}（种子 {splits['seed']}）")
    for part in ("train", "val", "test"):
        ids = set(splits[part])
        sub = lab[[i for i, s in enumerate(samples) if s["image_id"] in ids]]
        print(f"  {part}: 每类正样本数 {sub.sum(0).astype(int).tolist()}")
    print(f"每类正样本数（全量）: {lab.sum(0).astype(int).tolist()}")

    missing = [s["image_id"] for s in samples if not Path(s["path"]).exists()]
    print(f"缺失图片: {len(missing)}")

    # 图1：类别分布（含无缺陷）
    counts = lab.sum(0).astype(int).tolist()
    names = CLASS_NAMES + ["no_defect"]
    vals = counts + [no_defect]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, vals, color=["#4C72B0"] * 4 + ["#999999"])
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("images")
    ax.set_title("Label distribution (train, n=%d)" % n)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_label_dist.png", dpi=150)
    plt.close(fig)

    # 图2：各类缺陷面积占比（逐类 RLE 解码）
    per_class_ratios = defaultdict(list)
    union_ratios = []
    for s in samples:
        if not s["has_defect"]:
            continue
        union = np.zeros(IMG_SHAPE, dtype=np.uint8)
        for c, rle in s["rles"].items():
            m = rle_decode(rle)
            union |= m
            per_class_ratios[c].append(float(m.mean()))
        union_ratios.append(float(union.mean()))
    union_ratios = np.array(union_ratios)
    print("缺陷面积占比（并集）: 中位 %.4f, P90 %.4f, 最大 %.4f" % (
        np.median(union_ratios), np.percentile(union_ratios, 90), union_ratios.max()))
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in sorted(per_class_ratios):
        rs = np.array(per_class_ratios[c])
        ax.hist(np.clip(rs, 0, 0.5), bins=60, alpha=0.55,
                label=f"class{c} (n={len(rs)}, med={np.median(rs):.3f})")
    ax.set_xlabel("defect area ratio (per-class mask)")
    ax.set_ylabel("images")
    ax.set_title("Defect area ratio distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_mask_area.png", dpi=150)
    plt.close(fig)

    # 图3：4 类缺陷 + 无缺陷示例图，各 3 张
    fig, axes = plt.subplots(5, 3, figsize=(9, 7))
    fig.subplots_adjust(hspace=0.35)
    for row, (cid, title) in enumerate(zip(range(NUM_CLASSES), CLASS_NAMES)):
        picks = [s for s in samples if s["labels"][cid] == 1][:3]
        for col, s in enumerate(picks):
            img = Image.open(s["path"]).convert("L")
            axes[row][col].imshow(img, cmap="gray", aspect="auto")
            axes[row][col].set_title(s["image_id"], fontsize=7)
            axes[row][col].axis("off")
        axes[row][0].set_ylabel(title, fontsize=9)
    picks = [s for s in samples if not s["has_defect"]][:3]
    for col, s in enumerate(picks):
        img = Image.open(s["path"]).convert("L")
        axes[4][col].imshow(img, cmap="gray", aspect="auto")
        axes[4][col].set_title(s["image_id"], fontsize=7)
        axes[4][col].axis("off")
    axes[4][0].set_ylabel("no_defect", fontsize=9)
    fig.suptitle("Examples by label", fontsize=11)
    fig.savefig(fig_dir / "eda_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"EDA 图表已保存到 {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Severstal 数据管线")
    parser.add_argument("--eda", action="store_true", help="输出数据集审计与 EDA 图表")
    parser.add_argument("--refresh-split", action="store_true", help="重新生成划分文件")
    args = parser.parse_args()
    if args.eda:
        eda()
    elif args.refresh_split:
        get_splits(refresh=True)
        print("已重新生成 data/splits.json")
    else:
        parser.print_help()
