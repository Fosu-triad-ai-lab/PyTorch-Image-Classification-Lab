"""实验4：Severstal 钢板缺陷多标签分类训练入口。

- 模型：ImageNet 预训练 ResNet18/34 或 ViT-B/16，输出 4 维 logits（多标签）。
- 损失：加权 BCEWithLogitsLoss，pos_weight 按训练集类别频率计算（`--no-pos-weight` 可关）。
- 选择：按验证集 macro-F1（阈值 0.5）保存最优模型；最优阈值搜索在 evaluate.py 里做。
"""
import argparse
import csv
import json
import random
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import models

from data import CLASS_NAMES, NUM_CLASSES, SEED, label_matrix, make_loaders

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints"

ARCH_CHOICES = ["resnet18", "resnet34", "vit_b_16"]
VIT_DEFAULT_WIDTH = 1024  # ViT 在 1600 宽下算力不可接受，默认缩到 1024


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _adapt_vit_resolution(net, h, w, patch=16):
    """把 ViT 的 14x14 位置编码双三次插值到 (h//16, w//16)，并放开方形输入限制。

    torchvision 的 ViT 只接受 224x224，这个补丁是社区标准做法（timm 同款）。
    """
    pe = net.encoder.pos_embedding.detach()
    dim = pe.shape[-1]
    cls_token, grid = pe[:, :1], pe[:, 1:]
    g = int(round(grid.shape[1] ** 0.5))
    grid = grid.reshape(1, g, g, dim).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(h // patch, w // patch),
                         mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, -1, dim)
    net.encoder.pos_embedding = nn.Parameter(torch.cat([cls_token, grid], dim=1))

    def _process_input(self, x):
        n, c, hh, ww = x.shape
        p = self.patch_size
        torch._assert(hh % p == 0 and ww % p == 0, "输入高宽需为 patch 的倍数")
        x = self.conv_proj(x)                 # (n, dim, nh, nw)
        x = x.flatten(2)                      # (n, dim, nh*nw)
        return x.permute(0, 2, 1)             # (n, nh*nw, dim)

    net._process_input = types.MethodType(_process_input, net)


def build_model(arch, freeze_backbone=False, img_width=None):
    """构造多标签模型；freeze_backbone 时只训练最后的分类头。

    ViT 需要 img_width 来确定位置编码插值后的网格大小（高固定 256）。
    """
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        head_name, in_dim = "fc", net.fc.in_features
    elif arch == "resnet34":
        net = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        head_name, in_dim = "fc", net.fc.in_features
    elif arch == "vit_b_16":
        net = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        _adapt_vit_resolution(net, 256, img_width or VIT_DEFAULT_WIDTH)
        head_name, in_dim = "heads", net.heads.head.in_features
    else:
        raise ValueError(f"不支持的模型: {arch}")
    if freeze_backbone:
        for p in net.parameters():
            p.requires_grad = False
    if head_name == "fc":
        net.fc = nn.Linear(in_dim, NUM_CLASSES)
    else:
        net.heads = nn.Linear(in_dim, NUM_CLASSES)
    return net


def f1_per_class(probs, targets, thr=0.5):
    """逐类二分类 F1（probs/targets 均为 (N, 4) numpy）。"""
    pred = probs > thr
    tgt = targets > 0.5
    f1s = []
    for k in range(NUM_CLASSES):
        tp = np.logical_and(pred[:, k], tgt[:, k]).sum()
        fp = np.logical_and(pred[:, k], ~tgt[:, k]).sum()
        fn = np.logical_and(~pred[:, k], tgt[:, k]).sum()
        f1s.append(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0)
    return f1s


@torch.no_grad()
def evaluate_split(net, loader, criterion, device, amp=True, max_batches=0):
    """在给定 split 上推理，返回 (平均损失, probs, targets)。"""
    net.eval()
    losses, probs, targets = [], [], []
    for i, (imgs, labels, _) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = net(imgs)
        loss = criterion(logits.float(), labels)
        losses.append(loss.item())
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(labels.cpu().numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    targets = np.concatenate(targets) if targets else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return float(np.mean(losses)) if losses else float("nan"), probs, targets


def main():
    parser = argparse.ArgumentParser(description="Severstal 多标签分类训练")
    parser.add_argument("--arch", default="resnet18", choices=ARCH_CHOICES)
    parser.add_argument("--freeze-backbone", action="store_true", help="冻结骨干，只训分类头")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--img-width", type=int, default=0, help="缩放到 (256, N)；0 表示原图 1600")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-amp", action="store_true", help="关闭 bf16 自动混合精度")
    parser.add_argument("--no-pos-weight", action="store_true", help="关闭类别频率加权")
    parser.add_argument("--max-train-batches", type=int, default=0, help="smoke test 用，0 表示全量")
    parser.add_argument("--run-name", default="", help="默认按结构+冻结自动命名")
    args = parser.parse_args()

    run_name = args.run_name or (args.arch + ("_frozen" if args.freeze_backbone else ""))
    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = not args.no_amp

    LOG_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)

    img_width = args.img_width or (VIT_DEFAULT_WIDTH if args.arch == "vit_b_16" else None)
    train_loader, val_loader, _, (train_samples, val_samples, _) = make_loaders(
        batch_size=args.batch_size, num_workers=args.num_workers, img_width=img_width)

    # pos_weight = 负样本数 / 正样本数，逐类计算
    train_lab = label_matrix(train_samples)
    pos = train_lab.sum(0)
    neg = len(train_lab) - pos
    pos_weight_np = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0).astype(np.float32)
    pos_weight = None if args.no_pos_weight else torch.tensor(pos_weight_np, device=device)

    net = build_model(args.arch, args.freeze_backbone, img_width).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    config = {
        "run_name": run_name, "args": vars(args), "device": str(device),
        "pos_weight": pos_weight_np.tolist(),
        "class_names": CLASS_NAMES,
        "n_train": len(train_samples), "n_val": len(val_samples),
        "python": __import__("sys").version.split()[0],
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(LOG_DIR / f"{run_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)

    print(f"运行 {run_name} | {args.arch} | img_width={img_width or 1600} | "
          f"batch={args.batch_size} | epochs={args.epochs} | device={device}")
    print(f"train={len(train_samples)} val={len(val_samples)} pos_weight={pos_weight_np.round(2).tolist()}")

    csv_path = LOG_DIR / f"{run_name}.csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow(["epoch", "train_loss", "val_loss", "val_macro_f1"]
                    + [f"f1_{c}" for c in CLASS_NAMES] + ["lr", "time_sec"])

    best_f1, best_epoch = -1.0, -1
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        losses = []
        for i, (imgs, labels, _) in enumerate(train_loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                logits = net(imgs)
            loss = criterion(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses))
        scheduler.step()

        val_loss, val_probs, val_tgt = evaluate_split(
            net, val_loader, val_criterion, device, amp=amp, max_batches=args.max_train_batches)
        f1s = f1_per_class(val_probs, val_tgt)
        macro_f1 = float(np.mean(f1s))
        ep_sec = time.time() - t_ep
        lr_now = optimizer.param_groups[0]["lr"]
        writer.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{macro_f1:.4f}"]
                        + [f"{v:.4f}" for v in f1s] + [f"{lr_now:.2e}", f"{ep_sec:.1f}"])
        csv_file.flush()
        print(f"epoch {epoch:3d}/{args.epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | macro_f1 {macro_f1:.4f} | "
              f"[{' '.join(f'{v:.3f}' for v in f1s)}] | {ep_sec:.1f}s", flush=True)

        if macro_f1 > best_f1:
            best_f1, best_epoch = macro_f1, epoch
            torch.save({
                "model_state": net.state_dict(),
                "config": config,
                "best_epoch": best_epoch,
                "val_macro_f1": best_f1,
                "class_names": CLASS_NAMES,
            }, CKPT_DIR / f"{run_name}.pth")

    csv_file.close()
    total = time.time() - t_start
    with open(LOG_DIR / f"{run_name}_train_time.txt", "w", encoding="utf-8") as f:
        f.write(f"{total:.1f}\n")
    print(f"最优 epoch {best_epoch}，val macro-F1 {best_f1:.4f}；总耗时 {total/60:.1f} 分钟")

    # 曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    epochs = [int(r["epoch"]) for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [float(r["train_loss"]) for r in rows], label="train")
    ax1.plot(epochs, [float(r["val_loss"]) for r in rows], label="val")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("BCE loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(epochs, [float(r["val_macro_f1"]) for r in rows], label="macro-F1")
    for c in CLASS_NAMES:
        ax2.plot(epochs, [float(r[f"f1_{c}"]) for r in rows], "--", alpha=0.6, label=c)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("F1 @0.5")
    ax2.set_title("Validation F1")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run_name}_curves.png", dpi=150)
    plt.close(fig)
    print(f"曲线已保存到 {FIG_DIR / f'{run_name}_curves.png'}")


if __name__ == "__main__":
    main()
