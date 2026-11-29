"""模型训练。

命令行用法（在项目根目录下执行）：
    python -m ms_denoise.train --data 数据集文件夹 --model all --epochs 50
训练完成后权重保存到 models/<模型名>.pth，训练曲线保存到 models/<模型名>_history.csv。
"""

import argparse
import csv
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import MultispectralDataset
from .io_utils import imread, list_images
from .models import MODEL_REGISTRY, build_model, default_device, model_title, weights_path

TRAIN_NOISE_TYPES = ["gaussian", "salt_pepper", "poisson", "mixed"]


class TrainingStopped(Exception):
    """训练被用户中止。"""


def load_images(image_dir):
    paths = list_images(image_dir)
    images = [img for img in (imread(p) for p in paths) if img is not None]
    if not images:
        raise ValueError(f"文件夹中没有可读取的图像: {image_dir}")
    return images


def split_images(images, val_ratio=0.1, seed=0):
    """按图像划分训练集 / 验证集；只有 1 张图像时两者共用。"""
    if len(images) < 2:
        return images, images
    order = list(range(len(images)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(images) * val_ratio)))
    val = [images[i] for i in order[:n_val]]
    train = [images[i] for i in order[n_val:]]
    return train, val


def train_model(name, image_dir=None, images=None, epochs=20, batch_size=16, lr=1e-3,
                patch_size=64, patches_per_image=16, noise_type="gaussian", noise_level=25,
                noise_params=None, val_ratio=0.1, device=None, weights_dir=None, seed=0,
                progress=None, stop_event=None):
    """训练单个模型，验证集 PSNR 最高时保存权重。

    progress(epoch, epochs, train_loss, val_psnr) 在每个 epoch 结束时调用；
    stop_event（threading.Event）被置位时抛出 TrainingStopped。
    返回 {"best_psnr", "weights", "history"}。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device) if device else default_device()

    if images is None:
        images = load_images(image_dir)
    train_imgs, val_imgs = split_images(images, val_ratio, seed)

    common = dict(noise_type=noise_type, noise_level=noise_level, noise_params=noise_params,
                  patch_size=patch_size)
    train_loader = DataLoader(
        MultispectralDataset(train_imgs, patches_per_image=patches_per_image, augment=True, **common),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        MultispectralDataset(val_imgs, patches_per_image=4, augment=False, **common),
        batch_size=batch_size, shuffle=False,
    )

    model = build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    out_path = weights_path(name, weights_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_psnr = -float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for noisy, clean in train_loader:
            if stop_event is not None and stop_event.is_set():
                raise TrainingStopped()
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = criterion(model(noisy), clean)
            loss.backward()
            optimizer.step()
            total += loss.item() * noisy.size(0)
            count += noisy.size(0)
        scheduler.step()
        train_loss = total / max(count, 1)

        val_psnr = evaluate_psnr(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_psnr": val_psnr})
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), out_path)
        if progress is not None:
            progress(epoch, epochs, train_loss, val_psnr)

    history_path = out_path.with_name(f"{name}_history.csv")
    with open(history_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_psnr"])
        writer.writeheader()
        writer.writerows(history)

    return {"best_psnr": best_psnr, "weights": str(out_path), "history": history}


def evaluate_psnr(model, loader, device):
    """验证集平均 PSNR（dB），像素范围 [0, 1]。"""
    model.eval()
    values = []
    with torch.no_grad():
        for noisy, clean in loader:
            out = model(noisy.to(device)).clamp(0, 1)
            err = torch.mean((out - clean.to(device)) ** 2, dim=(1, 2, 3))
            values.extend((10 * torch.log10(1.0 / err.clamp_min(1e-10))).tolist())
    return float(np.mean(values))


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练 MS-ResNet / DAE-SPP 去噪模型")
    parser.add_argument("--data", required=True, help="干净图像所在文件夹")
    parser.add_argument("--model", default="all", choices=list(MODEL_REGISTRY) + ["all"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--noise-type", default="gaussian", choices=TRAIN_NOISE_TYPES)
    parser.add_argument("--noise-level", type=float, default=25,
                        help="gaussian: σ；salt_pepper: 密度×100；poisson: λ；mixed: σ")
    parser.add_argument("--device", default=None, help="cpu / cuda，缺省自动选择")
    parser.add_argument("--weights-dir", default=None, help="权重保存目录，缺省为 models/")
    args = parser.parse_args(argv)

    images = load_images(args.data)
    print(f"读取到 {len(images)} 张图像")
    names = list(MODEL_REGISTRY) if args.model == "all" else [args.model]
    for name in names:
        print(f"\n=== 训练 {model_title(name)} ===")
        start = time.time()

        def report(epoch, epochs, loss, val_psnr):
            print(f"[{epoch:3d}/{epochs}] loss={loss:.6f}  val_PSNR={val_psnr:.2f} dB  "
                  f"用时 {time.time() - start:.0f}s")

        result = train_model(
            name, images=images, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            patch_size=args.patch_size, patches_per_image=args.patches_per_image,
            noise_type=args.noise_type, noise_level=args.noise_level,
            device=args.device, weights_dir=args.weights_dir, progress=report,
        )
        print(f"最佳验证 PSNR: {result['best_psnr']:.2f} dB，权重已保存到 {result['weights']}")


if __name__ == "__main__":
    main()
