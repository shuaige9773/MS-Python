"""模型训练。

命令行用法（在项目根目录下执行）：
    python -m ms_denoise.train --data 数据集文件夹 --model all --epochs 100

默认按 CAVE 数据集的惯例做盲高斯去噪训练：σ 在 [5, 75] 内随机（0~255 尺度）。
数据集按场景划分为训练 / 验证 / 测试集（固定随机种子），划分结果保存在 models/split.json，
评估脚本 evaluate.py 会使用同一个测试集。
训练完成后权重保存到 models/<模型名>.pth，训练曲线保存到 models/<模型名>_history.csv。
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import load_cubes, make_validation_set, MultispectralDataset, split_items
from .io_utils import find_spectral_items, item_name
from .models import (DEFAULT_LR, MODEL_REGISTRY, WEIGHTS_DIR, build_model, default_device, model_title,
                     save_checkpoint, weights_path)
from .noise import NOISE_TYPES, describe_noise


class TrainingStopped(Exception):
    """训练被用户中止。"""


def _jsonable(params):
    return {k: list(v) if isinstance(v, tuple) else v for k, v in (params or {}).items()}


def evaluate_psnr(model, samples, device, batch_size=8):
    """验证集平均 MPSNR（dB）：每个样本逐波段计算 PSNR 取平均，再对所有样本取平均。"""
    model.eval()
    values = []
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            noisy = torch.stack([s[0] for s in samples[i:i + batch_size]]).to(device)
            clean = torch.stack([s[1] for s in samples[i:i + batch_size]]).to(device)
            out = model(noisy).clamp(0, 1)
            band_mse = torch.mean((out - clean) ** 2, dim=(2, 3)).clamp_min(1e-10)
            values.extend(torch.mean(10 * torch.log10(1.0 / band_mse), dim=1).tolist())
    return float(np.mean(values))


def train_model(name, train_cubes, val_samples, epochs=100, batch_size=16, lr=None, patch_size=64,
                patches_per_image=64, noise_type="gaussian", noise_params=None, device=None,
                weights_dir=None, seed=0, time_limit=None, progress=None, stop_event=None, meta=None):
    """训练单个模型，验证集 MPSNR 最高时保存权重。

    学习率按余弦退火从 lr 降到 lr/100（lr 缺省时取 models.DEFAULT_LR 中该模型的值）；
    给出 time_limit（秒）时按已用时间的比例退火，到时结束训练。
    progress(epoch, epochs, train_loss, val_psnr, elapsed) 在每个 epoch 结束时调用；
    stop_event（threading.Event）被置位时抛出 TrainingStopped。
    返回 {"best_psnr", "weights", "history"}。
    """
    torch.manual_seed(seed)
    lr = lr or DEFAULT_LR.get(name, 1e-3)
    device = torch.device(device) if device else default_device()
    bands = train_cubes[0].shape[2]

    dataset = MultispectralDataset(train_cubes, noise_type, noise_params, patch_size,
                                   patches_per_image, augment=True, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(dataset) >= batch_size)
    model = build_model(name, bands).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    out_path = weights_path(name, weights_dir)
    total_steps = max(1, epochs * len(loader))
    base_meta = {
        **(meta or {}),
        "bands": bands,
        "noise_type": noise_type,
        "noise_params": _jsonable(noise_params),
        "noise": describe_noise(noise_type, noise_params),
        "patch_size": patch_size,
        "batch_size": batch_size,
        "lr": lr,
    }

    start = time.time()
    best_psnr, step, history = -math.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count, out_of_time = 0.0, 0, False
        for noisy, clean in loader:
            if stop_event is not None and stop_event.is_set():
                raise TrainingStopped()
            elapsed = time.time() - start
            frac = step / total_steps
            if time_limit:
                frac = max(frac, elapsed / time_limit)
            for group in optimizer.param_groups:
                group["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))

            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = torch.mean((model(noisy) - clean) ** 2)
            loss.backward()
            optimizer.step()
            total += loss.item() * noisy.size(0)
            count += noisy.size(0)
            step += 1
            if time_limit and time.time() - start >= time_limit:
                out_of_time = True
                break

        train_loss = total / max(count, 1)
        val_psnr = evaluate_psnr(model, val_samples, device)
        elapsed = time.time() - start
        history.append({"epoch": epoch, "step": step, "train_loss": train_loss,
                        "val_psnr": val_psnr, "lr": optimizer.param_groups[0]["lr"],
                        "time_sec": round(elapsed, 1)})
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(out_path, name, model, {
                **base_meta, "epoch": epoch, "steps": step, "val_psnr": val_psnr,
                "train_time_sec": round(elapsed, 1)})
        if progress is not None:
            progress(epoch, epochs, train_loss, val_psnr, elapsed)
        if out_of_time:
            break

    history_path = out_path.with_name(f"{name}_history.csv")
    with open(history_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return {"best_psnr": best_psnr, "weights": str(out_path), "history": history}


def prepare_training(data_dir, n_test=10, n_val=2, split_seed=0, noise_type="gaussian",
                     noise_params=None, weights_dir=None, progress=None):
    """划分数据集、读取训练和验证图像、生成验证样本，并把划分结果写入 split.json。"""
    items = find_spectral_items(data_dir)
    if not items:
        raise ValueError(f"文件夹中没有找到多光谱图像: {data_dir}")
    split = split_items(items, n_test, n_val, split_seed)
    paths = split["train"] + [p for p in split["val"] if p not in split["train"]]
    cubes, wavelengths = load_cubes(paths, progress)
    by_path = dict(zip(paths, cubes))
    train_cubes = [by_path[p] for p in split["train"]]
    val_samples = make_validation_set([by_path[p] for p in split["val"]], noise_type, noise_params)

    split_names = {k: [item_name(p) for p in v] for k, v in split.items()}
    split_file = os.path.join(weights_dir or WEIGHTS_DIR, "split.json")
    os.makedirs(os.path.dirname(split_file), exist_ok=True)
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump({"dataset": item_name(data_dir), "seed": split_seed, **split_names},
                  f, ensure_ascii=False, indent=2)

    meta = {"dataset": item_name(data_dir), "wavelengths": wavelengths, "split": split_names}
    return train_cubes, val_samples, meta


def _param(values):
    """命令行参数：给 1 个值为固定参数，给 2 个值为区间。"""
    return values[0] if len(values) == 1 else (values[0], values[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练 MS-ResNet / DAE-SPP 多光谱去噪模型")
    parser.add_argument("--data", required=True, help="数据集文件夹（如解压后的 CAVE 目录）")
    parser.add_argument("--model", default="all", choices=list(MODEL_REGISTRY) + ["all"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--time-limit", type=float, default=None,
                        help="每个模型的最长训练时间（分钟），到时自动结束")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None,
                        help="初始学习率，缺省时 MS-ResNet 为 3e-4、DAE-SPP 为 1e-3")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--patches-per-image", type=int, default=64)
    parser.add_argument("--noise-type", default="gaussian", choices=list(NOISE_TYPES))
    parser.add_argument("--sigma", type=float, nargs="+", default=[5, 75],
                        help="高斯噪声 σ（0~255 尺度），给两个值表示区间（盲去噪）")
    parser.add_argument("--density", type=float, nargs="+", default=[0.05], help="椒盐噪声密度")
    parser.add_argument("--lam", type=float, nargs="+", default=[10], help="泊松噪声光子数 λ")
    parser.add_argument("--n-test", type=int, default=10, help="测试集场景数")
    parser.add_argument("--n-val", type=int, default=2, help="验证集场景数")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu / cuda，缺省自动选择")
    parser.add_argument("--threads", type=int, default=None, help="CPU 训练使用的线程数")
    parser.add_argument("--weights-dir", default=None, help="权重保存目录，缺省为 models/")
    args = parser.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    noise_params = {"sigma": _param(args.sigma), "density": _param(args.density), "lam": _param(args.lam)}
    print(f"噪声: {describe_noise(args.noise_type, noise_params)}")

    train_cubes, val_samples, meta = prepare_training(
        args.data, args.n_test, args.n_val, args.split_seed, args.noise_type, noise_params,
        args.weights_dir)
    split = meta["split"]
    print(f"训练 {len(split['train'])} 个场景，验证 {len(split['val'])} 个，测试 {len(split['test'])} 个；"
          f"{train_cubes[0].shape[2]} 个波段；验证样本 {len(val_samples)} 个")

    names = list(MODEL_REGISTRY) if args.model == "all" else [args.model]
    for name in names:
        print(f"\n=== 训练 {model_title(name)} ===", flush=True)

        def report(epoch, epochs, loss, val_psnr, elapsed):
            print(f"[{epoch:3d}/{epochs}] loss={loss:.6f}  val_MPSNR={val_psnr:.2f} dB  "
                  f"用时 {elapsed / 60:.1f} 分钟", flush=True)

        result = train_model(
            name, train_cubes, val_samples, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, patch_size=args.patch_size, patches_per_image=args.patches_per_image,
            noise_type=args.noise_type, noise_params=noise_params, device=args.device,
            weights_dir=args.weights_dir, seed=args.split_seed,
            time_limit=args.time_limit * 60 if args.time_limit else None,
            progress=report, meta=meta)
        print(f"最佳验证 MPSNR: {result['best_psnr']:.2f} dB，权重已保存到 {result['weights']}")


if __name__ == "__main__":
    main()
