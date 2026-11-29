"""在测试集上评估全部去噪方法，生成论文用的结果表和对比图。

用法（在项目根目录下执行）：
    python -m ms_denoise.evaluate --data 数据集文件夹 --sigmas 10 30 50 70

测试集为 models/split.json 中的 test 场景（与训练时的划分一致）。每个 σ、每个场景的噪声由固定随机种子生成，
所有方法处理的是同一份含噪图像。结果输出到 results/：
    eval_detail.csv    每个 σ、每个场景、每种方法的指标和耗时
    eval_summary.csv   每个 σ、每种方法的平均指标和平均耗时
    eval_summary.md    Markdown 表格（每个 σ 下 PSNR 最高者加粗）
    fig_sigma<σ>.png   一个测试场景的伪彩色对比图和光谱曲线
"""

import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
from matplotlib.figure import Figure

from . import denoise, metrics
from .dataset import EVAL_SIGMAS, split_items
from .io_utils import find_spectral_items, item_name, load_spectral
from .models import MODEL_REGISTRY, WEIGHTS_DIR, default_device, denoise_with_model, load_model, model_title
from .noise import apply_noise
from .visual import comparison_figure, display_gain, setup_chinese_font

TRADITIONAL_METHODS = ("mean", "median", "wavelet")
NOISY = "含噪图像"


def test_items(data_dir, weights_dir=None, n_test=10, n_val=2, seed=0):
    """测试集：优先使用 split.json 中记录的场景，没有时按默认参数重新划分。"""
    items = find_spectral_items(data_dir)
    split_file = os.path.join(weights_dir or WEIGHTS_DIR, "split.json")
    if os.path.exists(split_file):
        with open(split_file, encoding="utf-8") as f:
            names = json.load(f)["test"]
        chosen = [p for p in items if item_name(p) in set(names)]
        if len(chosen) == len(names):
            return chosen
        print(f"警告：{split_file} 中的测试场景在数据集中不全，改为重新划分")
    return split_items(items, n_test, n_val, seed)["test"]


def representative_pixel(cube):
    """选一个用于画光谱曲线的像素：平滑后亮度处于 75% 分位数附近（避开暗背景和过曝区域）。"""
    brightness = cv2.blur(cube.mean(axis=2), (15, 15))
    target = np.percentile(brightness, 75)
    r, c = np.unravel_index(np.argmin(np.abs(brightness - target)), brightness.shape)
    return int(r), int(c)


def build_methods(params, models, device):
    methods = {
        denoise.describe_method(m, params): (lambda x, m=m: denoise.apply_traditional(x, m, params))
        for m in TRADITIONAL_METHODS
    }
    for name, model in models.items():
        methods[model_title(name)] = lambda x, model=model: denoise_with_model(model, x, device)
    return methods


def summarize(rows):
    """按 (σ, 方法) 求平均。"""
    groups = {}
    for row in rows:
        groups.setdefault((row["sigma"], row["method"]), []).append(row)
    return [
        {"sigma": sigma, "method": method,
         **{k: float(np.mean([r[k] for r in group])) for k in ("psnr", "ssim", "sam", "mse", "time_sec")},
         "n": len(group)}
        for (sigma, method), group in groups.items()
    ]


def markdown_table(summary, sigmas):
    methods = list(dict.fromkeys(row["method"] for row in summary))
    table = {(r["sigma"], r["method"]): r for r in summary}
    lines = ["| 方法 | " + " | ".join(f"σ={s:g}<br>PSNR / SSIM / SAM" for s in sigmas) + " | 平均耗时 (s) |",
             "|---" * (len(sigmas) + 2) + "|"]
    best = {s: max((table[(s, m)]["psnr"] for m in methods if m != NOISY), default=None) for s in sigmas}
    for method in methods:
        cells = []
        for s in sigmas:
            r = table[(s, method)]
            psnr = f"{r['psnr']:.2f}"
            if method != NOISY and r["psnr"] == best[s]:
                psnr = f"**{psnr}**"
            cells.append(f"{psnr} / {r['ssim']:.4f} / {r['sam']:.4f}")
        times = [table[(s, method)]["time_sec"] for s in sigmas]
        cells.append("-" if method == NOISY else f"{np.mean(times):.2f}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_evaluation(data_dir, sigmas=EVAL_SIGMAS, out_dir="results", params=None, weights_dir=None,
                   device=None, seed=0, figure_scene=None, progress=None):
    """执行评估，返回 (summary, markdown)。progress(done, total, message) 用于报告进度。"""
    device = device or default_device()
    items = test_items(data_dir, weights_dir)
    if not items:
        raise ValueError(f"没有找到测试图像: {data_dir}")
    cubes = {item_name(p): load_spectral(p) for p in items}
    bands = next(iter(cubes.values()))[0].shape[2]

    models = {}
    for name in MODEL_REGISTRY:
        model, _ = load_model(name, device, weights_dir)
        if model is None:
            print(f"提示：{model_title(name)} 没有训练好的权重，不参与评估")
        elif model.bands != bands:
            print(f"提示：{model_title(name)} 按 {model.bands} 个波段训练，测试数据有 {bands} 个波段，不参与评估")
        else:
            models[name] = model
    methods = build_methods(params, models, device)

    os.makedirs(out_dir, exist_ok=True)
    setup_chinese_font()
    figure_scene = figure_scene or next(iter(cubes))
    rows, total, done = [], len(sigmas) * len(cubes), 0
    for si, sigma in enumerate(sigmas):
        for ci, (scene, (clean, wavelengths)) in enumerate(cubes.items()):
            rng = np.random.default_rng(seed * 100003 + si * 1009 + ci)
            noisy = apply_noise(clean, "gaussian", {"sigma": sigma}, rng)
            results = [(NOISY, noisy, 0.0)]
            for method, fn in methods.items():
                start = time.perf_counter()
                out = fn(noisy)
                results.append((method, out, time.perf_counter() - start))
            items_for_figure = [("原始图像", clean, None)]
            for method, out, seconds in results:
                m = metrics.evaluate(clean, out)
                rows.append({"sigma": sigma, "scene": scene, "method": method, **m, "time_sec": seconds})
                items_for_figure.append((method, out, m))
            if scene == figure_scene:
                fig = Figure(figsize=(15, 4.6 * np.ceil((len(items_for_figure) + 1) / 3)), layout="constrained")
                comparison_figure(fig, items_for_figure, wavelengths, display_gain(clean, wavelengths),
                                  representative_pixel(clean))
                fig.suptitle(f"{scene}，高斯噪声 σ={sigma:g}")
                fig.savefig(os.path.join(out_dir, f"fig_sigma{sigma:g}.png"), dpi=110)
            done += 1
            if progress is not None:
                progress(done, total, f"σ={sigma:g} {scene}")

    fields = ["sigma", "scene", "method", "psnr", "ssim", "sam", "mse", "time_sec"]
    with open(os.path.join(out_dir, "eval_detail.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    with open(os.path.join(out_dir, "eval_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["sigma", "method", "psnr", "ssim", "sam", "mse", "time_sec", "n"])
        writer.writeheader()
        writer.writerows(summary)
    md = markdown_table(summary, sigmas)
    header = (f"测试集 {len(cubes)} 个场景（{bands} 个波段）：{', '.join(cubes)}\n\n"
              f"PSNR 单位 dB（各波段平均），SSIM 为各波段平均，SAM 单位为弧度。\n\n")
    with open(os.path.join(out_dir, "eval_summary.md"), "w", encoding="utf-8") as f:
        f.write(header + md + "\n")
    return summary, md


def main(argv=None):
    parser = argparse.ArgumentParser(description="在测试集上评估所有去噪方法")
    parser.add_argument("--data", required=True, help="数据集文件夹（如解压后的 CAVE 目录）")
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(EVAL_SIGMAS),
                        help="高斯噪声 σ（0~255 尺度）")
    parser.add_argument("--out", default="results", help="结果输出目录")
    parser.add_argument("--weights-dir", default=None, help="权重目录，缺省为 models/")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--figure-scene", default=None, help="画对比图的场景名，缺省为第一个测试场景")
    parser.add_argument("--mean-size", type=int, default=5)
    parser.add_argument("--median-size", type=int, default=5)
    parser.add_argument("--wavelet", default="db4", choices=denoise.WAVELET_BASES)
    parser.add_argument("--wavelet-level", type=int, default=3)
    parser.add_argument("--wavelet-mode", default="soft", choices=["soft", "hard"])
    args = parser.parse_args(argv)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    params = {"mean_size": args.mean_size, "median_size": args.median_size, "wavelet_base": args.wavelet,
              "wavelet_level": args.wavelet_level, "wavelet_mode": args.wavelet_mode}
    _, md = run_evaluation(
        args.data, args.sigmas, args.out, params, args.weights_dir, args.device,
        figure_scene=args.figure_scene,
        progress=lambda i, n, msg: print(f"[{i}/{n}] {msg}", flush=True))
    print("\n" + md)
    print(f"\n结果已保存到 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
