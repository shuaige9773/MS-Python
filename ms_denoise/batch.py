"""批量处理：对文件夹内每幅（多光谱）图像加噪、用多种方法去噪，保存伪彩色预览图并导出评估指标 CSV。"""

import csv
import os

import cv2
import numpy as np

from .io_utils import find_spectral_items, item_name, load_spectral, write_image
from .metrics import evaluate
from .noise import apply_noise
from .visual import display_gain, render_rgb

CSV_FIELDS = ["图像", "方法", "PSNR(dB)", "SSIM", "MSE", "SAM(rad)"]


def _safe_name(text):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def _save_preview(path, cube, wavelengths, gain):
    write_image(path, cv2.cvtColor(render_rgb(cube, wavelengths, gain), cv2.COLOR_RGB2BGR))


def batch_process(input_dir, output_dir, noise_type, noise_params, methods,
                  seed=None, progress=None, stop_event=None):
    """批量处理。

    Args:
        input_dir: 数据集文件夹，其中每个波段子文件夹（如 CAVE 的场景）或图像文件为一幅图像。
        methods: {方法名: 函数(noisy_cube) -> denoised_cube}，按插入顺序执行；
                 函数抛出 ValueError（如模型与波段数不符）时跳过该方法。
        seed: 随机种子，便于复现实验结果。
        progress(done, total, name): 每处理完一幅图像调用一次。
    Returns:
        (csv_path, summary, skipped)；summary 为 {方法名: 平均指标 dict}，skipped 为 {方法名: 原因}。
    """
    items = find_spectral_items(input_dir)
    if not items:
        raise ValueError(f"文件夹中没有图像: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows, skipped = [], {}
    per_method = {name: [] for name in ["含噪图像", *methods]}
    for i, path in enumerate(items, 1):
        if stop_event is not None and stop_event.is_set():
            break
        name = item_name(path)
        clean, wavelengths = load_spectral(path)
        gain = display_gain(clean, wavelengths)
        noisy = apply_noise(clean, noise_type, noise_params, rng)
        _save_preview(os.path.join(output_dir, f"{name}_original.png"), clean, wavelengths, gain)
        _save_preview(os.path.join(output_dir, f"{name}_noisy.png"), noisy, wavelengths, gain)

        results = {"含噪图像": noisy}
        for method, fn in methods.items():
            try:
                results[method] = fn(noisy)
            except ValueError as e:
                skipped[method] = str(e)
                continue
            _save_preview(os.path.join(output_dir, f"{name}_{_safe_name(method)}.png"),
                          results[method], wavelengths, gain)

        for method, cube in results.items():
            m = evaluate(clean, cube)
            per_method[method].append(m)
            rows.append(_row(name, method, m))
        if progress is not None:
            progress(i, len(items), name)

    summary = {
        method: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        for method, ms in per_method.items() if ms
    }
    rows.extend(_row("平均", method, m) for method, m in summary.items())

    csv_path = os.path.join(output_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig 方便 Excel 打开中文
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    return csv_path, summary, skipped


def _row(image, method, m):
    return [image, method, f"{m['psnr']:.4f}", f"{m['ssim']:.4f}", f"{m['mse']:.6g}", f"{m['sam']:.4f}"]
