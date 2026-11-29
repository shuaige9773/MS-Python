"""批量处理：对文件夹内每张图像加噪、用多种方法去噪，保存结果并导出评估指标 CSV。"""

import csv
import os

import numpy as np

from .io_utils import imread, imwrite, list_images
from .metrics import evaluate
from .noise import apply_noise

CSV_FIELDS = ["图像", "方法", "PSNR(dB)", "SSIM", "MSE", "SAM(rad)"]


def _safe_name(text):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def batch_process(input_dir, output_dir, noise_type, noise_params, methods,
                  seed=None, progress=None, stop_event=None):
    """批量处理。

    Args:
        methods: {方法名: 函数(noisy_img) -> denoised_img}，按插入顺序执行。
        seed: 随机种子，便于复现实验结果。
        progress(done, total, filename): 每处理完一张图像调用一次。
    Returns:
        (csv_path, summary)；summary 为 {方法名: 平均指标 dict}。
    """
    paths = list_images(input_dir)
    if not paths:
        raise ValueError(f"文件夹中没有图像: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows = []
    per_method = {name: [] for name in ["含噪图像", *methods]}
    for i, path in enumerate(paths, 1):
        if stop_event is not None and stop_event.is_set():
            break
        stem = os.path.splitext(os.path.basename(path))[0]
        clean = imread(path)
        if clean is None:
            continue
        noisy = apply_noise(clean, noise_type, noise_params, rng)
        imwrite(os.path.join(output_dir, f"{stem}_noisy.png"), noisy)

        results = {"含噪图像": noisy}
        for name, fn in methods.items():
            denoised = fn(noisy)
            results[name] = denoised
            imwrite(os.path.join(output_dir, f"{stem}_{_safe_name(name)}.png"), denoised)

        for name, img in results.items():
            m = evaluate(clean, img)
            per_method[name].append(m)
            rows.append(_row(os.path.basename(path), name, m))
        if progress is not None:
            progress(i, len(paths), os.path.basename(path))

    summary = {
        name: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        for name, ms in per_method.items() if ms
    }
    rows.extend(_row("平均", name, m) for name, m in summary.items())

    csv_path = os.path.join(output_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig 方便 Excel 打开中文
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    return csv_path, summary


def _row(image, method, m):
    return [image, method, f"{m['psnr']:.4f}", f"{m['ssim']:.4f}", f"{m['mse']:.4f}", f"{m['sam']:.4f}"]
