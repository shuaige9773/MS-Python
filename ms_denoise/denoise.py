"""传统去噪方法：均值滤波、中值滤波、小波阈值去噪。"""

import cv2
import numpy as np
import pywt

WAVELET_BASES = ["db1", "db2", "db4", "db8", "haar", "sym2", "sym4", "coif1", "bior1.3"]
KERNEL_SIZES = [3, 5, 7, 9]


def mean_filter(img, ksize=5):
    """均值滤波。"""
    return cv2.blur(img, (ksize, ksize))


def median_filter(img, ksize=5):
    """中值滤波（ksize 必须为奇数）。"""
    return cv2.medianBlur(img, ksize)


def wavelet_denoise_channel(channel, wavelet="db4", level=3, mode="soft"):
    """单通道小波阈值去噪（VisuShrink 通用阈值）。

    1. 二维多级小波分解；
    2. 用最细尺度对角细节系数的中位数绝对偏差估计噪声标准差：σ = median(|HH1|) / 0.6745；
    3. 通用阈值 T = σ·sqrt(2·ln N)，对所有细节系数做软/硬阈值处理；
    4. 小波重构，裁剪回原尺寸。
    """
    data = channel.astype(np.float64)
    max_level = pywt.dwt_max_level(min(data.shape), pywt.Wavelet(wavelet).dec_len)
    level = max(1, min(int(level), max_level))

    coeffs = pywt.wavedec2(data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1][-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(data.size))
    if threshold <= 0:
        # 估计不到噪声（如纯色区域）：阈值为 0 时 pywt 软阈值会出现 0/0，直接返回原图
        return data

    new_coeffs = [coeffs[0]] + [
        tuple(pywt.threshold(d, threshold, mode=mode) for d in details)
        for details in coeffs[1:]
    ]
    rec = pywt.waverec2(new_coeffs, wavelet)
    return rec[: data.shape[0], : data.shape[1]]


def wavelet_denoise_color(img, wavelet="db4", level=3, mode="soft"):
    """逐通道（逐波段）小波阈值去噪。"""
    bands = [
        wavelet_denoise_channel(img[:, :, c], wavelet, level, mode)
        for c in range(img.shape[2])
    ]
    return np.clip(np.stack(bands, axis=2), 0, 255).round().astype(np.uint8)


def describe_method(method, params):
    """生成去噪方法的文字描述。"""
    if method == "mean":
        k = params["mean_size"]
        return f"均值滤波({k}x{k})"
    if method == "median":
        k = params["median_size"]
        return f"中值滤波({k}x{k})"
    if method == "wavelet":
        mode = "软" if params["wavelet_mode"] == "soft" else "硬"
        return f"小波变换({params['wavelet_base']}, {params['wavelet_level']}层, {mode}阈值)"
    raise ValueError(f"未知的去噪方法: {method}")


def apply_traditional(img, method, params):
    """按名称执行传统去噪方法。"""
    if method == "mean":
        return mean_filter(img, params["mean_size"])
    if method == "median":
        return median_filter(img, params["median_size"])
    if method == "wavelet":
        return wavelet_denoise_color(
            img, params["wavelet_base"], params["wavelet_level"], params["wavelet_mode"]
        )
    raise ValueError(f"未知的去噪方法: {method}")
