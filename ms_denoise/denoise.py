"""传统去噪方法：均值滤波、中值滤波、小波阈值去噪。

输入为 float32 多光谱图像（H×W×B），逐波段处理，输出截断到 [0, 1]。
"""

import cv2
import numpy as np
import pywt
from scipy import ndimage

WAVELET_BASES = ["db1", "db2", "db4", "db8", "haar", "sym2", "sym4", "coif1", "bior1.3"]
KERNEL_SIZES = [3, 5, 7, 9]


def _per_band(func, cube):
    out = np.empty_like(cube, dtype=np.float32)
    for b in range(cube.shape[2]):
        out[:, :, b] = func(np.ascontiguousarray(cube[:, :, b]))
    return out


def mean_filter(cube, ksize=5):
    """均值滤波（逐波段）。"""
    return _per_band(lambda band: cv2.blur(band, (ksize, ksize)), cube)


def median_filter(cube, ksize=5):
    """中值滤波（逐波段）。OpenCV 对浮点数据只支持 3×3 和 5×5，更大的窗口用 scipy 计算（较慢）。"""
    cube = cube.astype(np.float32, copy=False)
    if ksize <= 5:
        return _per_band(lambda band: cv2.medianBlur(band, ksize), cube)
    return ndimage.median_filter(cube, size=(ksize, ksize, 1), mode="nearest")


def wavelet_denoise_channel(channel, wavelet="db4", level=3, mode="soft"):
    """单波段小波阈值去噪（VisuShrink 通用阈值）。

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


def wavelet_denoise(cube, wavelet="db4", level=3, mode="soft"):
    """逐波段小波阈值去噪。"""
    return _per_band(lambda band: wavelet_denoise_channel(band, wavelet, level, mode), cube)


def describe_method(method, params):
    """生成去噪方法的文字描述。"""
    params = {**DEFAULT_DENOISE_PARAMS, **(params or {})}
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


DEFAULT_DENOISE_PARAMS = {
    "mean_size": 5,
    "median_size": 5,
    "wavelet_base": "db4",
    "wavelet_level": 3,
    "wavelet_mode": "soft",
}


def apply_traditional(cube, method, params=None):
    """按名称执行传统去噪方法，结果截断到 [0, 1]。"""
    p = {**DEFAULT_DENOISE_PARAMS, **(params or {})}
    cube = np.asarray(cube, dtype=np.float32)
    if method == "mean":
        out = mean_filter(cube, p["mean_size"])
    elif method == "median":
        out = median_filter(cube, p["median_size"])
    elif method == "wavelet":
        out = wavelet_denoise(cube, p["wavelet_base"], p["wavelet_level"], p["wavelet_mode"])
    else:
        raise ValueError(f"未知的去噪方法: {method}")
    return np.clip(out, 0, 1)
