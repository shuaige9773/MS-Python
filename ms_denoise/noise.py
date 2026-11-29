"""噪声模型。

所有函数输入 uint8 图像（H×W×C），返回新的 uint8 图像，不修改输入。
rng 参数可传入 np.random.Generator 以获得可复现的结果。
"""

from functools import lru_cache

import cv2
import numpy as np

NOISE_TYPES = {
    "gaussian": "高斯噪声",
    "salt_pepper": "椒盐噪声",
    "poisson": "泊松噪声",
    "mixed": "混合噪声",
    "motion_blur": "动态模糊",
}

DEFAULT_PARAMS = {
    "sigma": 25,         # 高斯噪声标准差
    "density": 0.05,     # 椒盐噪声密度
    "lam": 10,           # 泊松噪声光子数 λ（越小噪声越强）
    "blur_length": 5,    # 动态模糊长度
    "blur_angle": 45,    # 动态模糊角度（度）
}


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def add_gaussian_noise(img, sigma=25, rng=None):
    """加性高斯白噪声 N(0, σ²)。"""
    noise = _rng(rng).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(img, density=0.05, rng=None):
    """椒盐噪声：比例为 density 的像素被置为 255 或 0（各占一半，所有通道同时置位）。"""
    out = img.copy()
    r = _rng(rng).random(img.shape[:2])
    out[r < density / 2] = 255
    out[(r >= density / 2) & (r < density)] = 0
    return out


def add_poisson_noise(img, lam=10, rng=None):
    """泊松（散粒）噪声：λ 为最大光子数，λ 越小噪声越强。"""
    norm = img.astype(np.float64) / 255.0
    noisy = _rng(rng).poisson(norm * lam) / lam
    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


def add_mixed_noise(img, sigma=25, density=0.05, rng=None):
    """混合噪声：先加高斯噪声，再加密度减半的椒盐噪声。"""
    rng = _rng(rng)
    return add_salt_pepper_noise(add_gaussian_noise(img, sigma, rng), density / 2, rng)


@lru_cache(maxsize=32)
def _motion_blur_kernel(length, angle):
    rad = np.deg2rad(angle)
    dx, dy = np.cos(rad), np.sin(rad)
    size = 2 * length + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        x = int(round(length + dx * (i - length)))
        y = int(round(length + dy * (i - length)))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1
    kernel /= kernel.sum()
    kernel.setflags(write=False)  # 缓存对象只读，防止被意外修改
    return kernel


def motion_blur_kernel(length, angle):
    """生成线性运动模糊核（尺寸 (2L+1)×(2L+1)，元素和为 1）。"""
    return _motion_blur_kernel(int(length), float(angle)).copy()


def add_motion_blur(img, length=5, angle=45):
    """线性动态模糊。"""
    return cv2.filter2D(img, -1, motion_blur_kernel(length, angle))


def apply_noise(img, noise_type, params=None, rng=None):
    """按类型添加噪声。params 缺省项取 DEFAULT_PARAMS。"""
    p = {**DEFAULT_PARAMS, **(params or {})}
    if noise_type == "gaussian":
        return add_gaussian_noise(img, p["sigma"], rng)
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(img, p["density"], rng)
    if noise_type == "poisson":
        return add_poisson_noise(img, p["lam"], rng)
    if noise_type == "mixed":
        return add_mixed_noise(img, p["sigma"], p["density"], rng)
    if noise_type == "motion_blur":
        return add_motion_blur(img, p["blur_length"], p["blur_angle"])
    raise ValueError(f"未知的噪声类型: {noise_type}")


def describe_noise(noise_type, params=None):
    """生成噪声设置的文字描述，用于标题和结果表。"""
    p = {**DEFAULT_PARAMS, **(params or {})}
    name = NOISE_TYPES.get(noise_type, noise_type)
    if noise_type == "gaussian":
        return f"{name}(σ={p['sigma']:g})"
    if noise_type == "salt_pepper":
        return f"{name}(密度={p['density']:g})"
    if noise_type == "poisson":
        return f"{name}(λ={p['lam']:g})"
    if noise_type == "mixed":
        return f"{name}(σ={p['sigma']:g}, 密度={p['density'] / 2:g})"
    if noise_type == "motion_blur":
        return f"{name}(长度={p['blur_length']:g}, 角度={p['blur_angle']:g}°)"
    return name
