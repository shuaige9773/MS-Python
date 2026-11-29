"""噪声模型。

输入为 float32 多光谱图像（H×W×B，取值 [0, 1]），返回新的 float32 图像，不修改输入。
rng 可传入 np.random.Generator 以获得可复现的结果。

约定（与多光谱 / 高光谱去噪文献一致）：
    - 高斯噪声的 σ 按 0~255 尺度给出，实际叠加的标准差为 σ/255；叠加后不截断到 [0, 1]；
    - 椒盐噪声在每个波段上独立添加；
    - 参数可以写成区间 (最小值, 最大值)，每次加噪时在区间内均匀采样（用于盲去噪训练）。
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
    "sigma": 25,         # 高斯噪声标准差（0~255 尺度）
    "density": 0.05,     # 椒盐噪声密度
    "lam": 10,           # 泊松噪声光子数 λ（越小噪声越强）
    "blur_length": 5,    # 动态模糊长度（像素）
    "blur_angle": 45,    # 动态模糊角度（度）
}


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def sample_params(params, rng=None):
    """把写成区间的参数在区间内均匀采样，返回具体参数。"""
    rng = _rng(rng)
    out = {**DEFAULT_PARAMS, **(params or {})}
    for key, value in out.items():
        if isinstance(value, (tuple, list)) and len(value) == 2:
            out[key] = float(rng.uniform(value[0], value[1]))
    return out


def add_gaussian_noise(cube, sigma=25, rng=None):
    """加性高斯白噪声，标准差 σ/255。"""
    noise = _rng(rng).standard_normal(cube.shape, dtype=np.float32) * np.float32(sigma / 255.0)
    return cube + noise


def add_salt_pepper_noise(cube, density=0.05, rng=None):
    """椒盐噪声：每个波段中比例为 density 的像素被置为 1 或 0（各占一半）。"""
    out = cube.copy()
    r = _rng(rng).random(cube.shape, dtype=np.float32)
    out[r < density / 2] = 1.0
    out[(r >= density / 2) & (r < density)] = 0.0
    return out


def add_poisson_noise(cube, lam=10, rng=None):
    """泊松（散粒）噪声：λ 为像素值为 1 时的光子数，λ 越小噪声越强。"""
    counts = _rng(rng).poisson(np.clip(cube, 0, None) * lam)
    return (counts / lam).astype(np.float32)


def add_mixed_noise(cube, sigma=25, density=0.05, rng=None):
    """混合噪声：先加高斯噪声，再加密度减半的椒盐噪声。"""
    rng = _rng(rng)
    return add_salt_pepper_noise(add_gaussian_noise(cube, sigma, rng), density / 2, rng)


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
    return _motion_blur_kernel(int(round(length)), float(angle)).copy()


def add_motion_blur(cube, length=5, angle=45):
    """线性动态模糊（各波段使用同一个模糊核）。"""
    kernel = motion_blur_kernel(length, angle)
    out = np.empty_like(cube)
    for b in range(cube.shape[2]):
        out[:, :, b] = cv2.filter2D(cube[:, :, b], -1, kernel)
    return out


def apply_noise(cube, noise_type, params=None, rng=None):
    """按类型添加噪声。params 缺省项取 DEFAULT_PARAMS，区间参数会先采样。"""
    rng = _rng(rng)
    p = sample_params(params, rng)
    cube = np.asarray(cube, dtype=np.float32)
    if noise_type == "gaussian":
        return add_gaussian_noise(cube, p["sigma"], rng)
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(cube, p["density"], rng)
    if noise_type == "poisson":
        return add_poisson_noise(cube, p["lam"], rng)
    if noise_type == "mixed":
        return add_mixed_noise(cube, p["sigma"], p["density"], rng)
    if noise_type == "motion_blur":
        return add_motion_blur(cube, p["blur_length"], p["blur_angle"])
    raise ValueError(f"未知的噪声类型: {noise_type}")


def _fmt(value):
    if isinstance(value, (tuple, list)):
        return f"[{value[0]:g},{value[1]:g}]"
    return f"{value:g}"


def describe_noise(noise_type, params=None):
    """生成噪声设置的文字描述，用于标题和结果表。"""
    p = {**DEFAULT_PARAMS, **(params or {})}
    name = NOISE_TYPES.get(noise_type, noise_type)
    if noise_type == "gaussian":
        sep = "∈" if isinstance(p["sigma"], (tuple, list)) else "="
        return f"{name}(σ{sep}{_fmt(p['sigma'])})"
    if noise_type == "salt_pepper":
        return f"{name}(密度={_fmt(p['density'])})"
    if noise_type == "poisson":
        return f"{name}(λ={_fmt(p['lam'])})"
    if noise_type == "mixed":
        d = p["density"]
        half = [v / 2 for v in d] if isinstance(d, (tuple, list)) else d / 2
        return f"{name}(σ={_fmt(p['sigma'])}, 椒盐密度={_fmt(half)})"
    if noise_type == "motion_blur":
        return f"{name}(长度={_fmt(p['blur_length'])}, 角度={_fmt(p['blur_angle'])}°)"
    return name
