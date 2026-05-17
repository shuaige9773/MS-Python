"""图像加噪、传统去噪与质量评估的纯函数实现。

所有函数都接收/返回 BGR uint8 ndarray（与 cv2 约定一致），不依赖 GUI 状态。
"""

from functools import lru_cache

import cv2
import numpy as np
import pywt
from skimage.metrics import structural_similarity as ssim

# ===================== 加噪 =====================


def add_gaussian_noise(img, sigma):
    """添加高斯噪声。"""
    gauss = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + gauss, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(img, density):
    """添加椒盐噪声（盐点不会被椒点覆盖）。"""
    out = img.copy()
    h, w = out.shape[:2]
    salt = np.random.random((h, w)) < density / 2
    pepper = (np.random.random((h, w)) < density / 2) & ~salt
    out[salt] = 255
    out[pepper] = 0
    return out


def add_poisson_noise(img, lam):
    """添加泊松噪声。"""
    norm = img / 255.0
    noisy = np.random.poisson(norm * lam) / max(lam, 1e-8)
    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


def add_mixed_noise(img, sigma, density):
    """混合噪声：高斯 + 半密度椒盐。"""
    out = add_gaussian_noise(img, sigma)
    return add_salt_pepper_noise(out, density / 2.0)


@lru_cache(maxsize=32)
def create_motion_blur_kernel(length, angle):
    """创建运动模糊核（按 (length, angle) 缓存）。"""
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = np.sin(rad)
    kernel_size = 2 * length + 1
    kernel = np.zeros((kernel_size, kernel_size))

    for i in range(kernel_size):
        x = int(length + dx * (i - length))
        y = int(length + dy * (i - length))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1

    return kernel / np.sum(kernel)


def add_motion_blur(img, length, angle):
    """添加运动模糊。"""
    kernel = create_motion_blur_kernel(int(length), int(angle))
    out = img.copy()
    for c in range(out.shape[2]):
        out[:, :, c] = cv2.filter2D(out[:, :, c], -1, kernel)
    return out


def apply_noise(img, noise_type, params):
    """按噪声类型分发。params 为已读出的参数字典。"""
    if noise_type == "gaussian":
        return add_gaussian_noise(img, params["sigma"])
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(img, params["density"])
    if noise_type == "poisson":
        return add_poisson_noise(img, params["lam"])
    if noise_type == "mixed":
        return add_mixed_noise(img, params["sigma"], params["density"])
    if noise_type == "motion_blur":
        return add_motion_blur(img, params["length"], params["angle"])
    return img.copy()


# ===================== 传统去噪 =====================


def wavelet_denoise_color(img, wavelet="db4", level=3, mode="soft"):
    """彩色图像逐通道小波阈值去噪（VisuShrink + MAD 噪声估计）。"""
    result = np.zeros(img.shape, dtype=np.float64)
    for ch in range(img.shape[2]):
        channel = img[:, :, ch].astype(np.float64)
        max_level = pywt.dwt_max_level(
            min(channel.shape), pywt.Wavelet(wavelet).dec_len
        )
        use_level = max(1, min(int(level), max_level))
        coeffs = pywt.wavedec2(channel, wavelet, level=use_level)

        # 最细尺度对角细节系数的 MAD 估计噪声标准差
        detail = coeffs[-1][-1]
        sigma = np.median(np.abs(detail)) / 0.6745
        uthresh = sigma * np.sqrt(2 * np.log(channel.size))

        new_coeffs = [coeffs[0]]
        for detail_level in coeffs[1:]:
            new_coeffs.append(
                tuple(pywt.threshold(c, uthresh, mode=mode) for c in detail_level)
            )

        rec = pywt.waverec2(new_coeffs, wavelet)
        # 小波重构尺寸可能比原图大 1 像素
        rec = rec[: channel.shape[0], : channel.shape[1]]
        result[:, :, ch] = rec

    return np.clip(result, 0, 255).astype(np.uint8)


def mean_denoise(img, kernel_size):
    return cv2.blur(img, (kernel_size, kernel_size))


def median_denoise(img, kernel_size):
    return cv2.medianBlur(img, kernel_size)


def apply_denoise(img, method, params):
    """按方法分发传统去噪。"""
    if method == "mean":
        return mean_denoise(img, params["mean_size"])
    if method == "median":
        return median_denoise(img, params["median_size"])
    if method == "wavelet":
        return wavelet_denoise_color(
            img, params["wavelet"], params["level"], params["mode"]
        )
    return img.copy()


# ===================== 质量评估 =====================


def _match_shape(img1, img2):
    """尺寸不一致时把 img2 调整到 img1 大小。返回 (img2, mismatched)。"""
    if img1.shape != img2.shape:
        return cv2.resize(img2, (img1.shape[1], img1.shape[0])), True
    return img2, False


def calculate_psnr(original, denoised):
    denoised, _ = _match_shape(original, denoised)
    mse = np.mean(
        (original.astype(np.float32) - denoised.astype(np.float32)) ** 2
    )
    if mse == 0:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))


def calculate_mse(original, denoised):
    denoised, _ = _match_shape(original, denoised)
    return float(
        np.mean((original.astype(np.float32) - denoised.astype(np.float32)) ** 2)
    )


def calculate_ssim(img1, img2, L=255):
    img2, _ = _match_shape(img1, img2)
    return ssim(img1, img2, data_range=L)


def calculate_sam(img1, img2):
    """光谱角映射 (SAM)，返回平均弧度。"""
    img2, _ = _match_shape(img1, img2)
    img1_flat = img1.reshape(-1, img1.shape[2]).astype(np.float64)
    img2_flat = img2.reshape(-1, img2.shape[2]).astype(np.float64)

    dots = np.sum(img1_flat * img2_flat, axis=1)
    norms = np.linalg.norm(img1_flat, axis=1) * np.linalg.norm(img2_flat, axis=1)
    norms[norms == 0] = 1e-8

    cos_angles = np.clip(dots / norms, -1, 1)
    return float(np.mean(np.arccos(cos_angles)))


def shapes_mismatch(img1, img2):
    """供 GUI 判断是否需要给出尺寸告警。"""
    return img1.shape != img2.shape
