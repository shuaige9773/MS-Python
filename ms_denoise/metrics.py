"""多光谱图像质量评估指标。

输入为 float32 多光谱图像（H×W×B，取值 [0, 1]），ref 为参考（干净）图像。
PSNR、SSIM 按多光谱 / 高光谱去噪文献的惯例逐波段计算后取平均（即 MPSNR、MSSIM）。
"""

import numpy as np
from skimage.metrics import structural_similarity

# 某个波段完全无误差时 PSNR 为无穷大，记为 100 dB
PSNR_MAX = 100.0


def _check(ref, img):
    if ref.shape != img.shape:
        raise ValueError(f"图像尺寸不一致: {ref.shape} vs {img.shape}")
    if ref.ndim == 2:
        ref, img = ref[:, :, None], img[:, :, None]
    return ref.astype(np.float64), img.astype(np.float64)


def mse(ref, img):
    """均方误差（取值尺度 [0, 1]）。"""
    ref, img = _check(ref, img)
    return float(np.mean((ref - img) ** 2))


def psnr(ref, img, data_range=1.0):
    """平均峰值信噪比 MPSNR（dB）：逐波段计算 PSNR 后取平均，越高越好。"""
    ref, img = _check(ref, img)
    band_mse = np.mean((ref - img) ** 2, axis=(0, 1))
    with np.errstate(divide="ignore"):
        band_psnr = 10 * np.log10(data_range ** 2 / band_mse)
    return float(np.mean(np.minimum(band_psnr, PSNR_MAX)))


def ssim(ref, img, data_range=1.0):
    """平均结构相似性 MSSIM：逐波段计算 SSIM 后取平均，越接近 1 越好。

    采用 Wang 等人原始论文的设置：11×11 高斯窗（σ=1.5），K1=0.01，K2=0.03。
    """
    ref, img = _check(ref, img)
    values = [
        structural_similarity(ref[:, :, b], img[:, :, b], data_range=data_range,
                              gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        for b in range(ref.shape[2])
    ]
    return float(np.mean(values))


def sam(ref, img):
    """光谱角映射 SAM（弧度），越低越好。

    每个像素的光谱向量夹角 θ = arccos(<x, y> / (|x|·|y|))，取全图平均；
    任一向量为零的像素不参与平均。
    """
    ref, img = _check(ref, img)
    a = ref.reshape(-1, ref.shape[-1])
    b = img.reshape(-1, img.shape[-1])
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = norms > 0
    if not np.any(valid):
        return 0.0
    cos = np.clip(np.sum(a[valid] * b[valid], axis=1) / norms[valid], -1.0, 1.0)
    return float(np.mean(np.arccos(cos)))


def evaluate(ref, img):
    """计算全部指标，返回 dict。"""
    return {"psnr": psnr(ref, img), "ssim": ssim(ref, img), "mse": mse(ref, img), "sam": sam(ref, img)}
