"""图像质量评估指标。输入均为 uint8 BGR 图像，ref 为参考（干净）图像。"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity

# 两幅图像完全相同时 PSNR 为无穷大，这里与原程序保持一致，返回 100 dB
PSNR_MAX = 100.0


def _match_size(ref, img):
    if img.shape[:2] != ref.shape[:2]:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
    return img


def mse(ref, img):
    """均方误差。"""
    img = _match_size(ref, img)
    return float(np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2))


def psnr(ref, img, data_range=255.0):
    """峰值信噪比（dB），越高越好。"""
    err = mse(ref, img)
    if err == 0:
        return PSNR_MAX
    return float(10 * np.log10(data_range ** 2 / err))


def ssim(ref, img, data_range=255):
    """结构相似性（在灰度图上计算），越接近 1 越好。"""
    img = _match_size(ref, img)
    if ref.ndim == 3:
        ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(ref, img, data_range=data_range))


def sam(ref, img):
    """光谱角映射（弧度），越低越好。

    每个像素的光谱向量夹角 θ = arccos(<x, y> / (|x|·|y|))，取全图平均。
    计算前转为 float64，避免 uint8 相乘溢出；任一向量为零的像素（纯黑）不参与平均。
    """
    img = _match_size(ref, img)
    a = ref.reshape(-1, ref.shape[-1]).astype(np.float64)
    b = img.reshape(-1, img.shape[-1]).astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = norms > 0
    if not np.any(valid):
        return 0.0
    cos = np.clip(np.sum(a[valid] * b[valid], axis=1) / norms[valid], -1.0, 1.0)
    return float(np.mean(np.arccos(cos)))


def evaluate(ref, img):
    """计算全部指标，返回 dict。"""
    return {"psnr": psnr(ref, img), "ssim": ssim(ref, img), "mse": mse(ref, img), "sam": sam(ref, img)}
