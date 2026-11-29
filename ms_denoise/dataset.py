"""训练数据：数据集划分、随机图块采样、在线加噪、固定的验证集。"""

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import item_name, load_spectral
from .noise import DEFAULT_PARAMS, apply_noise

# 验证 / 测试时高斯噪声的标准差（与多光谱去噪文献的常用设置一致）
EVAL_SIGMAS = (10, 30, 50, 70)


def split_items(items, n_test=10, n_val=2, seed=0):
    """按场景划分训练 / 验证 / 测试集（固定随机种子，结果可复现）。

    CAVE 的 32 个场景划分为 训练 20 / 验证 2 / 测试 10。图像少于 3 幅时三者共用全部图像。
    """
    items = sorted(items, key=item_name)
    n = len(items)
    if n < 3:
        return {"train": list(items), "val": list(items), "test": list(items)}
    order = items[:]
    random.Random(seed).shuffle(order)
    n_test = min(n_test, n // 3)
    n_val = max(1, min(n_val, (n - n_test) // 4))
    return {
        "train": sorted(order[n_test + n_val:], key=item_name),
        "val": sorted(order[n_test:n_test + n_val], key=item_name),
        "test": sorted(order[:n_test], key=item_name),
    }


def load_cubes(paths, progress=None):
    """读取多幅多光谱图像，返回 (cubes, wavelengths)。要求波段数一致。"""
    cubes, wavelengths = [], None
    for i, path in enumerate(paths, 1):
        cube, wl = load_spectral(path)
        if cubes and cube.shape[2] != cubes[0].shape[2]:
            raise ValueError(f"波段数不一致: {item_name(path)} 有 {cube.shape[2]} 个波段，"
                             f"之前的图像有 {cubes[0].shape[2]} 个")
        cubes.append(cube)
        wavelengths = wavelengths or wl
        if progress is not None:
            progress(i, len(paths))
    return cubes, wavelengths


def random_crop(cube, size, rng):
    """随机裁剪 size×size 的图块，图像过小时先镜像填充。"""
    h, w = cube.shape[:2]
    if h < size or w < size:
        cube = np.pad(cube, ((0, max(0, size - h)), (0, max(0, size - w)), (0, 0)), mode="reflect")
        h, w = cube.shape[:2]
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    return cube[y:y + size, x:x + size]


def to_tensor(cube):
    """H×W×B → B×H×W float32 张量。"""
    return torch.from_numpy(np.ascontiguousarray(cube.transpose(2, 0, 1), dtype=np.float32))


class MultispectralDataset(Dataset):
    """多光谱去噪训练集：随机裁剪图块 + 随机翻转 / 旋转 + 在线加噪，生成 (含噪, 干净) 样本对。

    Args:
        cubes: 干净的多光谱图像列表（H×W×B float32）。
        noise_type / noise_params: 噪声类型和参数，参数可写成区间（如 sigma=(5, 75) 即盲去噪训练）。
        patch_size: 图块边长；为 None 时使用整幅图像（此时 batch_size 只能为 1）。
        patches_per_image: 每个 epoch 中每幅图像采样的图块数。
    """

    def __init__(self, cubes, noise_type="gaussian", noise_params=None, patch_size=64,
                 patches_per_image=64, augment=True, seed=None):
        if not cubes:
            raise ValueError("训练图像列表为空")
        self.cubes = cubes
        self.noise_type = noise_type
        self.noise_params = noise_params
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image if patch_size else 1
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.cubes) * self.patches_per_image

    def __getitem__(self, idx):
        clean = self.cubes[idx // self.patches_per_image]
        if self.patch_size:
            clean = random_crop(clean, self.patch_size, self.rng)
        if self.augment:
            if self.rng.random() < 0.5:
                clean = clean[:, ::-1]
            clean = np.rot90(clean, int(self.rng.integers(4)))
        clean = np.ascontiguousarray(clean)
        noisy = apply_noise(clean, self.noise_type, self.noise_params, self.rng)
        return to_tensor(noisy), to_tensor(clean)


def validation_params(noise_type, noise_params):
    """验证用的噪声参数列表：高斯（或混合）噪声的 σ 为区间时，取 EVAL_SIGMAS 中落在区间内的各个值。"""
    p = {**DEFAULT_PARAMS, **(noise_params or {})}
    sigma = p["sigma"]
    if noise_type in ("gaussian", "mixed") and isinstance(sigma, (tuple, list)):
        sigmas = [s for s in EVAL_SIGMAS if sigma[0] <= s <= sigma[1]] or [(sigma[0] + sigma[1]) / 2]
        return [{**p, "sigma": s} for s in sigmas]
    return [p]


def make_validation_set(cubes, noise_type, noise_params, crop=128, crops_per_image=4, seed=0):
    """生成固定的验证样本（裁剪位置和噪声都固定），保证每轮验证结果可比。"""
    rng = np.random.default_rng(seed)
    samples = []
    for cube in cubes:
        for _ in range(crops_per_image):
            clean = np.ascontiguousarray(random_crop(cube, crop, rng))
            for params in validation_params(noise_type, noise_params):
                noisy = apply_noise(clean, noise_type, params, rng)
                samples.append((to_tensor(noisy), to_tensor(clean)))
    return samples
