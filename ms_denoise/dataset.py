"""训练数据集：从干净图像中随机裁剪图块，在线添加噪声，生成 (含噪, 干净) 样本对。"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .noise import apply_noise


def noise_params_from_level(noise_type, noise_level):
    """把单个噪声强度数值映射为各类噪声的参数（与原 MS.py 的约定一致）。

    gaussian: σ = level；salt_pepper: 密度 = level / 100；poisson: λ = level；
    mixed: σ = level，椒盐密度 0.05。
    """
    if noise_type == "gaussian":
        return {"sigma": noise_level}
    if noise_type == "salt_pepper":
        return {"density": noise_level / 100.0}
    if noise_type == "poisson":
        return {"lam": noise_level}
    if noise_type == "mixed":
        return {"sigma": noise_level, "density": 0.05}
    raise ValueError(f"训练不支持的噪声类型: {noise_type}")


class MultispectralDataset(Dataset):
    """多光谱图像去噪数据集。

    Args:
        clean_images: 干净图像列表（H×W×C uint8）。
        noise_type: gaussian / salt_pepper / poisson / mixed。
        noise_level: 噪声强度，含义见 noise_params_from_level。
        noise_params: 直接指定噪声参数（见 noise.DEFAULT_PARAMS），给出时忽略 noise_level。
        patch_size: 随机裁剪的图块边长；为 None 时使用整张图像（此时 batch_size 只能为 1）。
        patches_per_image: 每个 epoch 中每张图像采样的图块数。
        augment: 是否做随机翻转 / 旋转增强。
    """

    def __init__(self, clean_images, noise_type="gaussian", noise_level=25, noise_params=None,
                 patch_size=64, patches_per_image=16, augment=True):
        if not clean_images:
            raise ValueError("训练图像列表为空")
        self.clean_images = clean_images
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.noise_params = noise_params or noise_params_from_level(noise_type, noise_level)
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image if patch_size else 1
        self.augment = augment

    def __len__(self):
        return len(self.clean_images) * self.patches_per_image

    def _random_patch(self, img):
        p = self.patch_size
        h, w = img.shape[:2]
        if h < p or w < p:
            img = cv2.copyMakeBorder(img, 0, max(0, p - h), 0, max(0, p - w), cv2.BORDER_REFLECT)
            h, w = img.shape[:2]
        y = np.random.randint(0, h - p + 1)
        x = np.random.randint(0, w - p + 1)
        return img[y:y + p, x:x + p]

    def __getitem__(self, idx):
        clean = self.clean_images[idx // self.patches_per_image]
        if self.patch_size:
            clean = self._random_patch(clean)
        if self.augment:
            if np.random.rand() < 0.5:
                clean = clean[:, ::-1]
            clean = np.rot90(clean, np.random.randint(4))
        clean = np.ascontiguousarray(clean)
        noisy = apply_noise(clean, self.noise_type, self.noise_params)

        clean_t = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float() / 255.0
        noisy_t = torch.from_numpy(noisy.transpose(2, 0, 1).copy()).float() / 255.0
        return noisy_t, clean_t
