"""训练用多光谱图像数据集。"""

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class MultispectralDataset(Dataset):
    """多光谱图像数据集：在线给干净图像加噪生成 (noisy, clean) 对。"""

    def __init__(self, clean_images, noise_type="gaussian", noise_level=25):
        self.clean_images = clean_images
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.transform = transforms.Compose([transforms.ToTensor()])

    def __len__(self):
        return len(self.clean_images)

    def __getitem__(self, idx):
        clean_img = self.clean_images[idx]

        if self.noise_type == "gaussian":
            noise = np.random.normal(
                0, self.noise_level, clean_img.shape
            ).astype(np.float32)
            noisy_img = np.clip(clean_img.astype(np.float32) + noise, 0, 255)
        elif self.noise_type == "salt_pepper":
            noisy_img = clean_img.copy()
            density = self.noise_level / 100.0
            h, w, c = noisy_img.shape
            salt_mask = np.random.random((h, w)) < density / 2
            pepper_mask = np.random.random((h, w)) < density / 2
            for i in range(c):
                noisy_img[salt_mask, i] = 255
                noisy_img[pepper_mask, i] = 0
        else:
            noisy_img = clean_img.copy()

        clean_tensor = torch.from_numpy(
            clean_img.transpose(2, 0, 1)
        ).float() / 255.0
        noisy_tensor = torch.from_numpy(
            noisy_img.transpose(2, 0, 1)
        ).float() / 255.0

        return noisy_tensor, clean_tensor
