"""深度学习去噪模型及推理。

注意：各层的属性名与原 MS.py 保持一致，原来训练好的 .pth 权重可以直接加载。
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 权重默认保存在项目根目录的 models/ 下（与运行时的工作目录无关）
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "models"


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 块，用于波段（通道）注意力。"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    """残差块（可选 SE 注意力）。"""

    def __init__(self, channels, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels) if use_se else None

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        return self.relu(out + x)


class MSResNet(nn.Module):
    """多光谱残差网络：残差学习，网络预测噪声，输出 = 输入 - 噪声。"""

    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=5):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_features, 3, padding=1)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_features, use_se=True) for _ in range(num_blocks)]
        )
        self.conv_out = nn.Conv2d(num_features, out_channels, 3, padding=1)

    def forward(self, x):
        noise = self.conv_out(self.res_blocks(self.conv_in(x)))
        return x - noise


class SPPBlock(nn.Module):
    """光谱金字塔池化块：多尺度自适应池化后上采样拼接，再用 1×1 卷积融合。"""

    def __init__(self, in_channels, pool_sizes=(1, 2, 4)):
        super().__init__()
        self.pool_sizes = tuple(pool_sizes)
        self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d(size) for size in self.pool_sizes])
        self.conv = nn.Conv2d(in_channels * len(self.pool_sizes), in_channels, 1)

    def forward(self, x):
        features = [
            F.interpolate(pool(x), size=x.shape[2:], mode="bilinear", align_corners=False)
            for pool in self.pools
        ]
        return self.conv(torch.cat(features, dim=1))


class DAE_SPP(nn.Module):
    """基于 U-Net 结构、瓶颈处带 SPP 的去噪自编码器。

    编码器有 len(features)-1 次 2 倍下采样，因此输入尺寸需为 2^(len(features)-1) 的倍数，
    推理时由 denoise_with_model 自动填充。
    """

    def __init__(self, in_channels=3, out_channels=3, features=(64, 128, 256, 512)):
        super().__init__()
        features = list(features)
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.encoder.append(self._block(in_channels, feature))
            in_channels = feature

        self.spp = SPPBlock(features[-1])

        for feature in reversed(features[:-1]):
            self.decoder.append(nn.ConvTranspose2d(in_channels, feature, kernel_size=2, stride=2))
            self.decoder.append(self._block(feature * 2, feature))
            in_channels = feature

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    @staticmethod
    def _block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @property
    def size_multiple(self):
        return 2 ** (len(self.encoder) - 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.encoder):
            x = down(x)
            skips.append(x)
            if i < len(self.encoder) - 1:
                x = self.pool(x)

        x = self.spp(x)

        skips = skips[:-1][::-1]
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            x = torch.cat((skips[idx // 2], x), dim=1)
            x = self.decoder[idx + 1](x)

        return self.final_conv(x)


MODEL_REGISTRY = {
    "ms_resnet": ("MS-ResNet", MSResNet),
    "dae_spp": ("DAE-SPP", DAE_SPP),
}


def model_title(name):
    return MODEL_REGISTRY[name][0]


def weights_path(name, weights_dir=None):
    return Path(weights_dir or WEIGHTS_DIR) / f"{name}.pth"


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(name):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知的模型: {name}")
    return MODEL_REGISTRY[name][1]()


def load_model(name, device, weights_dir=None):
    """创建模型并加载权重。返回 (model, trained)，trained 表示是否找到了训练好的权重。"""
    model = build_model(name).to(device)
    path = weights_path(name, weights_dir)
    trained = path.exists()
    if trained:
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    model.eval()  # 无论是否有权重都切到推理模式，避免 BatchNorm 使用单张图的统计量
    return model, trained


def image_to_tensor(img):
    """H×W×C uint8 → 1×C×H×W float32，范围 [0, 1]。"""
    arr = np.ascontiguousarray(img.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().unsqueeze(0) / 255.0


def tensor_to_image(tensor):
    """1×C×H×W → H×W×C uint8。"""
    arr = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)


def denoise_with_model(model, img, device=None):
    """用模型对单张 uint8 图像去噪，自动填充到模型要求的尺寸倍数后再裁剪回原尺寸。"""
    device = device or next(model.parameters()).device
    h, w = img.shape[:2]
    multiple = getattr(model, "size_multiple", 1)
    x = image_to_tensor(img).to(device)
    pad_h, pad_w = (-h) % multiple, (-w) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    model.eval()
    with torch.no_grad():
        y = model(x)
    return tensor_to_image(y[..., :h, :w])
