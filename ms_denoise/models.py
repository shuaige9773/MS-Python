"""深度学习去噪模型及推理。

输入输出通道数等于波段数（CAVE 数据集为 31）。
各层的属性名与原 MS.py 保持一致，原来训练好的 3 通道 .pth 权重仍可直接加载。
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
        # 输出层初始化为 0：网络一开始预测的噪声为 0，即输出 = 输入（恒等映射）。
        # 默认的随机初始化会在训练初期"预测"出很大的假噪声，收敛明显变慢。
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    @property
    def bands(self):
        return self.conv_in.in_channels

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

    @property
    def bands(self):
        return self.encoder[0][0].in_channels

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

# 默认初始学习率（Adam）。MS-ResNet 用 1e-3 时训练不稳定、收敛很慢，实测 3e-4 明显更好。
DEFAULT_LR = {"ms_resnet": 3e-4, "dae_spp": 1e-3}

# 旧版权重文件（只保存了 state_dict）中，用来推断输入波段数的参数名
_INPUT_WEIGHTS = ("conv_in.weight", "encoder.0.0.weight")


def model_title(name):
    return MODEL_REGISTRY[name][0]


def weights_path(name, weights_dir=None):
    return Path(weights_dir or WEIGHTS_DIR) / f"{name}.pth"


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(name, bands=3):
    """创建输入、输出均为 bands 个波段的模型。"""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知的模型: {name}")
    return MODEL_REGISTRY[name][1](in_channels=bands, out_channels=bands)


def save_checkpoint(path, name, model, meta=None):
    """保存权重及元信息（波段数、训练噪声、数据集划分等）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": name, "bands": model.bands, "state_dict": state, "meta": meta or {}}, path)


def read_checkpoint(path, device="cpu"):
    """读取权重文件，返回 (state_dict, bands, meta)。兼容旧版只保存 state_dict 的文件。"""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], int(ckpt["bands"]), dict(ckpt.get("meta") or {})
    for key in _INPUT_WEIGHTS:
        if key in ckpt:
            return ckpt, int(ckpt[key].shape[1]), {}
    raise ValueError(f"无法识别的权重文件: {path}")


def load_model(name, device, weights_dir=None):
    """加载训练好的模型，返回 (model, meta)；权重文件不存在时返回 (None, None)。"""
    path = weights_path(name, weights_dir)
    if not path.exists():
        return None, None
    state, bands, meta = read_checkpoint(path, device)
    model = build_model(name, bands).to(device)
    model.load_state_dict(state)
    model.eval()  # 推理模式：BatchNorm 使用训练时统计的均值和方差
    return model, meta


def cube_to_tensor(cube):
    """H×W×B → 1×B×H×W float32 张量。"""
    arr = np.ascontiguousarray(np.asarray(cube, dtype=np.float32).transpose(2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_cube(tensor):
    """1×B×H×W → H×W×B float32 数组。"""
    arr = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def denoise_with_model(model, cube, device=None):
    """用模型对一幅多光谱图像去噪，输出截断到 [0, 1]。

    自动把图像填充到模型要求的尺寸倍数（DAE-SPP 为 8），推理后再裁剪回原尺寸。
    """
    if cube.shape[2] != model.bands:
        raise ValueError(f"模型按 {model.bands} 个波段训练，当前图像有 {cube.shape[2]} 个波段")
    device = device or next(model.parameters()).device
    h, w = cube.shape[:2]
    multiple = getattr(model, "size_multiple", 1)
    x = cube_to_tensor(cube).to(device)
    pad_h, pad_w = (-h) % multiple, (-w) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    model.eval()
    with torch.no_grad():
        y = model(x).clamp_(0, 1)
    return tensor_to_cube(y[..., :h, :w])
