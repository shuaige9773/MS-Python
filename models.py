"""深度学习去噪模型定义。"""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation块，用于波段注意力"""

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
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
    """残差块"""

    def __init__(self, channels, use_se=True):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels) if use_se else None

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.se:
            out = self.se(out)
        out += residual
        return self.relu(out)


class MSResNet(nn.Module):
    """多光谱残差网络"""

    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=5):
        super(MSResNet, self).__init__()
        self.conv_in = nn.Conv2d(in_channels, num_features, 3, padding=1)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_features, use_se=True) for _ in range(num_blocks)]
        )
        self.conv_out = nn.Conv2d(num_features, out_channels, 3, padding=1)

    def forward(self, x):
        # 残差学习：预测噪声后返回去噪图像
        out = self.conv_in(x)
        out = self.res_blocks(out)
        noise = self.conv_out(out)
        return x - noise


class SPPBlock(nn.Module):
    """光谱金字塔池化块"""

    def __init__(self, in_channels, pool_sizes=(1, 2, 4)):
        super(SPPBlock, self).__init__()
        self.pool_sizes = pool_sizes
        self.pools = nn.ModuleList(
            [nn.AdaptiveAvgPool2d(size) for size in pool_sizes]
        )
        out_channels = in_channels * len(pool_sizes)
        self.conv = nn.Conv2d(out_channels, in_channels, 1)

    def forward(self, x):
        features = []
        for pool in self.pools:
            pooled = pool(x)
            upsampled = nn.functional.interpolate(
                pooled, size=x.shape[2:], mode="bilinear", align_corners=False
            )
            features.append(upsampled)
        out = torch.cat(features, dim=1)
        return self.conv(out)


class DAE_SPP(nn.Module):
    """基于U-Net的去噪自编码器 with SPP"""

    def __init__(self, in_channels=3, out_channels=3, features=(64, 128, 256, 512)):
        super(DAE_SPP, self).__init__()
        features = list(features)
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.encoder.append(self._block(in_channels, feature))
            in_channels = feature

        self.spp = SPPBlock(features[-1])

        for feature in reversed(features[:-1]):
            self.decoder.append(
                nn.ConvTranspose2d(in_channels, feature, kernel_size=2, stride=2)
            )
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

    def forward(self, x):
        skip_connections = []

        for i, down in enumerate(self.encoder):
            x = down(x)
            skip_connections.append(x)
            if i < len(self.encoder) - 1:
                x = self.pool(x)

        x = self.spp(x)

        skip_connections = skip_connections[:-1][::-1]

        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            if idx // 2 < len(skip_connections):
                skip_connection = skip_connections[idx // 2]
                x = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx + 1](x)

        return self.final_conv(x)
