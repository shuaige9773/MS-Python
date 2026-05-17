# MS-Python 多光谱图像去噪工具

一个基于 Tkinter 的图形化工具，用于在图像上添加多种噪声并使用传统方法或深度学习模型进行去噪，并提供 PSNR / SSIM / MSE / SAM 质量评估。

## 功能

- **加噪**：高斯、椒盐、泊松、混合、运动模糊
- **传统去噪**：均值滤波、中值滤波、小波阈值去噪（VisuShrink）
- **深度学习去噪**：MS-ResNet（残差 + SE 注意力）、DAE-SPP（U-Net + 光谱金字塔池化）
- **训练**：在本地干净图像目录上训练上述两个模型
- **批量处理**：对整个目录加噪并去噪
- **质量评估**：PSNR、SSIM、MSE、SAM

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python MS.py
```

> 注意：这是一个桌面 GUI 程序，需要带显示环境运行。

## 模型权重

- 预训练权重应放在 `models/` 目录：`models/ms_resnet.pth`、`models/dae_spp.pth`
- 仓库不跟踪 `.pth` 文件（见 `.gitignore`）
- 没有权重时深度学习按钮会被禁用，需先用「训练模型」按钮训练并自动保存权重

## 项目结构

| 文件 | 说明 |
| --- | --- |
| `MS.py` | 程序入口 |
| `app.py` | Tkinter GUI（`ImageDenoisingApp`） |
| `models.py` | 深度学习网络定义 |
| `dataset.py` | 训练数据集 |
| `processing.py` | 加噪 / 传统去噪 / 质量评估纯函数 |
