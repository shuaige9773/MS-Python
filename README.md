# 多光谱图像噪声添加与去噪处理系统

一个面向多光谱图像的加噪和去噪实验平台。它在公开的 **CAVE 多光谱数据集**（31 个波段，400–700nm）上训练和评估两个深度学习去噪模型 **MS-ResNet** 和 **DAE-SPP**，并与均值滤波、中值滤波、小波阈值去噪三种传统方法对比。

- **图形界面**：加载多光谱数据，添加 5 种噪声，用 5 种方法去噪；可以按伪彩色或单个波段显示，点击像素查看它的光谱曲线，结果用 MPSNR、MSSIM、MSE、SAM 四个指标评估。
- **命令行**：在数据集上训练模型，在固定的测试集上批量评估，输出论文可以直接使用的结果表格和对比图。

## 功能

| 模块 | 内容 |
| --- | --- |
| 数据读取 | 波段文件夹（CAVE 格式）、多波段 TIFF、`.npy`、`.mat`，以及普通 RGB 图像（当作 3 个波段处理） |
| 噪声模型 | 高斯噪声、椒盐噪声（各波段独立添加）、泊松噪声、混合噪声（高斯 + 椒盐）、动态模糊 |
| 传统去噪 | 均值滤波、中值滤波、小波阈值去噪（VisuShrink 通用阈值），均逐波段处理 |
| 深度学习去噪 | **MS-ResNet**：残差学习（预测噪声）+ SE 通道注意力；**DAE-SPP**：U-Net 结构的去噪自编码器，瓶颈处使用金字塔池化（SPP） |
| 质量评估 | MPSNR、MSSIM（逐波段计算后取平均）、MSE、SAM（光谱角） |
| 显示 | 伪彩色合成（650/550/450nm 附近的波段）、单波段显示、点击像素查看光谱曲线、所有方法同屏对比 |
| 实验 | 按场景划分训练 / 验证 / 测试集，盲高斯去噪训练，测试集上多噪声强度评估并导出 CSV、Markdown 表格和对比图 |

## 目录结构

```
MS-Python/
├── main.py                 # 图形界面入口
├── ms_denoise/
│   ├── app.py              # 图形界面
│   ├── io_utils.py         # 多光谱数据读写
│   ├── noise.py            # 噪声模型
│   ├── denoise.py          # 传统去噪方法
│   ├── models.py           # MS-ResNet / DAE-SPP 模型定义、权重读写、推理
│   ├── metrics.py          # 评估指标
│   ├── dataset.py          # 数据集划分、训练样本生成
│   ├── train.py            # 模型训练（命令行）
│   ├── evaluate.py         # 测试集评估（命令行）
│   ├── batch.py            # 批量处理
│   └── visual.py           # 伪彩色合成、光谱曲线、对比图
├── models/                 # 训练好的权重、训练曲线、数据集划分
├── results/                # 测试集评估结果（表格和对比图）
├── tests/                  # 单元测试
└── requirements.txt
```

## 安装

需要 Python 3.9 及以上。

```bash
pip install -r requirements.txt
```

- 有 NVIDIA 显卡时，可以按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装 CUDA 版 torch，程序会自动使用 GPU。
- 在 Linux 上还需要安装 Tkinter（例如 `sudo apt install python3-tk`）和中文字体（例如 `sudo apt install fonts-wqy-microhei`）。

## 数据集：CAVE

[CAVE 多光谱图像数据库](https://cave.cs.columbia.edu/repository/Multispectral)（哥伦比亚大学）共 32 个场景。每个场景 512×512 像素，覆盖 400–700nm，每 10nm 一个波段，共 31 个；每个波段存为一张 16 位灰度 PNG。

1. 下载完整数据包 [complete_ms_data.zip](https://cave.cs.columbia.edu/old/databases/multispectral/zip/complete_ms_data.zip)，约 400MB。
2. 解压到任意目录，例如 `D:\data\CAVE`。解压后的目录结构为 `CAVE/balloons_ms/balloons_ms/balloons_ms_01.png …`，程序可以直接读取。

注意：`watercolors_ms` 场景的波段图存成了 8 位 RGBA 格式，程序会自动处理。

**数据集划分**：按场景划分，随机种子固定为 0，即训练 20 个、验证 2 个、测试 10 个场景。划分结果记录在 `models/split.json` 中，训练和评估都使用这份划分：

- 验证集：flowers、oil_painting
- 测试集：balloons、chart_and_stuffed_toy、cloth、face、fake_and_real_lemon_slices、fake_and_real_sushi、hairs、jelly_beans、real_and_fake_peppers、superballs

## 使用图形界面

```bash
python main.py
```

1. 点击「加载波段文件夹」，选择一个场景文件夹（例如 `CAVE/balloons_ms`）。也可以用「加载图像文件」打开多波段 TIFF、`.npy`、`.mat` 或普通图片。
2. 选择噪声类型和参数，点击「添加噪声」。
3. 点击任意一种去噪方法。左侧面板会显示该方法的评估指标，右下角显示当前像素的光谱曲线（原始、含噪、去噪三条）。
4. 点击图像上的任意位置可以换一个像素查看光谱曲线；在「显示设置」中可以切换为单波段显示。
5. 「比较所有方法」会在新窗口中并排显示所有方法的结果、指标和光谱曲线。
6. 「保存结果」支持 16 位多波段 TIFF、`.npy` 和伪彩色 PNG。

快捷键：`Ctrl+O` 打开文件，`Ctrl+S` 保存结果，`Ctrl+Q` 退出。

深度学习模型只能处理与训练数据波段数相同的图像。`models/` 里的权重是用 CAVE 训练的 31 波段模型，因此对普通 RGB 图片会提示波段数不符。

## 训练

```bash
# 两个模型各训练 100 轮：盲高斯去噪，σ 在 [5, 75] 内随机（0~255 尺度）
python -m ms_denoise.train --data D:\data\CAVE --model all --epochs 100

# 限制每个模型的训练时间（分钟），适合在 CPU 上跑
python -m ms_denoise.train --data D:\data\CAVE --model dae_spp --time-limit 60

# 查看全部参数（噪声类型、σ 范围、图块大小、学习率、数据集划分等）
python -m ms_denoise.train -h
```

训练细节：

- 每轮从每个训练场景随机裁剪 64 个 64×64 的图块，并做随机翻转和旋转，然后在线添加噪声。
- 损失函数为 MSE，优化器为 Adam，学习率从 1e-3 按余弦退火降到 1e-5。
- 每轮结束后在固定的验证样本上计算 MPSNR（2 个验证场景 × 4 个裁剪 × σ=10/30/50/70），保留 MPSNR 最高的那一轮权重。

训练结果保存在 `models/` 目录：

- `<模型名>.pth`：权重，同时记录了波段数、训练噪声、数据集划分、训练轮数等信息；
- `<模型名>_history.csv`：训练曲线，可以用来画论文中的 loss / PSNR 曲线；
- `split.json`：数据集划分。

在界面中点击「训练模型」也可以训练，这时使用界面上当前的噪声设置。

## 评估（论文实验）

```bash
python -m ms_denoise.evaluate --data D:\data\CAVE --sigmas 10 30 50 70
```

评估在 10 个测试场景上进行，对每个 σ 用固定随机种子生成噪声，所有方法处理的是同一份含噪图像。结果输出到 `results/`：

| 文件 | 内容 |
| --- | --- |
| `eval_summary.md` | 结果表格（每个 σ 下 PSNR 最高的方法加粗），可以直接放进论文 |
| `eval_summary.csv` | 每个 σ、每种方法的平均指标和平均耗时 |
| `eval_detail.csv` | 每个 σ、每个场景、每种方法的指标 |
| `fig_sigma<σ>.png` | balloons 场景的伪彩色对比图和光谱曲线 |

## 实验结果

（训练完成后填写）

## 评估指标

| 指标 | 定义 | 说明 |
| --- | --- | --- |
| MPSNR | 逐波段计算 PSNR = 10·log10(1 / MSE_b)，再取平均 | 越高越好，单位 dB |
| MSSIM | 逐波段计算 SSIM（11×11 高斯窗，σ=1.5），再取平均 | 越接近 1 越好 |
| MSE | 所有像素、所有波段误差平方的均值（数据范围 [0, 1]） | 越低越好 |
| SAM | 每个像素的光谱向量夹角 arccos(⟨x,y⟩ / (‖x‖‖y‖)) 的平均值 | 越低越好，单位为弧度 |

## 数据约定

- 程序内部用 float32 数组 H×W×B 表示图像，取值归一化到 [0, 1]：16 位数据除以 65535，8 位数据除以 255。
- 高斯噪声的 σ 按 0–255 尺度给出（与文献一致），实际叠加的标准差为 σ/255。叠加后**不截断**，含噪图像的 PSNR 与理论值 20·log10(255/σ) 一致。
- 各去噪方法的输出截断到 [0, 1]。

## 测试

```bash
python -m pytest tests
```
