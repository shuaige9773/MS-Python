"""多光谱图像噪声添加与去噪处理系统。

模块划分：
    io_utils  图像读写（支持中文路径）
    noise     噪声模型（高斯 / 椒盐 / 泊松 / 混合 / 动态模糊）
    denoise   传统去噪方法（均值 / 中值 / 小波阈值）
    models    深度学习模型（MS-ResNet / DAE-SPP）及推理
    metrics   图像质量评估（PSNR / SSIM / MSE / SAM）
    dataset   训练数据集
    train     模型训练（命令行：python -m ms_denoise.train）
    batch     批量处理并导出评估结果
    app       Tkinter 图形界面
"""

__version__ = "1.0.0"
