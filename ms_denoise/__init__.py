"""多光谱图像噪声添加与去噪处理系统。

图像在程序内部统一表示为 float32 数组（H×W×B，B 为波段数，取值 [0, 1]）。

模块划分：
    io_utils  多光谱数据读写（波段文件夹 / 多波段 TIFF / npy / mat / 普通图像）
    noise     噪声模型（高斯 / 椒盐 / 泊松 / 混合 / 动态模糊）
    denoise   传统去噪方法（均值 / 中值 / 小波阈值，逐波段处理）
    models    深度学习模型（MS-ResNet / DAE-SPP）、权重读写及推理
    metrics   图像质量评估（MPSNR / MSSIM / MSE / SAM）
    dataset   数据集划分、训练样本生成
    train     模型训练（命令行：python -m ms_denoise.train）
    evaluate  测试集评估（命令行：python -m ms_denoise.evaluate）
    batch     批量处理并导出评估结果
    visual    伪彩色合成、光谱曲线、对比图
    app       Tkinter 图形界面
"""

__version__ = "2.0.0"
