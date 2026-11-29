训练得到的文件：

- `ms_resnet.pth`、`dae_spp.pth`：模型权重。除参数外还记录了波段数、训练噪声、数据集划分、训练轮数、验证 MPSNR 等信息，可以用 `torch.load(路径, weights_only=True)["meta"]` 查看。
- `ms_resnet_history.csv`、`dae_spp_history.csv`：每轮的训练 loss、验证 MPSNR、学习率、用时，可用于绘制训练曲线。
  （仓库里附带的这两份来自一次中途停止的 CPU 训练，是从训练日志中整理出来的，只有 epoch、loss、验证 MPSNR、用时四列。）
- `split.json`：数据集划分（训练 / 验证 / 测试场景）。

重新训练：`python -m ms_denoise.train --data <CAVE 目录>`，详见项目根目录的 README。
