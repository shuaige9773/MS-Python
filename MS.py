"""多光谱图像加噪/去噪工具 —— 程序入口。

模块划分：
- models.py     深度学习网络 (MSResNet / DAE_SPP)
- dataset.py    训练数据集
- processing.py 加噪 / 传统去噪 / 质量评估纯函数
- app.py        Tkinter GUI
"""

import tkinter as tk

from app import ImageDenoisingApp


def main():
    root = tk.Tk()
    ImageDenoisingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
