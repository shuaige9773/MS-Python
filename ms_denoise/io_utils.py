"""图像读写工具。

cv2.imread / cv2.imwrite 在 Windows 上无法处理中文路径，
这里改用 np.fromfile + cv2.imdecode / cv2.imencode + tofile。
"""

import os

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def imread(path):
    """读取图像为 3 通道 BGR uint8 数组，失败时返回 None。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img):
    """保存图像，扩展名决定格式（缺省为 .png）。"""
    ext = os.path.splitext(path)[1].lower()
    if not ext:
        ext = ".png"
        path += ext
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"无法编码图像为 {ext} 格式")
    buf.tofile(path)
    return path


def list_images(folder):
    """列出文件夹中的所有图像文件（按文件名排序）。"""
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTS)
    )
