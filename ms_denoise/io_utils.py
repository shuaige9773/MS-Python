"""多光谱数据读写。

程序内部统一使用 float32 数组表示一幅多光谱图像：形状 H×W×B（B 为波段数），取值归一化到 [0, 1]。

支持的输入：
    - 波段文件夹：每个波段一张灰度图，文件名以波段序号结尾，
      如 CAVE 数据集的 balloons_ms_01.png ~ balloons_ms_31.png（400~700nm，步长 10nm）
    - 多波段 TIFF（.tif/.tiff）、NumPy 数组（.npy）、MATLAB 文件（.mat）
    - 普通图像（.png/.jpg/.bmp）：按 3 个波段处理，波段顺序为 B、G、R（即波长递增）
"""

import os
import re

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
SPECTRAL_EXTS = (".tif", ".tiff", ".npy", ".mat")
ALL_EXTS = IMAGE_EXTS + SPECTRAL_EXTS

_BAND_NUMBER = re.compile(r"(\d+)$")
_CAVE_BAND = re.compile(r"_ms_\d+$", re.IGNORECASE)


# ----------------------------- 读取 -----------------------------

def _read_image_raw(path):
    """读取图像文件的原始数据（保留位深和通道数），支持中文路径。失败返回 None。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def _normalize(arr):
    """整数类型按位深最大值归一化；浮点数据最大值超过 1 时按最大值归一化。"""
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / np.float32(np.iinfo(arr.dtype).max)
    arr = arr.astype(np.float32)
    peak = float(np.nanmax(arr)) if arr.size else 0.0
    if peak > 1.0:
        arr /= peak
    return np.nan_to_num(arr)


def _to_hwb(arr):
    """把 2 维或 3 维数组整理成 H×W×B；波段维取尺寸最小的那一维。"""
    if arr.ndim == 2:
        return arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"不支持的数据维度: {arr.shape}")
    band_axis = int(np.argmin(arr.shape))
    if arr.shape[band_axis] == arr.shape[2]:
        band_axis = 2  # 尺寸相同时优先认为最后一维是波段
    return np.moveaxis(arr, band_axis, 2)


def _band_files(folder):
    """返回文件夹中按波段序号排序的波段图像；没有时若只有一个子文件夹则进入查找（CAVE 的目录是嵌套的）。"""
    entries = sorted(os.listdir(folder))
    files = []
    for name in entries:
        stem, ext = os.path.splitext(name)
        if ext.lower() in IMAGE_EXTS and "rgb" not in stem.lower():
            match = _BAND_NUMBER.search(stem)
            if match:
                files.append((int(match.group(1)), os.path.join(folder, name)))
    if files:
        return [path for _, path in sorted(files)]
    subdirs = [os.path.join(folder, e) for e in entries if os.path.isdir(os.path.join(folder, e))]
    if len(subdirs) == 1:
        return _band_files(subdirs[0])
    return []


def is_band_folder(path):
    return os.path.isdir(path) and bool(_band_files(path))


def load_band_folder(folder):
    """读取波段文件夹，返回 (cube, wavelengths)。"""
    files = _band_files(folder)
    if not files:
        raise ValueError(f"文件夹中没有找到波段图像（文件名需以波段序号结尾）: {folder}")
    bands = []
    for path in files:
        img = _read_image_raw(path)
        if img is None:
            raise ValueError(f"无法读取波段图像: {path}")
        if img.ndim == 3:
            img = img[:, :, 0]  # 灰度数据存成了 RGB/RGBA（如 CAVE 的 watercolors 场景）
        bands.append(_normalize(img))
    if len({b.shape for b in bands}) != 1:
        raise ValueError(f"各波段图像尺寸不一致: {folder}")
    cube = np.ascontiguousarray(np.stack(bands, axis=2))

    wavelengths = None
    stems = [os.path.splitext(os.path.basename(p))[0] for p in files]
    if len(files) == 31 and all(_CAVE_BAND.search(s) for s in stems):
        wavelengths = [400.0 + 10.0 * i for i in range(31)]  # CAVE：400~700nm，步长 10nm
    return cube, wavelengths


def _load_mat(path):
    try:
        from scipy.io import loadmat
        data = loadmat(path)
        arrays = [v for k, v in data.items() if not k.startswith("__")]
        transpose = False
    except NotImplementedError:  # MATLAB v7.3 格式（HDF5），如 ICVL 数据集
        try:
            import h5py
        except ImportError as e:
            raise ImportError("读取 MATLAB v7.3 格式需要安装 h5py：pip install h5py") from e
        with h5py.File(path, "r") as f:
            arrays = [np.array(v) for v in f.values() if isinstance(v, h5py.Dataset)]
        transpose = True  # HDF5 中的维度顺序与 MATLAB 相反
    arrays = [a for a in arrays if isinstance(a, np.ndarray) and a.ndim in (2, 3)
              and np.issubdtype(a.dtype, np.number)]
    if not arrays:
        raise ValueError(f"MAT 文件中没有找到图像数组: {path}")
    arr = max(arrays, key=lambda a: a.size)
    return arr.T if transpose else arr


def load_spectral(path):
    """读取一幅多光谱图像，返回 (cube, wavelengths)。wavelengths 未知时为 None。"""
    if os.path.isdir(path):
        return load_band_folder(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        img = _read_image_raw(path)
        if img is None:
            raise ValueError(f"无法读取图像文件: {path}")
        if img.ndim == 2:
            img = img[:, :, None]
        elif img.shape[2] == 4:
            img = img[:, :, :3]  # 去掉透明通道
        return np.ascontiguousarray(_normalize(img)), None
    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(path)
    elif ext == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif ext == ".mat":
        arr = _load_mat(path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")
    return np.ascontiguousarray(_normalize(_to_hwb(np.squeeze(arr)))), None


def find_spectral_items(root):
    """列出数据集文件夹中的所有图像：波段子文件夹（如 CAVE 的每个场景）及可读取的文件。"""
    items = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            if _band_files(path):
                items.append(path)
        elif name.lower().endswith(ALL_EXTS):
            items.append(path)
    return items


def item_name(path):
    """数据项的名称（文件名去掉扩展名，或文件夹名）。"""
    return os.path.splitext(os.path.basename(os.path.normpath(path)))[0]


# ----------------------------- 保存 -----------------------------

def save_spectral(path, cube, wavelengths=None):
    """保存多光谱图像。

    .tif/.tiff：16 位多波段 TIFF（波段 × 高 × 宽）；.npy：float32 原始数据；
    .png/.jpg/.bmp：保存为 8 位伪彩色预览图（3 波段图像即原图）。
    扩展名缺省时按 .tif 保存。返回实际保存的路径。
    """
    ext = os.path.splitext(path)[1].lower()
    if not ext:
        ext = ".tif"
        path += ext
    data = np.clip(cube, 0, 1)
    if ext in (".tif", ".tiff"):
        import tifffile
        tifffile.imwrite(path, np.round(data * 65535).astype(np.uint16).transpose(2, 0, 1),
                         photometric="minisblack")
    elif ext == ".npy":
        np.save(path, data.astype(np.float32))
    elif ext in IMAGE_EXTS:
        from .visual import render_rgb
        write_image(path, cv2.cvtColor(render_rgb(cube, wavelengths), cv2.COLOR_RGB2BGR))
    else:
        raise ValueError(f"不支持的保存格式: {ext}")
    return path


def write_image(path, img_bgr_u8):
    """保存 8 位图像，支持中文路径。"""
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, img_bgr_u8)
    if not ok:
        raise IOError(f"无法编码图像为 {ext} 格式")
    buf.tofile(path)
    return path
