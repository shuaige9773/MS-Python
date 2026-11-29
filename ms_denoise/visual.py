"""显示相关：伪彩色合成、单波段显示、光谱曲线和对比图。界面和实验脚本共用。"""

import platform

import matplotlib
import numpy as np

# 伪彩色合成默认使用的波长（nm），对应红、绿、蓝
RGB_WAVELENGTHS = (650.0, 550.0, 450.0)


def setup_chinese_font():
    """根据操作系统设置 matplotlib 的中文字体。"""
    system = platform.system()
    if system == "Windows":
        fonts = ["Microsoft YaHei", "SimHei"]
    elif system == "Darwin":
        fonts = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    else:
        fonts = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "Noto Sans SC"]
    matplotlib.rcParams["font.sans-serif"] = fonts + ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def default_rgb_bands(n_bands, wavelengths=None):
    """伪彩色合成使用的 (R, G, B) 波段下标。

    有波长信息时取最接近 650/550/450nm 的波段（CAVE 为第 26、16、6 波段）；
    否则按波段位置取 80%、50%、20% 处（3 波段图像即 R、G、B）。
    """
    if n_bands < 3:
        return (0, 0, 0)
    if wavelengths is not None and len(wavelengths) == n_bands:
        wl = np.asarray(wavelengths, dtype=float)
        return tuple(int(np.argmin(np.abs(wl - target))) for target in RGB_WAVELENGTHS)
    return tuple(int(round(f * (n_bands - 1))) for f in (0.8, 0.5, 0.2))


def display_gain(cube, wavelengths=None):
    """显示增益：把原图伪彩色合成的 99.5% 分位数拉伸到 1，使较暗的多光谱数据也能看清。
    同一组图像（原图 / 含噪 / 去噪）应使用同一个增益，保证亮度可比。"""
    sample = cube[::4, ::4, list(set(default_rgb_bands(cube.shape[2], wavelengths)))]
    peak = float(np.percentile(sample, 99.5)) if sample.size else 1.0
    return float(np.clip(1.0 / max(peak, 1e-3), 1.0, 8.0))


def render_rgb(cube, wavelengths=None, gain=1.0, bands=None):
    """伪彩色合成，返回 H×W×3 的 RGB uint8 图像。"""
    r, g, b = bands if bands is not None else default_rgb_bands(cube.shape[2], wavelengths)
    rgb = cube[:, :, [r, g, b]] * gain
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_band(cube, band, gain=1.0):
    """单波段灰度图，返回 H×W 的 uint8 图像。"""
    return (np.clip(cube[:, :, band] * gain, 0, 1) * 255 + 0.5).astype(np.uint8)


def band_label(index, wavelengths=None):
    if wavelengths is not None:
        return f"第 {index + 1} 波段 ({wavelengths[index]:.0f}nm)"
    return f"第 {index + 1} 波段"


def spectral_axis(n_bands, wavelengths=None):
    """光谱曲线的横坐标和标签。"""
    if wavelengths is not None and len(wavelengths) == n_bands:
        return np.asarray(wavelengths), "波长 (nm)"
    return np.arange(1, n_bands + 1), "波段序号"


def spectral_angle(a, b):
    """两条光谱曲线的夹角（弧度）。"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b) / denom, -1.0, 1.0)))


def plot_spectra(ax, curves, wavelengths=None, title=None, legend_outside=False):
    """在 ax 上画多条光谱曲线。curves 为 [(标签, 一维数组, 线型参数 dict)]。"""
    ax.clear()
    n = len(curves[0][1])
    x, xlabel = spectral_axis(n, wavelengths)
    for label, values, style in curves:
        ax.plot(x, values, label=label, **style)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("归一化强度")
    ax.grid(alpha=0.3)
    if legend_outside:  # 曲线较多时图例放在坐标轴右侧，避免遮挡
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    else:
        ax.legend(fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)


def comparison_figure(fig, items, wavelengths=None, gain=1.0, pixel=None, cols=3):
    """画方法对比图：每种结果一幅伪彩色图（标题带指标），最后一格画指定像素的光谱曲线。

    items: [(标题, cube, 指标 dict 或 None)]，第一项应为原图。pixel: (行, 列)。
    """
    n = len(items) + (1 if pixel is not None else 0)
    rows = int(np.ceil(n / cols))
    for i, (title, cube, m) in enumerate(items):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(render_rgb(cube, wavelengths, gain))
        ax.axis("off")
        if m is not None:
            title = f"{title}\nPSNR {m['psnr']:.2f} dB  SSIM {m['ssim']:.4f}\nSAM {m['sam']:.4f} rad"
        ax.set_title(title, fontsize=9)
        if pixel is not None:
            ax.plot(pixel[1], pixel[0], marker="+", color="yellow", markersize=10, mew=2)
    if pixel is not None:
        r, c = pixel
        ax = fig.add_subplot(rows, cols, n)
        curves = []
        for i, (title, cube, _) in enumerate(items):
            style = {"color": "black", "lw": 2} if i == 0 else {"lw": 1}
            if title == "含噪图像":
                style = {"color": "gray", "lw": 1, "alpha": 0.6}
            curves.append((title.split("(")[0], cube[r, c, :], style))
        plot_spectra(ax, curves, wavelengths, f"像素 (行{r}, 列{c}) 的光谱曲线", legend_outside=True)
    return fig
