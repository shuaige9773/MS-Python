"""核心算法测试：python -m pytest tests"""

import csv
import json
import os

import cv2
import numpy as np
import pytest
import torch

from ms_denoise import denoise, metrics, noise
from ms_denoise.batch import batch_process
from ms_denoise.dataset import (MultispectralDataset, make_validation_set, split_items,
                                validation_params)
from ms_denoise.evaluate import run_evaluation
from ms_denoise.io_utils import find_spectral_items, load_spectral, save_spectral, write_image
from ms_denoise.models import (MODEL_REGISTRY, build_model, denoise_with_model, load_model,
                               read_checkpoint, save_checkpoint, weights_path)
from ms_denoise.train import prepare_training, train_model
from ms_denoise.visual import default_rgb_bands, render_rgb


def smooth_cube(h=64, w=80, bands=8, seed=0):
    """平滑、波段间相关的测试图（由 3 个低频图案按不同比例混合成各波段，类似真实多光谱数据）。"""
    y, x = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(seed)
    base = np.stack([0.5 + 0.35 * np.sin(x / (8 + 4 * k) + rng.random() * 3) * np.cos(y / (10 + 3 * k))
                     for k in range(3)], axis=2)
    weights = rng.random((3, bands)) + 0.1
    return (base @ (weights / weights.sum(0))).astype(np.float32)


@pytest.fixture
def cube():
    return smooth_cube()


DENOISE_PARAMS = {"mean_size": 5, "median_size": 5, "wavelet_base": "db4",
                  "wavelet_level": 3, "wavelet_mode": "soft"}


# ---------------- 噪声 ----------------

@pytest.mark.parametrize("noise_type", list(noise.NOISE_TYPES))
def test_noise_keeps_shape_and_input(cube, noise_type):
    before = cube.copy()
    out = noise.apply_noise(cube, noise_type, rng=np.random.default_rng(0))
    assert out.shape == cube.shape and out.dtype == np.float32
    assert not np.allclose(out, cube)
    np.testing.assert_array_equal(cube, before)  # 不修改输入


def test_gaussian_noise_level_and_not_clipped():
    flat = np.full((128, 128, 4), 0.02, np.float32)
    out = noise.add_gaussian_noise(flat, 25, np.random.default_rng(0))
    assert np.std(out - flat) == pytest.approx(25 / 255, rel=0.02)
    assert out.min() < 0  # 加性噪声不截断


def test_salt_pepper_density_per_band():
    flat = np.full((200, 200, 4), 0.5, np.float32)
    out = noise.add_salt_pepper_noise(flat, 0.2, np.random.default_rng(0))
    changed = out != 0.5
    assert abs(changed.mean() - 0.2) < 0.01
    assert not np.array_equal(changed[:, :, 0], changed[:, :, 1])  # 各波段独立


def test_noise_reproducible_and_range_params(cube):
    a = noise.apply_noise(cube, "gaussian", {"sigma": (5, 75)}, np.random.default_rng(1))
    b = noise.apply_noise(cube, "gaussian", {"sigma": (5, 75)}, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    sigmas = [noise.sample_params({"sigma": (5, 75)}, np.random.default_rng(i))["sigma"] for i in range(50)]
    assert 5 <= min(sigmas) and max(sigmas) <= 75
    assert noise.describe_noise("gaussian", {"sigma": (5, 75)}) == "高斯噪声(σ∈[5,75])"


@pytest.mark.parametrize("length,angle", [(1, 0), (5, 45), (20, 180), (7, 90)])
def test_motion_blur_kernel(length, angle):
    k = noise.motion_blur_kernel(length, angle)
    assert k.shape == (2 * length + 1,) * 2
    assert k.sum() == pytest.approx(1.0)
    k[:] = 0  # 返回的是副本，修改不影响缓存
    assert noise.motion_blur_kernel(length, angle).sum() == pytest.approx(1.0)


# ---------------- 评估指标 ----------------

def test_metrics_identical(cube):
    m = metrics.evaluate(cube, cube)
    assert m["psnr"] == metrics.PSNR_MAX
    assert m["ssim"] == pytest.approx(1.0)
    assert m["mse"] == 0
    assert m["sam"] == pytest.approx(0.0, abs=1e-6)


def test_mpsnr_is_mean_of_band_psnr():
    ref = np.zeros((16, 16, 2), np.float32)
    img = ref.copy()
    img[:, :, 0] = 0.1    # 该波段 PSNR = 20 dB
    img[:, :, 1] = 0.01   # 该波段 PSNR = 40 dB
    assert metrics.psnr(ref, img) == pytest.approx(30.0)


def test_sam_properties():
    bright = np.full((10, 10, 5), 0.8, np.float32)
    assert metrics.sam(bright, bright * 0.5) == pytest.approx(0.0, abs=1e-6)  # 只差亮度，夹角为 0
    a = np.zeros((4, 4, 3), np.float32); a[..., 2] = 0.8
    b = np.zeros((4, 4, 3), np.float32); b[..., 1] = 0.8
    assert metrics.sam(a, b) == pytest.approx(np.pi / 2)


# ---------------- 传统去噪 ----------------

@pytest.mark.parametrize("method", ["mean", "median", "wavelet"])
def test_traditional_denoise_improves_psnr(cube, method):
    noisy = noise.add_gaussian_noise(cube, 25, np.random.default_rng(0))
    out = denoise.apply_traditional(noisy, method, DENOISE_PARAMS)
    assert out.shape == cube.shape and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1
    assert metrics.psnr(cube, out) > metrics.psnr(cube, noisy) + 2


@pytest.mark.parametrize("ksize", [3, 5, 7, 9])
def test_median_all_sizes(ksize, cube):
    noisy = noise.add_salt_pepper_noise(cube, 0.1, np.random.default_rng(0))
    out = denoise.median_filter(noisy, ksize)
    assert out.shape == cube.shape
    assert metrics.psnr(cube, out) > metrics.psnr(cube, noisy) + 5


@pytest.mark.parametrize("wavelet", denoise.WAVELET_BASES)
@pytest.mark.parametrize("level", [2, 5])
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_wavelet_all_options_odd_size(wavelet, level, mode):
    cube = smooth_cube(37, 51, bands=3)
    with np.errstate(all="raise"):  # 不允许出现 0/0、NaN 等数值问题
        out = denoise.wavelet_denoise(cube, wavelet, level, mode)
    assert out.shape == cube.shape
    assert metrics.psnr(cube, out) > 35  # 对无噪图像不应造成明显失真


def test_wavelet_flat_image():
    flat = np.full((32, 32, 3), 0.4, np.float32)
    np.testing.assert_allclose(denoise.wavelet_denoise(flat, "haar", 3, "soft"), flat, atol=1e-6)


# ---------------- 读写 ----------------

def _write_band_folder(folder, cube, prefix="scene", rgba_bands=False):
    """按 CAVE 的格式写波段文件夹：scene_ms/scene_ms/scene_ms_01.png ...，另有一张 RGB 预览图。"""
    inner = os.path.join(folder, f"{prefix}_ms", f"{prefix}_ms")
    os.makedirs(inner)
    for b in range(cube.shape[2]):
        if rgba_bands:  # 类似 CAVE 的 watercolors：8 位 RGBA，三个颜色通道相同
            band = np.round(cube[:, :, b] * 255).astype(np.uint8)
            img = np.dstack([band, band, band, np.full_like(band, 255)])
        else:
            img = np.round(cube[:, :, b] * 65535).astype(np.uint16)
        write_image(os.path.join(inner, f"{prefix}_ms_{b + 1:02d}.png"), img)
    write_image(os.path.join(inner, f"{prefix}_RGB.bmp"), np.zeros((*cube.shape[:2], 3), np.uint8))
    return os.path.join(folder, f"{prefix}_ms")


@pytest.mark.parametrize("rgba", [False, True])
def test_load_cave_style_band_folder(tmp_path, rgba):
    cube = smooth_cube(24, 32, bands=31)
    folder = _write_band_folder(str(tmp_path / "数据"), cube, rgba_bands=rgba)
    loaded, wavelengths = load_spectral(folder)
    assert loaded.shape == (24, 32, 31)
    np.testing.assert_allclose(loaded, cube, atol=1 / 255 if rgba else 1 / 65535)
    assert wavelengths[0] == 400 and wavelengths[-1] == 700
    assert find_spectral_items(str(tmp_path / "数据")) == [folder]


@pytest.mark.parametrize("ext,atol", [(".tif", 1 / 65535), (".npy", 0)])
def test_save_load_roundtrip(tmp_path, cube, ext, atol):
    path = save_spectral(str(tmp_path / f"结果{ext}"), cube)
    loaded, _ = load_spectral(path)
    np.testing.assert_allclose(loaded, cube, atol=atol + 1e-7)


def test_rgb_image_roundtrip(tmp_path):
    img = (np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)
    path = write_image(str(tmp_path / "彩色.png"), img)
    cube, _ = load_spectral(path)
    assert cube.shape == (20, 30, 3)
    out = save_spectral(str(tmp_path / "输出.png"), cube)
    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(out, np.uint8), cv2.IMREAD_COLOR), img)


def test_load_mat(tmp_path, cube):
    from scipy.io import savemat
    savemat(str(tmp_path / "x.mat"), {"msi": cube.astype(np.float64)})
    loaded, _ = load_spectral(str(tmp_path / "x.mat"))
    np.testing.assert_allclose(loaded, cube, atol=1e-6)


def test_default_rgb_bands():
    assert default_rgb_bands(3) == (2, 1, 0)  # BGR 顺序的普通图像
    wl = [400 + 10 * i for i in range(31)]
    assert default_rgb_bands(31, wl) == (25, 15, 5)  # 650 / 550 / 450nm
    assert render_rgb(smooth_cube(bands=31), wl).dtype == np.uint8


def test_comparison_figure(tmp_path):
    from matplotlib.figure import Figure
    from ms_denoise.visual import comparison_figure, setup_chinese_font
    setup_chinese_font()
    clean = smooth_cube(bands=31)
    noisy = noise.add_gaussian_noise(clean, 30, np.random.default_rng(0))
    items = [("原始图像", clean, None), ("含噪图像", noisy, metrics.evaluate(clean, noisy))]
    fig = Figure(figsize=(9, 6), layout="constrained")
    comparison_figure(fig, items, [400 + 10 * i for i in range(31)], pixel=(10, 20))
    fig.savefig(tmp_path / "cmp.png")
    assert len(fig.axes) == 3 and (tmp_path / "cmp.png").stat().st_size > 0


# ---------------- 深度学习模型 ----------------

def test_state_dict_keys_unchanged():
    """属性名与原 MS.py 保持一致，原有 3 通道 .pth 权重可直接加载。"""
    assert len(build_model("ms_resnet").state_dict()) == 84
    assert len(build_model("dae_spp").state_dict()) == 108
    assert build_model("ms_resnet", 31).state_dict().keys() == build_model("ms_resnet").state_dict().keys()


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
@pytest.mark.parametrize("h,w", [(37, 51), (64, 64), (5, 9)])
def test_model_inference_any_size(name, h, w):
    model = build_model(name, 6).eval()
    out = denoise_with_model(model, smooth_cube(h, w, bands=6), torch.device("cpu"))
    assert out.shape == (h, w, 6) and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1


def test_model_band_mismatch():
    with pytest.raises(ValueError, match="波段"):
        denoise_with_model(build_model("ms_resnet", 31), smooth_cube(bands=3))


def test_checkpoint_meta_and_legacy(tmp_path):
    model = build_model("ms_resnet", 5)
    save_checkpoint(weights_path("ms_resnet", tmp_path), "ms_resnet", model, {"noise": "测试"})
    loaded, meta = load_model("ms_resnet", torch.device("cpu"), tmp_path)
    assert loaded.bands == 5 and meta["noise"] == "测试" and not loaded.training
    # 旧版权重文件只保存了 state_dict
    torch.save(build_model("dae_spp", 3).state_dict(), weights_path("dae_spp", tmp_path))
    state, bands, meta = read_checkpoint(weights_path("dae_spp", tmp_path))
    assert bands == 3 and meta == {}
    assert load_model("dae_spp", torch.device("cpu"), tmp_path)[0].bands == 3
    assert load_model("ms_resnet", torch.device("cpu"), tmp_path / "空")[0] is None


# ---------------- 数据集与训练 ----------------

def test_split_items_deterministic():
    names = [f"/d/scene{i:02d}_ms" for i in range(32)]
    s1, s2 = split_items(names), split_items(list(reversed(names)))
    assert s1 == s2
    assert (len(s1["train"]), len(s1["val"]), len(s1["test"])) == (20, 2, 10)
    assert not set(s1["train"]) & set(s1["test"]) and not set(s1["val"]) & set(s1["test"])
    assert split_items(names[:2])["train"] == names[:2]


def test_dataset_and_validation():
    cubes = [smooth_cube(bands=6), smooth_cube(20, 30, bands=6)]
    ds = MultispectralDataset(cubes, "gaussian", {"sigma": (5, 75)}, patch_size=32, patches_per_image=3, seed=0)
    assert len(ds) == 6
    noisy, clean = ds[5]  # 第二幅图比图块小，需要填充
    assert noisy.shape == clean.shape == (6, 32, 32)
    assert [p["sigma"] for p in validation_params("gaussian", {"sigma": (5, 75)})] == [10, 30, 50, 70]
    val = make_validation_set(cubes, "gaussian", {"sigma": (5, 75)}, crop=32, crops_per_image=2)
    assert len(val) == 2 * 2 * 4


def test_train_saves_loadable_weights(tmp_path):
    cubes = [smooth_cube(bands=6, seed=s) for s in range(3)]
    val = make_validation_set(cubes[:1], "gaussian", {"sigma": 25}, crop=32, crops_per_image=2)
    result = train_model("ms_resnet", cubes, val, epochs=2, batch_size=4, patch_size=32,
                         patches_per_image=2, noise_params={"sigma": 25}, device="cpu",
                         weights_dir=tmp_path, meta={"dataset": "测试"})
    assert len(result["history"]) == 2
    assert (tmp_path / "ms_resnet_history.csv").exists()
    model, meta = load_model("ms_resnet", torch.device("cpu"), tmp_path)
    assert model.bands == 6 and meta["dataset"] == "测试" and meta["noise"] == "高斯噪声(σ=25)"


def _make_dataset(root, n=4, bands=31):
    for i in range(n):
        _write_band_folder(str(root), smooth_cube(32, 40, bands=bands, seed=i), prefix=f"s{i}")
    return str(root)


def test_prepare_training_and_evaluation(tmp_path):
    data = _make_dataset(tmp_path / "CAVE")
    weights = tmp_path / "models"
    train_cubes, val, meta = prepare_training(data, n_test=1, n_val=1, weights_dir=weights,
                                              noise_params={"sigma": (5, 75)})
    split = json.loads((weights / "split.json").read_text(encoding="utf-8"))
    assert len(split["test"]) == 1 and len(train_cubes) == len(split["train"]) == 2
    assert meta["wavelengths"][0] == 400 and train_cubes[0].shape[2] == 31

    out = tmp_path / "results"
    summary, md = run_evaluation(data, [10, 50], str(out), weights_dir=weights)
    methods = {r["method"] for r in summary}
    assert {"含噪图像", "均值滤波(5x5)", "中值滤波(5x5)"} <= methods
    assert "**" in md and (out / "fig_sigma10.png").exists() and (out / "eval_detail.csv").exists()
    noisy10 = next(r for r in summary if r["method"] == "含噪图像" and r["sigma"] == 10)
    assert noisy10["psnr"] == pytest.approx(20 * np.log10(255 / 10), abs=0.3)


def test_batch_process(tmp_path):
    data = _make_dataset(tmp_path / "输入", n=2, bands=8)
    methods = {
        "均值滤波(3x3)": lambda x: denoise.apply_traditional(x, "mean", {"mean_size": 3}),
        "错误模型": lambda x: denoise_with_model(build_model("ms_resnet", 31), x),
    }
    csv_path, summary, skipped = batch_process(data, str(tmp_path / "输出"), "gaussian", {"sigma": 20},
                                               methods, seed=0)
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "图像" and len(rows) == 1 + 2 * 2 + 2
    assert "错误模型" in skipped and set(summary) == {"含噪图像", "均值滤波(3x3)"}
    assert summary["均值滤波(3x3)"]["psnr"] > summary["含噪图像"]["psnr"]
    assert (tmp_path / "输出" / "s0_ms_noisy.png").exists()
