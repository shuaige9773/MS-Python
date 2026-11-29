"""核心算法测试：python -m pytest tests"""

import csv

import numpy as np
import pytest
import torch

from ms_denoise import denoise, metrics, noise
from ms_denoise.batch import batch_process
from ms_denoise.dataset import MultispectralDataset
from ms_denoise.io_utils import imread, imwrite
from ms_denoise.models import MODEL_REGISTRY, build_model, denoise_with_model, load_model
from ms_denoise.train import train_model


def smooth_image(h=64, w=80, seed=0):
    """平滑的彩色测试图（渐变 + 低频正弦），便于验证去噪效果。"""
    y, x = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(seed)
    bands = [127 + 90 * np.sin(x / (8 + 4 * c) + rng.random() * 3) * np.cos(y / (10 + 3 * c))
             for c in range(3)]
    return np.clip(np.stack(bands, axis=2), 0, 255).astype(np.uint8)


@pytest.fixture
def img():
    return smooth_image()


# ---------------- 噪声 ----------------

@pytest.mark.parametrize("noise_type", list(noise.NOISE_TYPES))
def test_noise_keeps_shape_and_input(img, noise_type):
    before = img.copy()
    out = noise.apply_noise(img, noise_type, rng=np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    np.testing.assert_array_equal(img, before)  # 不修改输入


def test_salt_pepper_density():
    flat = np.full((200, 200, 3), 128, np.uint8)
    out = noise.add_salt_pepper_noise(flat, 0.2, np.random.default_rng(0))
    changed = np.mean(np.any(out != 128, axis=2))
    assert abs(changed - 0.2) < 0.01


def test_noise_reproducible_with_seed(img):
    a = noise.apply_noise(img, "gaussian", rng=np.random.default_rng(1))
    b = noise.apply_noise(img, "gaussian", rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("length,angle", [(1, 0), (5, 45), (20, 180), (7, 90)])
def test_motion_blur_kernel(length, angle):
    k = noise.motion_blur_kernel(length, angle)
    assert k.shape == (2 * length + 1,) * 2
    assert k.sum() == pytest.approx(1.0)
    k[:] = 0  # 返回的是副本，修改不影响缓存
    assert noise.motion_blur_kernel(length, angle).sum() == pytest.approx(1.0)


# ---------------- 评估指标 ----------------

def test_metrics_identical(img):
    m = metrics.evaluate(img, img)
    assert m["psnr"] == metrics.PSNR_MAX
    assert m["ssim"] == pytest.approx(1.0)
    assert m["mse"] == 0
    assert m["sam"] == pytest.approx(0.0, abs=1e-6)


def test_sam_no_uint8_overflow():
    """原实现直接用 uint8 相乘会溢出，亮图与自身的 SAM 不为 0。"""
    bright = np.full((10, 10, 3), 200, np.uint8)
    assert metrics.sam(bright, bright) == pytest.approx(0.0, abs=1e-6)
    # 光谱向量方向相同、亮度不同 → 夹角为 0
    assert metrics.sam(bright, (bright // 2).astype(np.uint8)) == pytest.approx(0.0, abs=1e-6)
    # 纯红 vs 纯绿 → 90°
    red = np.zeros((4, 4, 3), np.uint8); red[..., 2] = 200
    green = np.zeros((4, 4, 3), np.uint8); green[..., 1] = 200
    assert metrics.sam(red, green) == pytest.approx(np.pi / 2)


def test_psnr_known_value():
    a = np.zeros((8, 8, 3), np.uint8)
    b = np.full((8, 8, 3), 10, np.uint8)
    assert metrics.psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 100))


# ---------------- 传统去噪 ----------------

@pytest.mark.parametrize("method", ["mean", "median", "wavelet"])
def test_traditional_denoise_improves_psnr(img, method):
    noisy = noise.add_gaussian_noise(img, 25, np.random.default_rng(0))
    params = {"mean_size": 5, "median_size": 5, "wavelet_base": "db4",
              "wavelet_level": 3, "wavelet_mode": "soft"}
    out = denoise.apply_traditional(noisy, method, params)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert metrics.psnr(img, out) > metrics.psnr(img, noisy) + 2


@pytest.mark.parametrize("wavelet", denoise.WAVELET_BASES)
@pytest.mark.parametrize("level", [2, 5])
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_wavelet_all_options_odd_size(wavelet, level, mode):
    img = smooth_image(37, 51)
    with np.errstate(all="raise"):  # 不允许出现 0/0、NaN 等数值问题
        out = denoise.wavelet_denoise_color(img, wavelet, level, mode)
    assert out.shape == img.shape
    assert metrics.psnr(img, out) > 25  # 对无噪图像不应造成明显失真


def test_wavelet_flat_image():
    flat = np.full((32, 32, 3), 100, np.uint8)
    np.testing.assert_array_equal(denoise.wavelet_denoise_color(flat, "haar", 3, "soft"), flat)


# ---------------- 深度学习模型 ----------------

def test_state_dict_keys_unchanged():
    """属性名与原 MS.py 保持一致，原有 .pth 权重可直接加载。"""
    assert len(build_model("ms_resnet").state_dict()) == 84
    assert len(build_model("dae_spp").state_dict()) == 108
    keys = build_model("dae_spp").state_dict()
    assert "spp.conv.weight" in keys and "final_conv.weight" in keys


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
@pytest.mark.parametrize("h,w", [(37, 51), (64, 64), (5, 9)])
def test_model_inference_any_size(name, h, w):
    model = build_model(name).eval()
    out = denoise_with_model(model, smooth_image(h, w), torch.device("cpu"))
    assert out.shape == (h, w, 3) and out.dtype == np.uint8


def test_load_model_without_weights(tmp_path):
    model, trained = load_model("ms_resnet", torch.device("cpu"), weights_dir=tmp_path)
    assert trained is False and not model.training


def test_dataset_patches():
    ds = MultispectralDataset([smooth_image(), smooth_image(20, 30)], patch_size=32, patches_per_image=3)
    assert len(ds) == 6
    noisy, clean = ds[5]  # 第二张图比图块小，需要填充
    assert noisy.shape == clean.shape == (3, 32, 32)
    assert 0 <= noisy.min() and noisy.max() <= 1


def test_train_saves_loadable_weights(tmp_path):
    images = [smooth_image(seed=s) for s in range(3)]
    result = train_model("ms_resnet", images=images, epochs=2, batch_size=4, patch_size=32,
                         patches_per_image=2, device="cpu", weights_dir=tmp_path)
    assert len(result["history"]) == 2
    assert (tmp_path / "ms_resnet.pth").exists()
    assert (tmp_path / "ms_resnet_history.csv").exists()
    _, trained = load_model("ms_resnet", torch.device("cpu"), weights_dir=tmp_path)
    assert trained


# ---------------- 读写与批量处理 ----------------

def test_imread_imwrite_unicode_path(tmp_path, img):
    path = imwrite(str(tmp_path / "测试图像"), img)  # 无扩展名时默认 .png
    assert path.endswith(".png")
    np.testing.assert_array_equal(imread(path), img)
    assert imread(str(tmp_path / "不存在.png")) is None


def test_batch_process(tmp_path):
    src, dst = tmp_path / "输入", tmp_path / "输出"
    src.mkdir()
    for i in range(2):
        imwrite(str(src / f"img{i}.png"), smooth_image(seed=i))
    params = {"mean_size": 3, "median_size": 3}
    methods = {
        "均值滤波(3x3)": lambda x: denoise.apply_traditional(x, "mean", params),
        "中值滤波(3x3)": lambda x: denoise.apply_traditional(x, "median", params),
    }
    csv_path, summary = batch_process(str(src), str(dst), "gaussian", {"sigma": 20}, methods, seed=0)
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "图像"
    assert len(rows) == 1 + 2 * 3 + 3  # 表头 + 每张图 3 行 + 平均 3 行
    assert set(summary) == {"含噪图像", *methods}
    assert summary["均值滤波(3x3)"]["psnr"] > summary["含噪图像"]["psnr"]
    assert (dst / "img0_noisy.png").exists()
