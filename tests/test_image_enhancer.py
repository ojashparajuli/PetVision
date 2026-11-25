import cv2
import numpy as np
import pytest

from src.preprocessing.image_enhancer import ImageEnhancer


ENHANCEMENTS = {
    "gamma": lambda img: ImageEnhancer.gamma_correction(img, gamma=2.5),
    "clahe": ImageEnhancer.clahe,
    "denoise": ImageEnhancer.denoise,
    "sharpen": ImageEnhancer.sharpen,
}


@pytest.mark.parametrize("name", ENHANCEMENTS)
def test_preserves_shape_and_dtype(image, name):
    result = ENHANCEMENTS[name](image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("name", ENHANCEMENTS)
def test_does_not_modify_input(image, name):
    original = image.copy()

    ENHANCEMENTS[name](image)

    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("name", ENHANCEMENTS)
def test_returns_new_array(image, name):
    assert not np.shares_memory(ENHANCEMENTS[name](image), image)


@pytest.mark.parametrize("name", ENHANCEMENTS)
def test_is_deterministic(image, name):
    np.testing.assert_array_equal(
        ENHANCEMENTS[name](image), ENHANCEMENTS[name](image)
    )


@pytest.mark.parametrize("gamma", [0, -1, -2.5])
def test_invalid_gamma(image, gamma):
    with pytest.raises(ValueError):
        ImageEnhancer.gamma_correction(image, gamma=gamma)


def test_gamma_one_is_identity(image):
    np.testing.assert_array_equal(
        ImageEnhancer.gamma_correction(image, gamma=1.0), image
    )


def test_gamma_brightens_dark_image(image):
    dark = (image.astype(np.float32) * 0.25).astype(np.uint8)

    result = ImageEnhancer.gamma_correction(dark, gamma=2.5)

    assert result.mean() > dark.mean()
    # Monotonic mapping keeps pixel ordering
    assert np.all(np.diff(result[..., 0].ravel()[np.argsort(
        dark[..., 0].ravel(), kind="stable")].astype(int)) >= 0)


def test_gamma_keeps_black_and_white_fixed():
    extremes = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)

    np.testing.assert_array_equal(
        ImageEnhancer.gamma_correction(extremes, gamma=2.5), extremes
    )


def test_clahe_increases_contrast_of_low_contrast_image(image):
    low_contrast = cv2.convertScaleAbs(image, alpha=0.4, beta=60)

    assert ImageEnhancer.clahe(low_contrast).std() > low_contrast.std()


def test_clahe_rejects_grayscale_input(image):
    with pytest.raises(cv2.error):
        ImageEnhancer.clahe(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def test_denoise_reduces_noise():
    clean = np.full((48, 64, 3), 128, dtype=np.uint8)
    noise = np.random.default_rng(0).normal(0, 25, clean.shape)
    noisy = np.clip(clean + noise, 0, 255).astype(np.uint8)

    denoised = ImageEnhancer.denoise(noisy)

    error = lambda img: np.abs(img.astype(int) - clean).mean()
    assert error(denoised) < error(noisy)


def test_sharpen_leaves_uniform_image_unchanged():
    uniform = np.full((48, 64, 3), 100, dtype=np.uint8)

    np.testing.assert_array_equal(ImageEnhancer.sharpen(uniform), uniform)


def test_sharpen_increases_edge_contrast():
    step = np.zeros((48, 64, 3), dtype=np.uint8)
    step[:, 32:] = 200
    blurred = cv2.GaussianBlur(step, (21, 21), 0)

    sharpened = ImageEnhancer.sharpen(blurred)

    assert np.abs(np.diff(sharpened[24, :, 0].astype(int))).max() > \
        np.abs(np.diff(blurred[24, :, 0].astype(int))).max()
