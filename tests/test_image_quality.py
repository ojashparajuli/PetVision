import math

import cv2
import numpy as np
import pytest

from src.preprocessing.image_degrader import ImageDegrader
from src.preprocessing.image_quality import (
    ImageQualityAnalyzer,
    QualityMeasurements,
)


@pytest.fixture
def analyzer():
    return ImageQualityAnalyzer()


def noisy_flat(sigma, shape=(480, 640), seed=0):
    rng = np.random.default_rng(seed)
    flat = np.full(shape, 128.0) + rng.normal(0, sigma, shape)
    return np.clip(flat, 0, 255).round().astype(np.uint8)


# ---------------------------------------------------------------- valid input

def test_returns_finite_non_negative_measurements(analyzer, scene):
    result = analyzer.measure(scene)

    assert isinstance(result, QualityMeasurements)
    for name in ("brightness", "contrast", "laplacian_variance", "noise_sigma"):
        value = getattr(result, name)
        assert isinstance(value, float)
        assert math.isfinite(value) and value >= 0


def test_brightness_and_contrast_match_grayscale_statistics(analyzer, scene):
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY).astype(np.float64)
    result = analyzer.measure(scene)

    assert result.brightness == pytest.approx(gray.mean())
    assert result.contrast == pytest.approx(gray.std())
    assert 0 <= result.brightness <= 255
    assert 0 <= result.contrast <= 127.5


def test_grayscale_input_matches_bgr_input(analyzer, scene):
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

    assert analyzer.measure(gray) == analyzer.measure(scene)


def test_constant_image(analyzer):
    result = analyzer.measure(np.full((100, 150, 3), 77, dtype=np.uint8))

    assert result.brightness == pytest.approx(77)
    assert result.contrast == 0
    assert result.laplacian_variance == 0
    assert result.noise_sigma == 0


def test_as_dict_contains_all_fields(analyzer, scene):
    values = analyzer.measure(scene).as_dict()

    assert set(values) == {
        "brightness", "contrast", "laplacian_variance", "noise_sigma",
        "measured_width", "measured_height", "scale",
    }


def test_measure_file_matches_measure(analyzer, scene, tmp_path):
    path = tmp_path / "scene.png"
    cv2.imwrite(str(path), scene)

    assert analyzer.measure_file(path) == analyzer.measure(scene)


# ------------------------------------------------------- noise calibration

@pytest.mark.parametrize("sigma", [5, 10, 20])
def test_noise_estimate_recovers_known_sigma_on_flat_image(analyzer, sigma):
    assert analyzer.measure(noisy_flat(sigma)).noise_sigma == \
        pytest.approx(sigma, rel=0.1)


def test_noise_estimate_is_robust_to_strong_edges(analyzer):
    """Hard vertical stripes every 8 px: edges must not count as noise."""
    stripes = np.tile(np.repeat([60.0, 190.0], 8), (480, 40))
    noisy = stripes + np.random.default_rng(0).normal(0, 10, stripes.shape)
    image = np.clip(noisy, 0, 255).round().astype(np.uint8)

    assert analyzer.measure(image).noise_sigma == pytest.approx(10, rel=0.1)


def test_noise_estimate_increases_with_noise_level(analyzer, scene):
    estimates = [
        analyzer.measure(ImageDegrader.add_gaussian_noise(
            scene, np.random.default_rng(0), sigma=s)).noise_sigma
        for s in (0, 5, 15, 25)
    ]

    assert estimates == sorted(estimates)
    assert len(set(estimates)) == len(estimates)


def test_bgr_channel_noise_is_reduced_by_gray_conversion(analyzer):
    """Independent per-channel noise s gives about 0.668 s in BT.601 gray."""
    rng = np.random.default_rng(0)
    image = np.clip(128 + rng.normal(0, 20, (480, 640, 3)), 0, 255) \
        .round().astype(np.uint8)

    assert analyzer.measure(image).noise_sigma == \
        pytest.approx(20 * 0.668, rel=0.1)


# --------------------------------------------------------- resolution policy

def test_large_image_is_downscaled_to_cap(analyzer):
    image = np.zeros((960, 1280, 3), dtype=np.uint8)
    result = analyzer.measure(image)

    assert (result.measured_width, result.measured_height) == (640, 480)
    assert result.scale == pytest.approx(0.5)


def test_portrait_image_caps_the_longer_side(analyzer):
    result = analyzer.measure(np.zeros((1280, 720), dtype=np.uint8))

    assert (result.measured_width, result.measured_height) == (360, 640)


def test_small_image_is_not_upscaled_by_default(analyzer):
    result = analyzer.measure(np.zeros((375, 500, 3), dtype=np.uint8))

    assert (result.measured_width, result.measured_height) == (500, 375)
    assert result.scale == 1.0


def test_upscale_option_forces_exact_long_side():
    result = ImageQualityAnalyzer(upscale=True).measure(
        np.zeros((375, 500, 3), dtype=np.uint8))

    assert (result.measured_width, result.measured_height) == (640, 480)
    assert result.scale == pytest.approx(1.28)


def test_native_policy_never_resizes():
    result = ImageQualityAnalyzer(max_long_side=None).measure(
        np.zeros((960, 1280, 3), dtype=np.uint8))

    assert (result.measured_width, result.measured_height) == (1280, 960)


def test_upscaling_lowers_noise_estimate():
    """Why the default policy never upscales: interpolation hides noise."""
    image = noisy_flat(10, shape=(375, 500))

    native = ImageQualityAnalyzer().measure(image).noise_sigma
    upscaled = ImageQualityAnalyzer(upscale=True).measure(image).noise_sigma

    assert upscaled < 0.6 * native


# --------------------------------------------------------------- determinism

def test_is_deterministic(scene):
    first = ImageQualityAnalyzer().measure(scene)
    second = ImageQualityAnalyzer().measure(scene)

    assert first == second


def test_does_not_modify_input(analyzer, scene):
    original = scene.copy()

    analyzer.measure(scene)
    analyzer.measure(cv2.resize(scene, (1280, 960)))

    np.testing.assert_array_equal(scene, original)


# ------------------------------------------------------------- invalid input

@pytest.mark.parametrize("image", [None, [[0, 1], [2, 3]], "image.png"])
def test_rejects_non_arrays(analyzer, image):
    with pytest.raises(TypeError):
        analyzer.measure(image)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16, np.int32])
def test_rejects_non_uint8(analyzer, dtype):
    with pytest.raises(TypeError):
        analyzer.measure(np.zeros((50, 50, 3), dtype=dtype))


@pytest.mark.parametrize("shape", [(50,), (50, 50, 1), (50, 50, 4), (2, 50, 50, 3)])
def test_rejects_unsupported_shapes(analyzer, shape):
    with pytest.raises(ValueError):
        analyzer.measure(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("shape", [(0, 0), (0, 0, 3), (0, 50, 3)])
def test_rejects_empty_images(analyzer, shape):
    with pytest.raises(ValueError):
        analyzer.measure(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("shape", [(5, 5), (7, 100, 3)])
def test_rejects_too_small_images(analyzer, shape):
    with pytest.raises(ValueError):
        analyzer.measure(np.zeros(shape, dtype=np.uint8))


def test_rejects_images_too_thin_after_downscaling(analyzer):
    with pytest.raises(ValueError):
        analyzer.measure(np.zeros((10, 2000), dtype=np.uint8))


@pytest.mark.parametrize("max_long_side", [0, -640, 4, 640.0, True, "640"])
def test_rejects_invalid_max_long_side(max_long_side):
    with pytest.raises(ValueError):
        ImageQualityAnalyzer(max_long_side=max_long_side)


@pytest.mark.parametrize("kwargs", [
    {"upscale": "yes"},
    {"upscale": 1},
    {"max_long_side": None, "upscale": True},
])
def test_rejects_invalid_upscale(kwargs):
    with pytest.raises(ValueError):
        ImageQualityAnalyzer(**kwargs)


def test_measure_file_missing(analyzer, tmp_path):
    with pytest.raises(FileNotFoundError):
        analyzer.measure_file(tmp_path / "missing.jpg")


def test_measure_file_not_an_image(analyzer, tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("not an image")

    with pytest.raises(ValueError):
        analyzer.measure_file(path)


# ------------------------------------------- response to synthetic degradation

def test_darkening_lowers_brightness(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(ImageDegrader.reduce_brightness(scene))

    assert after.brightness < 0.3 * before.brightness


def test_contrast_reduction_lowers_contrast(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(ImageDegrader.reduce_contrast(scene))

    assert after.contrast < 0.5 * before.contrast


def test_noise_raises_noise_estimate(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(
        ImageDegrader.add_gaussian_noise(scene, np.random.default_rng(42)))

    assert after.noise_sigma > before.noise_sigma + 10


def test_blur_lowers_laplacian_variance(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(ImageDegrader.gaussian_blur(scene))

    assert after.laplacian_variance < 0.1 * before.laplacian_variance


def test_laplacian_variance_decreases_with_blur_strength(analyzer, scene):
    values = [analyzer.measure(ImageDegrader.gaussian_blur(scene, k))
              .laplacian_variance for k in (1, 3, 7, 21)]

    assert values == sorted(values, reverse=True)


# Documented couplings: one degradation changes several measurements.
# These pin the limitations described in ImageQualityAnalyzer's docstring.

def test_darkening_also_lowers_contrast_and_sharpness(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(ImageDegrader.reduce_brightness(scene))

    assert after.contrast < 0.3 * before.contrast
    assert after.laplacian_variance < 0.1 * before.laplacian_variance


def test_noise_also_raises_laplacian_variance(analyzer, scene):
    before = analyzer.measure(scene)
    after = analyzer.measure(
        ImageDegrader.add_gaussian_noise(scene, np.random.default_rng(42)))

    assert after.laplacian_variance > 2 * before.laplacian_variance


# ------------------------------------------------- fast path equals reference

@pytest.mark.parametrize("size", [1, 2, 7, 8, 1000, 1001])
def test_histogram_median_is_bit_identical_to_numpy(size):
    from src.preprocessing.image_quality import _histogram_median

    values = np.random.default_rng(size).integers(0, 4081, size, dtype=np.int16)
    assert _histogram_median(values, bins=4081) == np.median(values)


def random_gray(seed):
    rng = np.random.default_rng(seed)
    height, width = rng.integers(8, 400, 2)
    return rng.integers(0, 256, (height, width), dtype=np.uint8)


@pytest.mark.parametrize("seed", range(5))
def test_uint8_noise_sigma_matches_float64_reference(seed):
    gray = random_gray(seed)
    assert ImageQualityAnalyzer.noise_sigma(gray) == \
        ImageQualityAnalyzer.noise_sigma(gray.astype(np.float64))


@pytest.mark.parametrize("seed", range(5))
def test_uint8_contrast_and_sharpness_match_float64_reference(seed):
    gray = random_gray(seed)
    reference = gray.astype(np.float64)
    assert float(gray.std()) == float(reference.std())
    assert float(gray.mean()) == float(reference.mean())
    assert ImageQualityAnalyzer.laplacian_variance(gray) == \
        ImageQualityAnalyzer.laplacian_variance(reference)
