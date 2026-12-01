import math

import numpy as np
import pytest

from src.preprocessing.adaptive_enhancer import (
    AdaptiveEnhancer,
    Enhancement,
    EnhancementDecision,
    EnhancementResult,
    EnhancementThresholds,
)
from src.preprocessing.image_degrader import ImageDegrader
from src.preprocessing.image_enhancer import ImageEnhancer
from src.preprocessing.image_quality import (
    ImageQualityAnalyzer,
    QualityMeasurements,
)


T = EnhancementThresholds()
GATED = EnhancementThresholds(max_relative_noise=0.158)

# A measurement profile that triggers nothing under the defaults
NORMAL = dict(brightness=110.0, contrast=60.0, sharpness=0.4, noise=2.0)


def measurements(brightness=NORMAL["brightness"], contrast=NORMAL["contrast"],
                 sharpness=NORMAL["sharpness"], noise=NORMAL["noise"],
                 laplacian=None):
    """Build measurements from brightness, contrast, L/C^2 and noise sigma."""
    if laplacian is None:
        laplacian = sharpness * contrast ** 2
    return QualityMeasurements(
        brightness=float(brightness), contrast=float(contrast),
        laplacian_variance=float(laplacian), noise_sigma=float(noise),
        measured_width=320, measured_height=240, scale=1.0,
    )


def decide(thresholds=T, **kwargs):
    return AdaptiveEnhancer(thresholds).decide(measurements(**kwargs))


def below(value):
    return math.nextafter(value, -math.inf)


def above(value):
    return math.nextafter(value, math.inf)


# ------------------------------------------------------------- default policy

def test_default_thresholds_match_derivation():
    """Values selected by scripts/derive_enhancement_policy.py."""
    assert T == EnhancementThresholds(
        dark_brightness=61.4, low_contrast=29.3, blur_sharpness=0.0141,
        max_relative_noise=None, min_contrast=5.0,
    )


# ------------------------------------------------------------- decision rules

def test_normal_image_is_not_enhanced():
    d = decide()

    assert d.action == Enhancement.NONE
    assert d.flags == ()
    assert "No quality problem" in d.reasoning


def test_low_contrast_selects_clahe():
    d = decide(contrast=20)

    assert d.action == Enhancement.CLAHE
    assert d.flags == ("low_contrast",)


def test_blur_selects_sharpening():
    d = decide(sharpness=0.001)

    assert d.action == Enhancement.SHARPEN
    assert d.flags == ("blurry",)


def test_dark_image_is_not_enhanced_even_though_contrast_is_low():
    d = decide(brightness=30, contrast=15)

    assert d.action == Enhancement.NONE
    assert set(d.flags) == {"dark", "low_contrast"}
    assert "Gamma correction did not improve" in d.reasoning


def test_dark_blurred_image_is_not_enhanced():
    d = decide(brightness=30, sharpness=0.001)

    assert d.action == Enhancement.NONE
    assert set(d.flags) == {"dark", "blurry"}


def test_low_contrast_and_blur_together_is_ambiguous():
    d = decide(contrast=20, sharpness=0.001)

    assert d.action == Enhancement.NONE
    assert set(d.flags) == {"low_contrast", "blurry"}
    assert "Ambiguous" in d.reasoning


def test_normalized_sharpness_removes_contrast_scaling():
    """Scaling intensities by k scales L by k^2 and C by k: ratio unchanged.
    A dark/low-contrast image with normal texture must not look blurry."""
    d = decide(contrast=12, laplacian=0.4 * 12 ** 2)

    assert "blurry" not in d.flags
    assert d.normalized_sharpness == pytest.approx(0.4)


def test_high_raw_laplacian_does_not_hide_blur_at_high_contrast():
    d = decide(contrast=100, laplacian=0.01 * 100 ** 2)  # L = 100, S = 0.01

    assert d.action == Enhancement.SHARPEN


def test_noise_gate_disabled_by_default():
    d = decide(contrast=20, noise=10)  # noise/contrast = 0.5

    assert d.action == Enhancement.CLAHE
    assert "noisy" not in d.flags


def test_noise_gate_blocks_clahe_when_enabled():
    d = decide(GATED, contrast=20, noise=10)

    assert d.action == Enhancement.NONE
    assert set(d.flags) == {"noisy", "low_contrast"}
    assert "amplify the noise" in d.reasoning


def test_noise_gate_blocks_sharpening_when_enabled():
    d = decide(GATED, sharpness=0.001, noise=20)  # noise/contrast = 0.33

    assert d.action == Enhancement.NONE
    assert set(d.flags) == {"noisy", "blurry"}


def test_noisy_image_with_normal_contrast_is_not_enhanced():
    """Noise raises Laplacian variance, so it never looks blurry."""
    d = decide(sharpness=2.0, noise=16)

    assert d.action == Enhancement.NONE


def test_decision_reports_ratios():
    d = decide(contrast=50, sharpness=0.2, noise=5)

    assert d.normalized_sharpness == pytest.approx(0.2)
    assert d.relative_noise == pytest.approx(0.1)


def test_every_flag_has_a_reason():
    d = decide(brightness=30, contrast=15, sharpness=0.001)

    assert len(d.reasons) >= len(d.flags)
    assert isinstance(d.reasoning, str) and d.reasoning


# ---------------------------------------------------------- near-zero contrast

@pytest.mark.parametrize("contrast", [0.0, 1e-9, 4.99])
def test_near_zero_contrast_is_handled_safely(contrast):
    d = decide(contrast=contrast, laplacian=0.0, noise=0.0)

    assert d.action == Enhancement.NONE
    assert "flat" in d.flags
    assert d.normalized_sharpness is None
    assert d.relative_noise is None


def test_zero_contrast_with_nonzero_laplacian_does_not_divide_by_zero():
    d = decide(contrast=0.0, laplacian=5.0, noise=1.0)

    assert d.action == Enhancement.NONE


# --------------------------------------------------------- threshold boundaries

def test_brightness_boundary():
    at = decide(brightness=T.dark_brightness, contrast=20)
    just_below = decide(brightness=below(T.dark_brightness), contrast=20)

    assert at.action == Enhancement.CLAHE           # not dark at threshold
    assert just_below.action == Enhancement.NONE    # dark
    assert "dark" in just_below.flags


def test_low_contrast_boundary():
    assert decide(contrast=T.low_contrast).action == Enhancement.NONE
    assert decide(contrast=below(T.low_contrast)).action == Enhancement.CLAHE


def test_blur_boundary():
    at = decide(laplacian=T.blur_sharpness * 60.0 ** 2)
    just_below = decide(laplacian=below(T.blur_sharpness * 60.0 ** 2))

    assert at.action == Enhancement.NONE
    assert just_below.action == Enhancement.SHARPEN


def test_noise_gate_boundary():
    limit = GATED.max_relative_noise * 20

    assert decide(GATED, contrast=20, noise=limit).action == Enhancement.CLAHE
    assert decide(GATED, contrast=20, noise=above(limit)).action == \
        Enhancement.NONE


def test_min_contrast_boundary():
    at = decide(contrast=T.min_contrast, noise=0.0)
    just_below = decide(contrast=below(T.min_contrast), noise=0.0)

    assert "flat" not in at.flags
    assert "flat" in just_below.flags


# ------------------------------------------------------- invalid thresholds

@pytest.mark.parametrize("name", [
    "dark_brightness", "low_contrast", "blur_sharpness",
    "max_relative_noise", "min_contrast",
])
@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True, "1"])
def test_rejects_invalid_threshold_values(name, value):
    with pytest.raises(ValueError):
        EnhancementThresholds(**{name: value})


@pytest.mark.parametrize("name", [
    "dark_brightness", "low_contrast", "blur_sharpness", "min_contrast",
])
def test_only_noise_gate_may_be_none(name):
    with pytest.raises(ValueError):
        EnhancementThresholds(**{name: None})


def test_rejects_inconsistent_thresholds():
    with pytest.raises(ValueError):
        EnhancementThresholds(dark_brightness=255)
    with pytest.raises(ValueError):
        EnhancementThresholds(min_contrast=30, low_contrast=29.3)


def test_rejects_wrong_component_types():
    with pytest.raises(TypeError):
        AdaptiveEnhancer(thresholds={"low_contrast": 30})
    with pytest.raises(TypeError):
        AdaptiveEnhancer(analyzer="analyzer")


# ----------------------------------------------------- invalid measurements

@pytest.mark.parametrize("field", [
    "brightness", "contrast", "laplacian", "noise",
])
@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0])
def test_rejects_invalid_measurements(field, value):
    with pytest.raises(ValueError):
        AdaptiveEnhancer().decide(measurements(**{field: value}))


def test_decide_rejects_non_measurements():
    with pytest.raises(TypeError):
        AdaptiveEnhancer().decide({"brightness": 110})


# ------------------------------------------------------------ invalid images

@pytest.mark.parametrize("image", [None, [[1, 2, 3]], "image.jpg"])
def test_process_rejects_non_arrays(image):
    with pytest.raises(TypeError):
        AdaptiveEnhancer().process(image)


@pytest.mark.parametrize("shape", [(50, 50), (50, 50, 1), (50, 50, 4), (50,)])
def test_process_rejects_non_bgr_shapes(shape):
    with pytest.raises(ValueError):
        AdaptiveEnhancer().process(np.zeros(shape, dtype=np.uint8))


def test_process_rejects_non_uint8():
    with pytest.raises(TypeError):
        AdaptiveEnhancer().process(np.zeros((50, 50, 3), dtype=np.float32))


@pytest.mark.parametrize("shape", [(0, 0, 3), (5, 5, 3)])
def test_process_rejects_empty_or_tiny_images(shape):
    with pytest.raises(ValueError):
        AdaptiveEnhancer().process(np.zeros(shape, dtype=np.uint8))


# ----------------------------------------------------- processing real pixels

def test_process_on_synthetic_degradations(scene):
    enhancer = AdaptiveEnhancer()
    cases = {
        "original": (scene, Enhancement.NONE),
        "dark": (ImageDegrader.reduce_brightness(scene), Enhancement.NONE),
        "low_contrast": (ImageDegrader.reduce_contrast(scene),
                         Enhancement.CLAHE),
        "noisy": (ImageDegrader.add_gaussian_noise(
            scene, np.random.default_rng(42)), Enhancement.NONE),
        "blurred": (ImageDegrader.gaussian_blur(scene), Enhancement.SHARPEN),
    }

    for name, (image, expected) in cases.items():
        assert enhancer.process(image).action == expected, name


@pytest.mark.parametrize("degrade, enhance", [
    (ImageDegrader.reduce_contrast, ImageEnhancer.clahe),
    (ImageDegrader.gaussian_blur, ImageEnhancer.sharpen),
])
def test_processed_image_is_the_selected_enhancement(scene, degrade, enhance):
    image = degrade(scene)
    result = AdaptiveEnhancer().process(image)

    np.testing.assert_array_equal(result.image, enhance(image))


def test_result_contents(scene):
    result = AdaptiveEnhancer().process(ImageDegrader.reduce_contrast(scene))

    assert isinstance(result, EnhancementResult)
    assert isinstance(result.decision, EnhancementDecision)
    assert isinstance(result.measurements, QualityMeasurements)
    assert result.action == result.decision.action == Enhancement.CLAHE
    assert result.action.value == "clahe"
    assert result.reasoning == result.decision.reasoning
    assert result.decision == AdaptiveEnhancer().decide(result.measurements)


# ------------------------------------------------- preservation of the original

@pytest.mark.parametrize("degrade", [
    lambda s: s,
    ImageDegrader.reduce_contrast,
    ImageDegrader.gaussian_blur,
    ImageDegrader.reduce_brightness,
])
def test_input_and_original_are_preserved(scene, degrade):
    image = degrade(scene)
    before = image.copy()

    result = AdaptiveEnhancer().process(image)

    np.testing.assert_array_equal(image, before)            # input untouched
    np.testing.assert_array_equal(result.original, before)  # original kept
    assert result.image.shape == image.shape
    assert result.image.dtype == np.uint8
    assert not np.shares_memory(result.original, image)
    assert not np.shares_memory(result.image, image)
    assert not np.shares_memory(result.image, result.original)


def test_no_enhancement_returns_an_identical_copy(scene):
    result = AdaptiveEnhancer().process(scene)

    assert result.action == Enhancement.NONE
    np.testing.assert_array_equal(result.image, scene)
    assert not np.shares_memory(result.image, scene)


def test_dimensions_preserved_when_measurement_downscales(scene):
    """Large images are measured at 640 px but processed at full size."""
    large = np.tile(scene, (4, 4, 1))  # 960 x 1280
    result = AdaptiveEnhancer().process(large)

    assert result.measurements.scale == pytest.approx(0.5)
    assert result.original.shape == result.image.shape == large.shape


def test_matching_crops_from_original_and_enhanced(scene):
    """Same bounding box gives aligned crops of identical size."""
    result = AdaptiveEnhancer().process(ImageDegrader.reduce_contrast(scene))
    x1, y1, x2, y2 = 40, 30, 200, 150

    original_crop = result.original[y1:y2, x1:x2]
    enhanced_crop = result.image[y1:y2, x1:x2]

    assert original_crop.shape == enhanced_crop.shape == (120, 160, 3)
    assert not np.array_equal(original_crop, enhanced_crop)


def test_modifying_result_does_not_affect_input(scene):
    image = scene.copy()
    result = AdaptiveEnhancer().process(image)

    result.image[:] = 0
    result.original[:] = 0

    np.testing.assert_array_equal(image, scene)


def test_process_is_deterministic(scene):
    image = ImageDegrader.gaussian_blur(scene)
    first = AdaptiveEnhancer().process(image)
    second = AdaptiveEnhancer().process(image)

    assert first.decision == second.decision
    np.testing.assert_array_equal(first.image, second.image)


def test_uses_supplied_analyzer_policy(scene):
    native = AdaptiveEnhancer(analyzer=ImageQualityAnalyzer(max_long_side=None))
    large = np.tile(scene, (4, 4, 1))

    assert native.process(large).measurements.scale == 1.0
