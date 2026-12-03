import numpy as np
import pytest

from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer
from src.preprocessing.adaptive_enhancer_v2 import (
    AdaptiveEnhancerV2, EnhancementV2, EnhancementV2Thresholds,
)
from src.preprocessing.image_quality import QualityMeasurements


def m(brightness=120, contrast=50, sharpness=.05, noise=1):
    return QualityMeasurements(brightness, contrast, sharpness * contrast ** 2,
                               noise, 100, 100, 1.0)


def test_v1_is_a_distinct_unchanged_policy():
    assert AdaptiveEnhancer().decide(m(120, 24, .03)).action.value == "clahe"
    assert AdaptiveEnhancerV2().decide(m(120, 24, .03)).action is EnhancementV2.NONE


def test_v2_requires_strong_unambiguous_signal():
    policy = AdaptiveEnhancerV2()
    assert policy.decide(m(120, 24, .05)).action is EnhancementV2.NONE
    assert policy.decide(m(120, 10, .05)).action is EnhancementV2.CLAHE
    assert policy.decide(m(120, 50, .005)).action is EnhancementV2.SHARPEN


@pytest.mark.parametrize("quality", [m(40, 10, .05), m(120, 10, .05, 2)])
def test_v2_refuses_dark_or_noisy_images(quality):
    assert AdaptiveEnhancerV2().decide(quality).action is EnhancementV2.NONE


def test_v2_preserves_shape_dtype_and_input():
    image = np.full((32, 40, 3), 100, dtype=np.uint8)
    original = image.copy()
    result = AdaptiveEnhancerV2().process(image)
    assert result.image.shape == image.shape
    assert result.image.dtype == image.dtype
    assert np.array_equal(image, original)


def test_v2_threshold_validation():
    with pytest.raises(ValueError):
        EnhancementV2Thresholds(ambiguity_margin=1)


def _low_contrast_image():
    rng = np.random.default_rng(4)
    return rng.integers(100, 140, (96, 128, 3)).astype(np.uint8)


def test_clahe_strength_is_independent_of_sharpen_amount():
    image = _low_contrast_image()
    default = AdaptiveEnhancerV2()._clahe(image)
    assert np.array_equal(
        default, AdaptiveEnhancerV2(EnhancementV2Thresholds(sharpen_amount=1.0))._clahe(image))
    assert not np.array_equal(
        default, AdaptiveEnhancerV2(EnhancementV2Thresholds(clahe_blend=1.0))._clahe(image))


def test_clahe_blend_must_be_a_weight():
    with pytest.raises(ValueError):
        EnhancementV2Thresholds(clahe_blend=1.5)
