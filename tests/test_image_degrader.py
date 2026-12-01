import cv2
import numpy as np
import pytest

from src.preprocessing.image_degrader import ImageDegrader


DEGRADATIONS = {
    "brightness": ImageDegrader.reduce_brightness,
    "contrast": ImageDegrader.reduce_contrast,
    "noise": lambda img: ImageDegrader.add_gaussian_noise(
        img, np.random.default_rng(42)
    ),
    "blur": ImageDegrader.gaussian_blur,
}


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_preserves_shape_and_dtype(image, name):
    result = DEGRADATIONS[name](image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_does_not_modify_input(image, name):
    original = image.copy()

    DEGRADATIONS[name](image)

    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_returns_new_array(image, name):
    assert not np.shares_memory(DEGRADATIONS[name](image), image)


# Defaults must match the original five-image experiment
# (scripts/generate_degraded_images.py) so results stay comparable.

def test_brightness_default_matches_previous_experiment(image):
    expected = (image.astype(np.float32) * 0.25).astype(np.uint8)

    np.testing.assert_array_equal(
        ImageDegrader.reduce_brightness(image), expected
    )


def test_contrast_default_matches_previous_experiment(image):
    expected = cv2.convertScaleAbs(image, alpha=0.4, beta=60)

    np.testing.assert_array_equal(
        ImageDegrader.reduce_contrast(image), expected
    )


def test_noise_default_matches_previous_experiment(image):
    noise = np.random.default_rng(42).normal(0, 25, image.shape)
    expected = np.clip(image.astype(np.float32) + noise, 0, 255) \
        .astype(np.uint8)

    result = ImageDegrader.add_gaussian_noise(image, np.random.default_rng(42))

    np.testing.assert_array_equal(result, expected)


def test_blur_default_matches_previous_experiment(image):
    expected = cv2.GaussianBlur(image, (21, 21), 0)

    np.testing.assert_array_equal(ImageDegrader.gaussian_blur(image), expected)


def test_noise_is_deterministic_for_same_seed(image):
    first = ImageDegrader.add_gaussian_noise(image, np.random.default_rng(7))
    second = ImageDegrader.add_gaussian_noise(image, np.random.default_rng(7))

    np.testing.assert_array_equal(first, second)


def test_noise_differs_for_different_seeds(image):
    first = ImageDegrader.add_gaussian_noise(image, np.random.default_rng(1))
    second = ImageDegrader.add_gaussian_noise(image, np.random.default_rng(2))

    assert not np.array_equal(first, second)


def test_noise_per_image_seed_is_order_independent(image):
    """generate_coco_variants seeds each image with [seed, image_id]."""
    other = np.flipud(image).copy()

    a_first = ImageDegrader.add_gaussian_noise(
        image, np.random.default_rng([42, 1]))
    ImageDegrader.add_gaussian_noise(other, np.random.default_rng([42, 2]))
    a_again = ImageDegrader.add_gaussian_noise(
        image, np.random.default_rng([42, 1]))

    np.testing.assert_array_equal(a_first, a_again)


def test_zero_sigma_noise_is_identity(image):
    result = ImageDegrader.add_gaussian_noise(
        image, np.random.default_rng(0), sigma=0
    )

    np.testing.assert_array_equal(result, image)


def test_brightness_reduces_mean(image):
    assert ImageDegrader.reduce_brightness(image).mean() < image.mean()


def test_contrast_reduces_spread(image):
    assert ImageDegrader.reduce_contrast(image).std() < image.std()


def test_blur_reduces_high_frequency_content(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.cvtColor(
        ImageDegrader.gaussian_blur(image), cv2.COLOR_BGR2GRAY
    )

    assert cv2.Laplacian(blurred, cv2.CV_64F).var() < \
        cv2.Laplacian(gray, cv2.CV_64F).var()


@pytest.mark.parametrize("factor", [0, -0.5, 1.5])
def test_invalid_brightness_factor(image, factor):
    with pytest.raises(ValueError):
        ImageDegrader.reduce_brightness(image, factor=factor)


@pytest.mark.parametrize("kernel_size", [0, 4, -3])
def test_invalid_blur_kernel(image, kernel_size):
    with pytest.raises(ValueError):
        ImageDegrader.gaussian_blur(image, kernel_size=kernel_size)


def test_invalid_noise_sigma(image):
    with pytest.raises(ValueError):
        ImageDegrader.add_gaussian_noise(
            image, np.random.default_rng(0), sigma=-1
        )
