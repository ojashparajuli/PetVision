import cv2
import numpy as np
import pytest


@pytest.fixture
def image():
    """Small non-square BGR uint8 image (H=48, W=64) with varied content."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)


@pytest.fixture
def scene():
    """Structured, noise-free BGR scene (240x320): gradient, shapes, stripes."""
    height, width = 240, 320
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)

    base = 60 + 120 * x / width + 12 * np.sin(x / 2.5) * (y > 160)
    image = np.dstack([base, base * 0.9, base * 0.8])
    cv2.rectangle(image, (40, 40), (140, 120), (210, 190, 170), -1)
    cv2.circle(image, (230, 110), 45, (30, 50, 80), -1)

    return np.clip(image, 0, 255).round().astype(np.uint8)
