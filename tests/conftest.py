import numpy as np
import pytest


@pytest.fixture
def image():
    """Small non-square BGR uint8 image (H=48, W=64) with varied content."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
