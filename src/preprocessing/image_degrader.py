import cv2
import numpy as np


class ImageDegrader:
    """Synthetic image degradations used in the robustness experiments.

    Default parameters match scripts/generate_degraded_images.py so that
    results stay comparable with the original five-image experiment.
    """

    @staticmethod
    def reduce_brightness(image, factor=0.25):
        if not 0 < factor <= 1:
            raise ValueError("Brightness factor must be in (0, 1]")

        return (image.astype(np.float32) * factor).astype(np.uint8)

    @staticmethod
    def reduce_contrast(image, alpha=0.4, beta=60):
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    @staticmethod
    def add_gaussian_noise(image, rng, sigma=25):
        if sigma < 0:
            raise ValueError("Noise sigma must be non-negative")

        noise = rng.normal(0, sigma, image.shape)

        return np.clip(
            image.astype(np.float32) + noise, 0, 255
        ).astype(np.uint8)

    @staticmethod
    def gaussian_blur(image, kernel_size=21):
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Kernel size must be a positive odd integer")

        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
