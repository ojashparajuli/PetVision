import cv2
import numpy as np


class ImageEnhancer:

    @staticmethod
    def gamma_correction(image, gamma=1.5):
        if gamma <= 0:
            raise ValueError("Gamma must be positive")

        inverse_gamma = 1.0 / gamma

        table = np.array([
            ((i / 255.0) ** inverse_gamma) * 255
            for i in range(256)
        ]).astype("uint8")

        return cv2.LUT(image, table)

    @staticmethod
    def clahe(image, clip_limit=2.0):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(8, 8)
        )

        # Only lightness changes: equalize a contiguous copy of L and write
        # it back in place, instead of splitting and re-merging all three
        # channels (same pixels, two fewer full-image passes).
        lab[:, :, 0] = clahe.apply(np.ascontiguousarray(lab[:, :, 0]))

        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def denoise(image):
        return cv2.fastNlMeansDenoisingColored(
            image, None, 10, 10, 7, 21
        )

    @staticmethod
    def sharpen(image):
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        return cv2.filter2D(image, -1, kernel)