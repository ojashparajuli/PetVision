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

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l)

        enhanced_lab = cv2.merge((enhanced_l, a, b))

        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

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