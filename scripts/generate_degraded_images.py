from pathlib import Path

import cv2
import numpy as np


input_dir = Path("data/samples")
output_dir = Path("data/degraded")
output_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

for image_path in input_dir.iterdir():

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    name = image_path.stem

    # Low brightness
    dark = (image.astype(np.float32) * 0.25).astype(np.uint8)

    # Low contrast
    low_contrast = cv2.convertScaleAbs(
        image, alpha=0.4, beta=60
    )

    # Gaussian noise
    noise = rng.normal(0, 25, image.shape)

    noisy = np.clip(
        image.astype(np.float32) + noise, 0, 255
    ).astype(np.uint8)

    # Gaussian blur
    blurred = cv2.GaussianBlur(image, (21, 21), 0)

    # Save degraded images
    cv2.imwrite(str(output_dir / f"{name}_dark.png"), dark)

    cv2.imwrite(str(output_dir / f"{name}_low_contrast.png"),
                low_contrast)

    cv2.imwrite(str(output_dir / f"{name}_noisy.png"), noisy)

    cv2.imwrite(str(output_dir / f"{name}_blurred.png"), blurred)

    print(f"Generated 4 degraded images for {image_path.name}")