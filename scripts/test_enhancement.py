from pathlib import Path

import cv2

from src.preprocessing.image_enhancer import ImageEnhancer


input_dir = Path("data/degraded")
output_dir = Path("data/enhanced")
output_dir.mkdir(parents=True, exist_ok=True)

for image_path in sorted(input_dir.glob("*.png")):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    name = image_path.stem

    if name.endswith("_dark"):
        enhanced = ImageEnhancer.gamma_correction(
            image, gamma=2.5
        )

    elif name.endswith("_low_contrast"):
        enhanced = ImageEnhancer.clahe(image)

    elif name.endswith("_noisy"):
        enhanced = ImageEnhancer.denoise(image)

    elif name.endswith("_blurred"):
        enhanced = ImageEnhancer.sharpen(image)

    else:
        continue

    output_path = output_dir / f"{name}_enhanced.png"

    if cv2.imwrite(str(output_path), enhanced):
        print(f"Enhanced: {image_path.name}")
    else:
        print(f"Failed to save: {output_path}")