import json
from pathlib import Path
from collections import Counter
from PIL import Image

DATA_DIR = Path("data/coco")
LABEL_DIR = DATA_DIR / "labels"
IMAGE_DIR = DATA_DIR / "images"

LABEL_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {
    17: 15,  # Cat
    18: 16   # Dog
}

with open(DATA_DIR / "selected_annotations.json") as file:
    annotations = json.load(file)

counts = Counter()
negative_images = 0

for record in annotations:
    width = record["width"]
    height = record["height"]

    image_path = IMAGE_DIR / record["file_name"]

    with Image.open(image_path) as image:
        if image.size != (width, height):
            raise ValueError(f"Dimension mismatch: {image_path}")

    labels = []

    for obj in record["objects"]:
        class_id = CLASS_MAP[obj["category_id"]]

        x, y, w, h = obj["bbox"]

        x1 = max(0, min(width, x))
        y1 = max(0, min(height, y))
        x2 = max(0, min(width, x + w))
        y2 = max(0, min(height, y + h))

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box: {image_path}")

        center_x = (x1 + x2) / (2 * width)
        center_y = (y1 + y2) / (2 * height)

        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height

        labels.append(
            f"{class_id} {center_x:.6f} "
            f"{center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

        counts[class_id] += 1

    label_path = LABEL_DIR / (
        Path(record["file_name"]).stem + ".txt"
    )

    label_path.write_text("\n".join(labels))

    if not labels:
        negative_images += 1

print("Dataset conversion complete.")
print(f"Total images: {len(annotations)}")
print(f"Cat annotations: {counts[15]}")
print(f"Dog annotations: {counts[16]}")
print(f"Negative images: {negative_images}")
print(f"Label files: {len(list(LABEL_DIR.glob('*.txt')))}")