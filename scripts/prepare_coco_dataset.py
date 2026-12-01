import json
import random
from pathlib import Path
from datasets import load_dataset

DATASET = "srishti-kaushik/COCO-2017"
OUTPUT_DIR = Path("data/coco")

annotations = load_dataset(
    DATASET,
    "instances_val2017",
    split="train",
    streaming=True
)

groups = {
    "cats_only": [],
    "dogs_only": [],
    "mixed": [],
    "negative": []
}

print("Scanning COCO annotations...")

for sample in annotations:
    pets = [
        obj for obj in sample["objects"]
        if obj["category_id"] in [17, 18]
    ]

    if any(obj["iscrowd"] for obj in pets):
        continue

    categories = {obj["category_id"] for obj in pets}

    record = {
        "image_id": sample["image_id"],
        "file_name": sample["file_name"],
        "width": sample["width"],
        "height": sample["height"],
        "objects": [
            {
                "category_id": obj["category_id"],
                "bbox": obj["bbox"]
            }
            for obj in pets
        ]
    }

    if categories == {17, 18}:
        groups["mixed"].append(record)
    elif categories == {17}:
        groups["cats_only"].append(record)
    elif categories == {18}:
        groups["dogs_only"].append(record)
    else:
        groups["negative"].append(record)

targets = {
    "cats_only": 80,
    "dogs_only": 80,
    "mixed": 20,
    "negative": 20
}

random.seed(42)
selected = []

for group, target in targets.items():
    available = groups[group]
    count = min(target, len(available))
    chosen = random.sample(available, count)

    selected.extend(chosen)

    print(
        f"{group}: {len(available)} available, "
        f"{count} selected"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "selected_annotations.json"

with open(output_file, "w") as file:
    json.dump(selected, file, indent=2)

print(f"\nTotal selected: {len(selected)}")
print(f"Annotations saved to: {output_file}")