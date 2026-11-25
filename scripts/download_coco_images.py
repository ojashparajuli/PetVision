import json
from pathlib import Path
from datasets import load_dataset

DATASET = "srishti-kaushik/COCO-2017"
OUTPUT_DIR = Path("data/coco/images")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open("data/coco/selected_annotations.json") as file:
    annotations = json.load(file)

selected = {
    record["image_id"]: record
    for record in annotations
}

remaining = {
    image_id
    for image_id, record in selected.items()
    if not (OUTPUT_DIR / record["file_name"]).exists()
}

total = len(selected)

print(f"Total required: {total}")
print(f"Already downloaded: {total - len(remaining)}")

if remaining:
    dataset = load_dataset(
        DATASET,
        "images_val2017",
        split="train",
        streaming=True
    )

    for sample in dataset:
        image_id = sample["image_id"]

        if image_id not in remaining:
            continue

        image = sample["image"].convert("RGB")
        filename = selected[image_id]["file_name"]

        image.save(
            OUTPUT_DIR / filename,
            quality=95
        )

        remaining.remove(image_id)

        print(
            f"[{total - len(remaining)}/{total}] "
            f"Saved {filename}"
        )

        if not remaining:
            break

print(f"\nDownloaded: {total - len(remaining)}/{total}")
print(f"Missing: {len(remaining)}")
print(f"Images saved to: {OUTPUT_DIR}")