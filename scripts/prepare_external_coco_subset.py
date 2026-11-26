"""Prepare a separate COCO val2017 evaluation subset that shares no source
image with the 192 images used to develop the enhancement policy.

Selection follows scripts/prepare_coco_dataset.py (same dataset, same
grouping, crowd pet annotations excluded, JPEG quality 95, same label
conversion), restricted to val2017 images NOT in data/coco:

    cats_only 40, dogs_only 40, mixed (all remaining), negative 20

val2017 is used, not train2017, because YOLO11n was trained on COCO
train2017. These images are independent of our policy development but are
part of the standard COCO validation benchmark the pretrained model was
evaluated (not trained) on.

Outputs (data/coco_external/, ignored by Git):
    images/                    JPEG images
    labels/                    YOLO labels (cat=15, dog=16; empty for negatives)
    selected_annotations.json  same format as data/coco/selected_annotations.json
    dataset.yaml               Ultralytics config (80 COCO class names)

Usage (from the repository root):
    python -m scripts.prepare_external_coco_subset
"""

import json
import random
from collections import Counter
from pathlib import Path

import yaml
from datasets import load_dataset
from PIL import Image


DATASET = "srishti-kaushik/COCO-2017"
DEVELOPMENT_DIR = Path("data/coco")
OUTPUT_DIR = Path("data/coco_external")
SEED = 42

TARGETS = {"cats_only": 40, "dogs_only": 40, "mixed": 20, "negative": 20}
CLASS_MAP = {17: 15, 18: 16}  # COCO category id -> YOLO class id


def group_of(categories):
    if categories == {17, 18}:
        return "mixed"
    if categories == {17}:
        return "cats_only"
    if categories == {18}:
        return "dogs_only"
    return "negative"


def scan(excluded_ids):
    groups = {name: [] for name in TARGETS}
    annotations = load_dataset(DATASET, "instances_val2017", split="train",
                               streaming=True)

    for sample in annotations:
        pets = [o for o in sample["objects"] if o["category_id"] in CLASS_MAP]

        if any(o["iscrowd"] for o in pets) or sample["image_id"] in excluded_ids:
            continue

        groups[group_of({o["category_id"] for o in pets})].append({
            "image_id": sample["image_id"],
            "file_name": sample["file_name"],
            "width": sample["width"],
            "height": sample["height"],
            "objects": [{"category_id": o["category_id"], "bbox": o["bbox"]}
                        for o in pets],
        })
    return groups


def select(groups):
    rng = random.Random(SEED)
    selected = []
    for name, target in TARGETS.items():
        pool = sorted(groups[name], key=lambda r: r["image_id"])
        chosen = rng.sample(pool, min(target, len(pool)))
        selected.extend(sorted(chosen, key=lambda r: r["image_id"]))
        print(f"{name}: {len(pool)} available, {len(chosen)} selected")
    return selected


def download(selected):
    (OUTPUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    wanted = {r["image_id"]: r for r in selected
              if not (OUTPUT_DIR / "images" / r["file_name"]).exists()}

    if wanted:
        images = load_dataset(DATASET, "images_val2017", split="train",
                              streaming=True)
        for sample in images:
            record = wanted.pop(sample["image_id"], None)
            if record is None:
                continue
            sample["image"].convert("RGB").save(
                OUTPUT_DIR / "images" / record["file_name"], quality=95)
            if not wanted:
                break

    if wanted:
        raise RuntimeError(f"Missing images: {sorted(wanted)}")


def to_yolo_line(obj, width, height):
    x, y, w, h = obj["bbox"]
    x1, y1 = max(0, min(width, x)), max(0, min(height, y))
    x2, y2 = max(0, min(width, x + w)), max(0, min(height, y + h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid box {obj['bbox']}")
    return (f"{CLASS_MAP[obj['category_id']]} {(x1 + x2) / (2 * width):.6f} "
            f"{(y1 + y2) / (2 * height):.6f} {(x2 - x1) / width:.6f} "
            f"{(y2 - y1) / height:.6f}")


def write_labels(selected):
    label_dir = OUTPUT_DIR / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    for record in selected:
        with Image.open(OUTPUT_DIR / "images" / record["file_name"]) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Dimension mismatch: {record['file_name']}")
        lines = [to_yolo_line(o, record["width"], record["height"])
                 for o in record["objects"]]
        (label_dir / f"{Path(record['file_name']).stem}.txt").write_text(
            "\n".join(lines))


def write_yaml():
    with open(DEVELOPMENT_DIR / "dataset.yaml") as file:
        names = yaml.safe_load(file)["names"]
    with open(OUTPUT_DIR / "dataset.yaml", "w") as file:
        yaml.safe_dump({"path": OUTPUT_DIR.resolve().as_posix(),
                        "train": "images", "val": "images",
                        "nc": len(names), "names": names},
                       file, sort_keys=False)


def verify(selected, excluded_ids):
    ids = [r["image_id"] for r in selected]
    names = [r["file_name"] for r in selected]

    # Explicit checks (not assert, which python -O would skip)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image ids in the external subset")
    overlap = set(ids) & excluded_ids
    if overlap:
        raise ValueError(f"Overlap with development images: {sorted(overlap)}")
    if set(names) & {p.name for p in (DEVELOPMENT_DIR / "images").glob("*.jpg")}:
        raise ValueError("File names overlap with development images")
    for folder, pattern in (("images", "*.jpg"), ("labels", "*.txt")):
        found = len(list((OUTPUT_DIR / folder).glob(pattern)))
        if found != len(selected):
            raise ValueError(f"{folder}: expected {len(selected)}, found {found}")

    counts = Counter(CLASS_MAP[o["category_id"]]
                     for r in selected for o in r["objects"])
    groups = Counter(group_of({o["category_id"] for o in r["objects"]})
                     for r in selected)
    print(f"\nSelected {len(selected)} images {dict(groups)}; "
          f"cat boxes {counts[15]}, dog boxes {counts[16]}; "
          f"overlap with development images: 0")


def main():
    with open(DEVELOPMENT_DIR / "selected_annotations.json") as file:
        excluded_ids = {r["image_id"] for r in json.load(file)}

    selected = select(scan(excluded_ids))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "selected_annotations.json", "w") as file:
        json.dump(selected, file, indent=2)

    download(selected)
    write_labels(selected)
    write_yaml()
    verify(selected, excluded_ids)


if __name__ == "__main__":
    main()
