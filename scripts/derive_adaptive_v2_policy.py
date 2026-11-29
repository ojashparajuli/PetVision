"""Derive the V2 quality gates from original development images only.

This script deliberately accepts an image directory, not a generated-variant
directory or an evaluation result.  It never loads detector outputs.  The
default path is the original PetVision development image partition.

Example (CPU-only):
    .venv/Scripts/python -m scripts.derive_adaptive_v2_policy \
        --images data/coco/images --output runs/adaptive_enhancement_v2/selected_policy.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.adaptive_enhancer_v2 import EnhancementV2Thresholds
from src.preprocessing.image_quality import ImageQualityAnalyzer


def image_files(directory):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in Path(directory).iterdir()
                  if p.is_file() and p.suffix.lower() in extensions)


def measure_original_development(images, split_path=None):
    allowed = None
    if split_path is not None and Path(split_path).is_file():
        import csv
        with Path(split_path).open(newline="") as file:
            allowed = {row["image"] for row in csv.DictReader(file)
                       if row.get("split") == "development"}
    analyzer = ImageQualityAnalyzer()
    rows = []
    for path in image_files(images):
        if allowed is not None and path.stem not in allowed:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode development image: {path}")
        m = analyzer.measure(image)
        sharpness = m.laplacian_variance / max(m.contrast ** 2, 1e-12)
        relative_noise = m.noise_sigma / max(m.contrast, 1e-12)
        rows.append({"path": str(path), "brightness": m.brightness,
                     "contrast": m.contrast, "sharpness": sharpness,
                     "relative_noise": relative_noise})
    if not rows:
        raise ValueError(f"No images found in {images}")
    return rows


def derive_policy(rows):
    """Choose conservative lower-tail gates, with no detector/test evidence."""
    brightness = np.array([r["brightness"] for r in rows])
    contrast = np.array([r["contrast"] for r in rows])
    sharpness = np.array([r["sharpness"] for r in rows])
    relative_noise = np.array([r["relative_noise"] for r in rows])
    # Percentiles are intentionally conservative: only unusually poor images
    # are eligible, and V2's ambiguity margin rejects boundary cases.
    params = EnhancementV2Thresholds(
        dark_brightness=max(40.0, float(np.percentile(brightness, 10))),
        low_contrast=max(10.0, float(np.percentile(contrast, 2))),
        blur_sharpness=max(0.001, float(np.percentile(sharpness, 2))),
        max_relative_noise=max(0.05, float(np.percentile(relative_noise, 95))),
    )
    return params, {
        "source": "original development partition only",
        "images": len(rows),
        "percentiles": {"brightness": 10, "contrast": 2,
                        "sharpness": 2, "relative_noise": 95},
        "min_contrast": "fixed safety floor",
        "ambiguity_margin": params.ambiguity_margin,
        "intensity": {"clahe_clip_limit": params.clahe_clip_limit,
                       "sharpen_amount": params.sharpen_amount},
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("data/coco/images"))
    parser.add_argument("--split", type=Path,
                        default=Path("runs/adaptive_enhancement/split.csv"),
                        help="existing source split; only development rows are used")
    parser.add_argument("--output", type=Path,
                        default=Path("runs/adaptive_enhancement_v2/selected_policy.json"))
    args = parser.parse_args(argv)
    rows = measure_original_development(args.images, args.split)
    params, provenance = derive_policy(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"policy": "adaptive_v2",
                                       "thresholds": params.__dict__,
                                       "provenance": provenance}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "thresholds": params.__dict__,
                      "images": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
