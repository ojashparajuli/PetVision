"""Generate degraded and enhanced variants of the selected COCO pet dataset.

Each condition gets its own Ultralytics-compatible folder:

    data/coco_variants/<condition>/
        images/        PNG images (lossless, original dimensions)
        labels/        YOLO labels copied unchanged from data/coco/labels
        dataset.yaml   config for model.val(data=...)

Degradation and enhancement parameters match the earlier five-image
experiment (scripts/generate_degraded_images.py, scripts/test_enhancement.py).

Usage (from the repository root):
    python -m scripts.generate_coco_variants
    python -m scripts.generate_coco_variants --overwrite
    python -m scripts.generate_coco_variants --verify-only
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.preprocessing.image_degrader import ImageDegrader
from src.preprocessing.image_enhancer import ImageEnhancer


SOURCE_DIR = Path("data/coco")
OUTPUT_DIR = Path("data/coco_variants")
SEED = 42
PET_CLASSES = {15, 16}  # cat, dog

# Previous-experiment parameters
GAMMA = 2.5

# degradation name -> (degrade fn, enhanced condition name, enhance fn)
CONDITIONS = {
    "dark": (
        ImageDegrader.reduce_brightness,
        "dark_gamma",
        lambda img: ImageEnhancer.gamma_correction(img, gamma=GAMMA),
    ),
    "low_contrast": (
        ImageDegrader.reduce_contrast,
        "low_contrast_clahe",
        ImageEnhancer.clahe,
    ),
    "noisy": (
        None,  # needs a per-image RNG, handled in degrade()
        "noisy_denoised",
        ImageEnhancer.denoise,
    ),
    "blurred": (
        ImageDegrader.gaussian_blur,
        "blurred_sharpened",
        ImageEnhancer.sharpen,
    ),
}

ALL_CONDITIONS = [
    name
    for degraded, (_, enhanced, _) in CONDITIONS.items()
    for name in (degraded, enhanced)
]


def degrade(name, image, image_id, seed):
    if name == "noisy":
        # Per-image seed: reproducible and independent of processing order
        rng = np.random.default_rng([seed, image_id])
        return ImageDegrader.add_gaussian_noise(image, rng)

    return CONDITIONS[name][0](image)


def load_records(source_dir):
    with open(source_dir / "selected_annotations.json") as file:
        return json.load(file)


def write_dataset_yaml(condition_dir, names):
    config = {
        "path": condition_dir.resolve().as_posix(),
        "train": "images",
        "val": "images",
        "nc": len(names),
        "names": names,
    }

    with open(condition_dir / "dataset.yaml", "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def prepare_output(output_dir, source_dir, overwrite):
    output, source = output_dir.resolve(), source_dir.resolve()

    # Refuse to write inside the source, or to delete one of its ancestors
    if output == source or source in output.parents or \
            output in source.parents:
        raise ValueError(
            "Output directory must not be, contain, or be inside the source dataset"
        )

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output_dir} already exists; use --overwrite to regenerate"
            )
        shutil.rmtree(output_dir)

    for condition in ALL_CONDITIONS:
        (output_dir / condition / "images").mkdir(parents=True)
        (output_dir / condition / "labels").mkdir(parents=True)


def generate(source_dir, output_dir, seed, overwrite):
    records = load_records(source_dir)

    with open(source_dir / "dataset.yaml") as file:
        names = yaml.safe_load(file)["names"]

    prepare_output(output_dir, source_dir, overwrite)

    for index, record in enumerate(records, start=1):
        image_path = source_dir / "images" / record["file_name"]
        label_path = source_dir / "labels" / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise IOError(f"Could not read {image_path}")

        for degraded_name, (_, enhanced_name, enhance) in CONDITIONS.items():
            degraded = degrade(degraded_name, image, record["image_id"], seed)
            enhanced = enhance(degraded)

            for name, result in ((degraded_name, degraded),
                                 (enhanced_name, enhanced)):
                condition_dir = output_dir / name
                out_path = condition_dir / "images" / f"{image_path.stem}.png"

                if not cv2.imwrite(str(out_path), result):
                    raise IOError(f"Failed to save {out_path}")

                shutil.copyfile(
                    label_path,
                    condition_dir / "labels" / label_path.name
                )

        print(f"[{index}/{len(records)}] {record['file_name']}")

    for condition in ALL_CONDITIONS:
        write_dataset_yaml(output_dir / condition, names)


def summarize_labels(label_dir):
    counts = Counter()
    negatives = 0

    for label_path in label_dir.glob("*.txt"):
        rows = [l.split() for l in label_path.read_text().splitlines() if l]

        if not rows:
            negatives += 1

        for row in rows:
            counts[int(row[0])] += 1

    return counts, negatives


def verify(source_dir, output_dir):
    records = load_records(source_dir)
    expected_stems = {Path(r["file_name"]).stem for r in records}
    expected_sizes = {
        Path(r["file_name"]).stem: (r["width"], r["height"])
        for r in records
    }
    source_counts, source_negatives = summarize_labels(source_dir / "labels")

    print(
        f"\nSource: {len(records)} images, cats={source_counts[15]}, "
        f"dogs={source_counts[16]}, negatives={source_negatives}\n"
    )

    header = (
        f"{'condition':<20}{'images':>7}{'labels':>7}{'cats':>6}"
        f"{'dogs':>6}{'neg':>5}  status"
    )
    print(header)
    print("-" * len(header))

    all_ok = True

    for condition in ALL_CONDITIONS:
        condition_dir = output_dir / condition
        image_files = sorted((condition_dir / "images").glob("*.png"))
        label_files = sorted((condition_dir / "labels").glob("*.txt"))

        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}

        problems = []

        if len(image_files) != len(records):
            problems.append(f"{len(image_files)} images")
        if len(label_files) != len(records):
            problems.append(f"{len(label_files)} labels")
        if image_stems != expected_stems or label_stems != expected_stems:
            problems.append("file names do not match source")

        for image_path in image_files:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                problems.append(f"unreadable {image_path.name}")
                continue
            height, width = image.shape[:2]
            if (width, height) != expected_sizes.get(image_path.stem):
                problems.append(f"size mismatch {image_path.name}")

        for label_path in label_files:
            source_label = source_dir / "labels" / label_path.name
            if label_path.read_bytes() != source_label.read_bytes():
                problems.append(f"label differs {label_path.name}")

        counts, negatives = summarize_labels(condition_dir / "labels")

        if set(counts) - PET_CLASSES:
            problems.append(f"unexpected classes {set(counts) - PET_CLASSES}")
        if counts != source_counts or negatives != source_negatives:
            problems.append("annotation counts differ")

        yaml_path = condition_dir / "dataset.yaml"
        if not yaml_path.exists():
            problems.append("missing dataset.yaml")
        else:
            with open(yaml_path) as file:
                config = yaml.safe_load(file)
            if Path(config["path"]).resolve() != condition_dir.resolve() or \
                    config["names"].get(15) != "cat" or \
                    config["names"].get(16) != "dog":
                problems.append("invalid dataset.yaml")

        status = "OK" if not problems else "FAIL: " + "; ".join(problems[:3])
        all_ok &= not problems

        print(
            f"{condition:<20}{len(image_files):>7}{len(label_files):>7}"
            f"{counts[15]:>6}{counts[16]:>6}{negatives:>5}  {status}"
        )

    print("\nVerification", "passed" if all_ok else "FAILED")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true",
                        help="delete and regenerate an existing output folder")
    parser.add_argument("--verify-only", action="store_true",
                        help="only verify an existing output folder")
    args = parser.parse_args()

    if not args.verify_only:
        generate(args.source, args.output, args.seed, args.overwrite)

    sys.exit(0 if verify(args.source, args.output) else 1)


if __name__ == "__main__":
    main()
