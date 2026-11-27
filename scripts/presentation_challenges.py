"""Qualitative challenge-image demo using the existing PetVision pipeline.

Run from the repository root with the project environment:
    .venv/Scripts/python -m scripts.presentation_challenges
No degradation sweep is run. A nonempty output directory is never overwritten.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.presentation_experiment import box_iou, match_anchors, save_jpeg, thumbnail
from src.petvision_pipeline import PetVisionPipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/challenge_samples"
DEFAULT_OUTPUT = ROOT / "runs/presentation_demo/challenges"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ["image", "mode", "detection_index", "species", "bbox",
          "detection_confidence", "breed_1", "breed_1_percent", "breed_2",
          "breed_2_percent", "breed_3", "breed_3_percent", "breed_predictions",
          "classification_error", "brightness", "contrast", "laplacian_variance",
          "noise_sigma", "measured_width", "measured_height", "scale", "enhancement_action",
          "processing_time_ms", "annotated_image", "comparison_image", "change_reason"]


def text_box(image, text, x, y, color, scale=.9):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, scale, 2)
    x = max(2, min(x, image.shape[1] - width - 12))
    y = max(height + 12, min(y, image.shape[0] - baseline - 7))
    cv2.rectangle(image, (x - 4, y - height - 8),
                  (x + width + 7, y + baseline + 6), (25, 25, 25), -1)
    cv2.putText(image, text, (x, y), font, scale, color, 2, cv2.LINE_AA)


def annotate(image, result, mode):
    out = image.copy()
    action = result["enhancement_action"]
    header = f"{mode.upper()} | action: {action} | {len(result['detections'])} detections"
    cv2.rectangle(out, (0, 0), (out.shape[1], 51), (25, 25, 25), -1)
    cv2.putText(out, header, (15, 37), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA)
    for index, detection in enumerate(result["detections"], 1):
        x1, y1, x2, y2 = detection["bbox"]
        color = (60, 220, 75) if detection["species"] == "dog" else (250, 170, 45)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 4)
        name = f"{index} {detection['species']} {detection['detection_confidence']:.2f}"
        text_box(out, name, x1, y1 - 12 if y1 > 90 else y1 + 37, color)
    if not result["detections"]:
        text_box(out, "NO CAT/DOG DETECTED", 20, 100, (255, 255, 255), 1.1)
    return out


def change_reasons(standard, adaptive):
    """Describe observed output differences, with spatial one-to-one matching."""
    left, right = standard["detections"], adaptive["detections"]
    matched, extra = match_anchors(left, right)
    reasons = []
    if len(left) != len(right):
        reasons.append(f"detection count {len(left)} to {len(right)}")
    if len(matched) < len(left) or extra:
        reasons.append("spatial detection match changed")
    for li, (ri, iou) in matched.items():
        a, b = left[li], right[ri]
        if a["species"] != b["species"]:
            reasons.append(f"species {a['species']} to {b['species']}")
        delta = b["detection_confidence"] - a["detection_confidence"]
        if abs(delta) >= .01:
            reasons.append(f"detection confidence {delta:+.3f}")
        if iou < .95:
            reasons.append(f"box IoU {iou:.2f}")
        a_breeds, b_breeds = a["breed_predictions"], b["breed_predictions"]
        if a_breeds and b_breeds:
            if a_breeds[0]["breed"] != b_breeds[0]["breed"]:
                reasons.append("top breed label changed")
            elif abs(a_breeds[0]["confidence_percent"] -
                     b_breeds[0]["confidence_percent"]) >= 5:
                reasons.append("top breed score changed by at least 5 points")
    return list(dict.fromkeys(reasons))


def display_summary(result):
    detections = result["detections"]
    if not detections:
        return "No cat/dog detection"
    parts = []
    for detection in detections[:2]:
        text = f"{detection['species']} {detection['detection_confidence']:.2f}"
        breeds = detection["breed_predictions"]
        if breeds:
            text += f" | {breeds[0]['breed']} {breeds[0]['confidence_percent']:.0f}%"
        parts.append(text)
    if len(detections) > 2:
        parts.append(f"+{len(detections) - 2} more")
    return "; ".join(parts)


def contact_page(items, path, title):
    """Two challenge images per 1800x900 slide page, with three readable columns."""
    canvas = np.full((90 + len(items) * 425, 1800, 3), 245, np.uint8)
    cv2.rectangle(canvas, (0, 0), (1800, 70), (32, 32, 32), -1)
    cv2.putText(canvas, title, (22, 49), cv2.FONT_HERSHEY_SIMPLEX,
                1.25, (255, 255, 255), 2, cv2.LINE_AA)
    for row_index, item in enumerate(items):
        y0 = 80 + row_index * 425
        name, original_path, standard_path, adaptive_path, standard, adaptive = item
        cv2.rectangle(canvas, (0, y0), (1800, y0 + 43), (58, 58, 58), -1)
        cv2.putText(canvas, name, (18, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2, cv2.LINE_AA)
        for col, (label, path_image, footer) in enumerate((
            ("ORIGINAL", original_path, "Input image"),
            ("STANDARD YOLO", standard_path, display_summary(standard)),
            (f"ADAPTIVE: {adaptive['enhancement_action']}", adaptive_path,
             display_summary(adaptive)),
        )):
            x = col * 600
            cv2.putText(canvas, label, (x + 14, y0 + 74), cv2.FONT_HERSHEY_SIMPLEX,
                        .82, (28, 28, 28), 2, cv2.LINE_AA)
            image = cv2.imread(str(path_image))
            if image is None:
                raise OSError(f"Could not read {path_image}")
            canvas[y0 + 84:y0 + 354, x + 5:x + 595] = thumbnail(image, 590, 270)
            # A compact footer is useful at slide scale; full top three are in CSV.
            while cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX,
                                  .56, 2)[0][0] > 575:
                footer = footer[:-4] + "..."
            cv2.putText(canvas, footer, (x + 10, y0 + 381),
                        cv2.FONT_HERSHEY_SIMPLEX, .56, (28, 28, 28), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not write {path}")


def prediction_rows(name, mode, result, annotated, comparison, reasons):
    quality = result["image_quality"]
    detections = result["detections"] or [None]
    for index, detection in enumerate(detections, 1):
        breeds = detection["breed_predictions"] if detection else []
        row = {"image": name, "mode": mode,
               "detection_index": index if detection else "",
               "species": detection["species"] if detection else "",
               "bbox": json.dumps(detection["bbox"]) if detection else "",
               "detection_confidence": detection["detection_confidence"] if detection else "",
               "breed_predictions": json.dumps(breeds),
               "classification_error": detection.get("classification_error", "")
               if detection else "", "enhancement_action": result["enhancement_action"],
               "processing_time_ms": round(result["processing_time_ms"], 2),
               "annotated_image": str(annotated), "comparison_image": str(comparison),
               "change_reason": "; ".join(reasons)}
        for metric in ("brightness", "contrast", "laplacian_variance", "noise_sigma",
                       "measured_width", "measured_height", "scale"):
            row[metric] = quality[metric]
        for n in range(3):
            row[f"breed_{n + 1}"] = breeds[n]["breed"] if len(breeds) > n else ""
            row[f"breed_{n + 1}_percent"] = (
                breeds[n]["confidence_percent"] if len(breeds) > n else "")
        yield row


def run(input_dir, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    paths = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found in {input_dir}")
    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 8:
            raise ValueError(f"Invalid or unreadable image: {path}")
        images.append((path, image))
    pipeline = PetVisionPipeline()
    output.mkdir(parents=True, exist_ok=True)
    records, contact_items, image_summaries = [], [], []
    for path, original in images:
        name = path.stem
        standard = pipeline.predict(original, adaptive_enhancement=False)
        adaptive = pipeline.predict(original, adaptive_enhancement=True)
        enhanced = pipeline.enhancer.process(original)
        if enhanced.action.value != adaptive["enhancement_action"]:
            raise RuntimeError(f"Enhancement action mismatch for {path}")
        standard_path = Path("annotated") / f"{name}_standard.jpg"
        adaptive_path = Path("annotated") / f"{name}_adaptive.jpg"
        save_jpeg(output / standard_path, annotate(original, standard, "standard"))
        save_jpeg(output / adaptive_path, annotate(enhanced.image, adaptive, "adaptive"))
        reasons = change_reasons(standard, adaptive)
        comparison = Path("comparisons") / f"{name}_standard_vs_adaptive.jpg" if reasons else Path("")
        if reasons:
            contact_page([(name, path, output / standard_path, output / adaptive_path,
                           standard, adaptive)], output / comparison,
                         f"Result changed | {name}")
        for mode, result, annotated in (("standard", standard, standard_path),
                                        ("adaptive", adaptive, adaptive_path)):
            records.extend(prediction_rows(name, mode, result, annotated,
                                           comparison if reasons else "", reasons))
        contact_items.append((name, path, output / standard_path, output / adaptive_path,
                              standard, adaptive))
        image_summaries.append({"image": name, "standard_count": len(standard["detections"]),
                                "adaptive_count": len(adaptive["detections"]),
                                "action": adaptive["enhancement_action"],
                                "change_reasons": reasons,
                                "standard": standard, "adaptive": adaptive})
        print(f"{name}: standard {len(standard['detections'])}, adaptive "
              f"{len(adaptive['detections'])}, action {adaptive['enhancement_action']}"
              f"; {', '.join(reasons) or 'no material output change'}", flush=True)
    for start in range(0, len(contact_items), 2):
        page = start // 2 + 1
        contact_page(contact_items[start:start + 2],
                     output / f"contact_sheet_page_{page:02d}.jpg",
                     f"PetVision challenge images | {page}/{(len(contact_items) + 1) // 2}")
    # One full index sheet is convenient for browsing; slide pages retain large labels.
    index = np.concatenate([cv2.imread(str(output / f"contact_sheet_page_{page:02d}.jpg"))
                            for page in range(1, (len(contact_items) + 1) // 2 + 1)], axis=0)
    if not cv2.imwrite(str(output / "contact_sheet_overview.jpg"), index,
                       [cv2.IMWRITE_JPEG_QUALITY, 86]):
        raise OSError("Could not write contact sheet overview")
    with (output / "challenge_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    (output / "results.json").write_text(json.dumps(image_summaries, indent=2,
                                                    allow_nan=False), encoding="utf-8")
    return image_summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
