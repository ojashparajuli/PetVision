"""Small, reproducible PetVision demo; no training or research outputs are changed.

Run from the repository root: python -m scripts.presentation_experiment
Add unusual images: python -m scripts.presentation_experiment --image photo.jpg \
    --output runs/presentation_demo/unusual_photo
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.petvision_pipeline import PetVisionPipeline
from src.preprocessing.image_degrader import ImageDegrader


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = [ROOT / "data/samples" / name for name in
                  ("test.jpg", "cat.png", "mixed_pets.png")]
FAMILIES = {
    "darkness": [1.0, .60, .35, .15, .04],
    "blur": [0, 11, 31, 61, 101],  # zero means unmodified
    "noise": [0, 15, 35, 65, 100],  # Gaussian standard deviation, 8-bit levels
    "low_contrast": [1.0, .60, .30, .15, .05],
}
IOU_THRESHOLD = .30
FIELDNAMES = [
    "image", "family", "severity", "parameter", "arm", "anchor_id",
    "match_status", "detected", "anchor_species", "species", "iou_to_anchor",
    "detection_confidence", "bbox", "breed_predictions", "classification_error",
    "enhancement_action", "brightness", "contrast", "laplacian_variance",
    "noise_sigma", "processing_time_ms", "annotated_image", "comparison_image",
]


def degrade(image, family, severity, image_index):
    """Use fixed, documented severities and deterministic independent noise."""
    parameter = FAMILIES[family][severity]
    if severity == 0:
        return image.copy(), parameter
    if family == "darkness":
        return ImageDegrader.reduce_brightness(image, parameter), parameter
    if family == "blur":
        return ImageDegrader.gaussian_blur(image, parameter), parameter
    if family == "noise":
        rng = np.random.default_rng([2026, image_index, severity])
        return ImageDegrader.add_gaussian_noise(image, rng, parameter), parameter
    # Offset preserves approximate midtone brightness as contrast falls.
    beta = (1 - parameter) * 128
    return ImageDegrader.reduce_contrast(image, parameter, beta), parameter


def box_iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    a = (left[2] - left[0]) * (left[3] - left[1])
    b = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (a + b - intersection) if a + b > intersection else 0.0


def match_anchors(anchors, detections, threshold=IOU_THRESHOLD):
    """One-to-one spatial match, independent of species to reveal class flips."""
    candidates = sorted(
        ((box_iou(a["bbox"], d["bbox"]), ai, di)
         for ai, a in enumerate(anchors) for di, d in enumerate(detections)),
        reverse=True,
    )
    matched, used = {}, set()
    for iou, ai, di in candidates:
        if iou < threshold:
            break
        if ai not in matched and di not in used:
            matched[ai] = (di, iou)
            used.add(di)
    return matched, [di for di in range(len(detections)) if di not in used]


def save_jpeg(path, image):
    """Downsize only presentation output, never inference input."""
    h, w = image.shape[:2]
    scale = min(1.0, 1200 / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 84]):
        raise OSError(f"Could not save {path}")


def draw_detections(image, detections, anchors, matched, extras, title):
    out = image.copy()
    labels = {di: f"A{ai + 1}" for ai, (di, _) in matched.items()}
    labels.update({di: "extra" for di in extras})
    for di, detection in enumerate(detections):
        x1, y1, x2, y2 = detection["bbox"]
        color = (40, 185, 40) if detection["species"] == "dog" else (220, 120, 30)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        label = (f"{labels[di]} {detection['species']} "
                 f"{detection['detection_confidence']:.2f}")
        cv2.putText(out, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .75, color, 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 35), (25, 25, 25), -1)
    cv2.putText(out, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                .70, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def thumbnail(image, width=350, height=250):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, round(w * scale)),
                                 max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    tile = np.full((height, width, 3), 245, np.uint8)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return tile


def comparison_sheet(original, levels, family, path):
    headers = ["Original", "Degraded", "Adaptive YOLO input"]
    rows = []
    for severity, (degraded, enhanced, action, parameter) in enumerate(levels):
        tiles = [thumbnail(im) for im in (original, degraded, enhanced)]
        label = np.full((34, 1050, 3), 38, np.uint8)
        cv2.putText(label, f"Level {severity} | {family} = {parameter} | action: {action}",
                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .67,
                    (255, 255, 255), 2, cv2.LINE_AA)
        rows.extend((label, np.concatenate(tiles, axis=1)))
    heading = np.full((40, 1050, 3), 245, np.uint8)
    for col, name in enumerate(headers):
        cv2.putText(heading, name, (12 + 350 * col, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .72, (25, 25, 25), 2, cv2.LINE_AA)
    save_jpeg(path, np.concatenate([heading, *rows], axis=0))


def confidence_plot(rows, anchors, image_name, family, path):
    fig, (ax, presence) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1]})
    colors = plt.cm.tab10.colors
    for ai, anchor in enumerate(anchors):
        for arm, linestyle in (("standard", "--"), ("adaptive", "-")):
            selected = [r for r in rows if r["anchor_id"] == f"A{ai + 1}"
                        and r["arm"] == arm and r["family"] == family]
            selected.sort(key=lambda r: r["severity"])
            xs = [r["severity"] for r in selected]
            ys = [float(r["detection_confidence"]) if r["detected"] else np.nan
                  for r in selected]
            ax.plot(xs, ys, marker="o", linestyle=linestyle, color=colors[ai % 10],
                    label=f"A{ai + 1} {anchor['species']} {arm}")
            presence.plot(xs, [int(r["detected"]) for r in selected],
                          marker="o", linestyle=linestyle, color=colors[ai % 10],
                          alpha=.8)
    ax.set(title=f"{image_name}: {family.replace('_', ' ')}",
           ylabel="YOLO detection confidence", ylim=(0, 1.05))
    ax.grid(alpha=.25)
    if anchors:
        ax.legend(fontsize=8, ncol=2, loc="lower left")
    else:
        ax.text(.5, .5, "No original-image cat/dog anchors",
                ha="center", va="center", transform=ax.transAxes)
    presence.set(xlabel="Degradation severity (0 = original)",
                 ylabel="Detected", ylim=(-.15, 1.15), yticks=[0, 1], xticks=range(5))
    presence.grid(alpha=.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def result_row(image_name, family, severity, parameter, arm, anchor_id,
               status, anchor_species, detection, iou, result, annotated, comparison):
    quality = result["image_quality"]
    return {
        "image": image_name, "family": family, "severity": severity,
        "parameter": parameter, "arm": arm, "anchor_id": anchor_id,
        "match_status": status, "detected": int(detection is not None),
        "anchor_species": anchor_species,
        "species": detection["species"] if detection else "",
        "iou_to_anchor": round(iou, 4) if iou is not None else "",
        "detection_confidence": detection["detection_confidence"] if detection else "",
        "bbox": json.dumps(detection["bbox"]) if detection else "",
        "breed_predictions": json.dumps(detection["breed_predictions"]) if detection else "",
        "classification_error": detection.get("classification_error", "") if detection else "",
        "enhancement_action": result["enhancement_action"],
        "brightness": quality["brightness"], "contrast": quality["contrast"],
        "laplacian_variance": quality["laplacian_variance"],
        "noise_sigma": quality["noise_sigma"],
        "processing_time_ms": round(result["processing_time_ms"], 2),
        "annotated_image": str(annotated), "comparison_image": str(comparison),
    }


def save_case_panel(output, left_row, right_row, left_label, right_label, path):
    left = cv2.imread(str(output / left_row["annotated_image"]))
    right = cv2.imread(str(output / right_row["annotated_image"]))
    if left is None or right is None:
        raise OSError("An annotated case image could not be read")
    header = np.full((65, 1200, 3), 38, np.uint8)
    for x, label in ((15, left_label), (615, right_label)):
        cv2.putText(header, label, (x, 43), cv2.FONT_HERSHEY_SIMPLEX,
                    .83, (255, 255, 255), 2, cv2.LINE_AA)
    panel = np.concatenate([header, np.concatenate([
        thumbnail(left, 600, 450), thumbnail(right, 600, 450)], axis=1)], axis=0)
    save_jpeg(output / path, panel)


def write_summary(rows, anchors_by_image, output):
    paired = {}
    for row in rows:
        if row["anchor_id"] and row["match_status"] != "extra":
            key = (row["image"], row["family"], row["severity"], row["anchor_id"])
            paired.setdefault(key, {})[row["arm"]] = row
    recoveries, losses, gains, drops, unchanged = [], [], [], [], 0
    for key, arms in paired.items():
        if len(arms) != 2:
            continue
        base, adaptive = arms["standard"], arms["adaptive"]
        if adaptive["detected"] and not base["detected"]:
            recoveries.append((key, base, adaptive))
        elif base["detected"] and not adaptive["detected"]:
            losses.append((key, base, adaptive))
        elif base["detected"] and adaptive["detected"]:
            delta = float(adaptive["detection_confidence"]) - float(base["detection_confidence"])
            if abs(delta) < 1e-6:
                unchanged += 1
            else:
                (gains if delta > 0 else drops).append((abs(delta), key, base, adaptive))
    gains.sort(reverse=True)
    drops.sort(reverse=True)
    showcase = [("recovered", *case) for case in recoveries[:2]]
    showcase += [("lost", *case) for case in losses[:2]]
    showcase += [("confidence_gain", *case[1:]) for case in gains[:2]]
    showcase += [("confidence_drop", *case[1:]) for case in drops[:2]]
    case_lines = []
    for n, (kind, key, base, adaptive) in enumerate(showcase, 1):
        b = "missing" if not base["detected"] else f"{float(base['detection_confidence']):.3f}"
        a = "missing" if not adaptive["detected"] else f"{float(adaptive['detection_confidence']):.3f}"
        path = Path("cases") / f"{n:02d}_{kind}_{key[0]}_{key[1]}_{key[2]}_{key[3]}.jpg"
        save_case_panel(output, base, adaptive, f"STANDARD: {b}",
                        f"ADAPTIVE ({adaptive['enhancement_action']}): {a}", path)
        case_lines.append(f"- **{kind.replace('_', ' ')}:** {key[0]}, {key[1]} level {key[2]}, "
                          f"{key[3]}: standard {b}, adaptive {a}; action "
                          f"{adaptive['enhancement_action']}. [Panel]({path.as_posix()})")
    scenarios = {(r["image"], r["family"], r["severity"]): r["enhancement_action"]
                 for r in rows if r["arm"] == "adaptive"}
    actions = {action: sum(chosen == action for chosen in scenarios.values())
               for action in ("none", "clahe", "sharpen")}
    detected = {arm: sum(r["detected"] for r in rows if r["arm"] == arm
                         and r["anchor_id"] and r["match_status"] != "extra")
                for arm in ("standard", "adaptive")}
    failure_lines = []
    for image_name in sorted(anchors_by_image):
        anchors = anchors_by_image[image_name]
        for family in FAMILIES:
            for ai, anchor in enumerate(anchors, 1):
                for arm in ("standard", "adaptive"):
                    sequence = sorted((r for r in rows if r["image"] == image_name
                                       and r["family"] == family and r["anchor_id"] == f"A{ai}"
                                       and r["arm"] == arm), key=lambda r: r["severity"])
                    missing = [r["severity"] for r in sequence if not r["detected"]]
                    if missing:
                        failure_lines.append(f"- {image_name} {family} A{ai} ({anchor['species']}), "
                                             f"{arm}: first missing at level {missing[0]}; "
                                             f"missing at levels {missing}.")
    breed_changes, species_changes = [], []
    for key, arms in paired.items():
        if key[2] == 0:
            continue
        for arm, row in arms.items():
            if not row["detected"] or not row["breed_predictions"]:
                continue
            reference = paired[(key[0], key[1], 0, key[3])][arm]
            if not reference["breed_predictions"]:
                continue
            if row["species"] != reference["species"]:
                species_changes.append((key, arm, reference["species"], row["species"]))
            old = json.loads(reference["breed_predictions"])[0]["breed"]
            new = json.loads(row["breed_predictions"])[0]["breed"]
            if old != new:
                breed_changes.append((key, arm, old, new))
    first_flip = next((item for item in species_changes if item[1] == "standard"), None)
    if first_flip:
        key, arm, old, new = first_flip
        original_row = paired[(key[0], key[1], 0, key[3])][arm]
        changed_row = paired[key][arm]
        path = Path("cases") / f"species_flip_{key[0]}_{key[1]}_L{key[2]}_{key[3]}.jpg"
        save_case_panel(output, original_row, changed_row,
                        f"ORIGINAL: {old}", f"LEVEL {key[2]}: {new}", path)
        case_lines.append(f"- **species flip:** {key[0]}, {key[1]} level {key[2]}, "
                          f"{key[3]} changed from {old} to {new}. [Panel]({path.as_posix()})")
    first_loss = next((row for row in rows if row["match_status"] == "missing"
                       and row["arm"] == "standard"), None)
    if first_loss:
        key = (first_loss["image"], first_loss["family"],
               first_loss["severity"], first_loss["anchor_id"])
        original_row = paired[(key[0], key[1], 0, key[3])]["standard"]
        path = Path("cases") / f"detection_lost_{key[0]}_{key[1]}_L{key[2]}_{key[3]}.jpg"
        save_case_panel(output, original_row, first_loss,
                        f"ORIGINAL: {float(original_row['detection_confidence']):.3f}",
                        f"LEVEL {key[2]}: NO MATCH", path)
        case_lines.append(f"- **detection lost:** {key[0]}, {key[1]} level {key[2]}, "
                          f"{key[3]} has no matched YOLO detection. [Panel]({path.as_posix()})")
    image_count = len(anchors_by_image)
    text = ["# Presentation experiment findings", "",
            f"These are actual model predictions on {image_count} input "
            f"image{'s' if image_count != 1 else ''} and synthetic degradations. "
            "The original-image YOLO detections are tracking anchors, not ground-truth labels. "
            "A missing detection has no confidence value. This small demo does not estimate mAP or breed accuracy.", "",
            f"Original-image anchors: {sum(len(v) for v in anchors_by_image.values())} "
            f"across {image_count} image{'s' if image_count != 1 else ''}.",
            f"Matched anchor detections across all scenario/arm comparisons: "
            f"standard {detected['standard']}, adaptive {detected['adaptive']}.",
            f"Adaptive actions across {len(scenarios)} image conditions: {actions}.",
            f"Adaptive-only recoveries: {len(recoveries)}; standard-only detections: {len(losses)}. "
            f"Both detected with higher adaptive confidence: {len(gains)}; "
            f"with lower adaptive confidence: {len(drops)}; unchanged: {unchanged}.",
            f"Top breed label changes relative to each original-image arm: {len(breed_changes)} "
            "matched predictions (repeated originals across families excluded).", "",
            f"Species label changes relative to original-image anchors: {len(species_changes)} "
            "matched predictions. A species change also routes the crop to a different breed model.", "",
            "## Detection limits in this five-level sweep", "",
            *(failure_lines or (["No original-image cat/dog anchors; loss tracking is unavailable."]
                                if not any(anchors_by_image.values())
                                else ["No tracked original-image animal disappeared at the tested levels."])), "",
            "## Example species label changes", "",
            *([f"- {k[0]} {k[1]} level {k[2]} {k[3]}, {arm}: {old} to {new}."
               for k, arm, old, new in species_changes[:6]]
              or ["No species label changes among matched predictions."]), "",
            "## Example top breed label changes", "",
            *([f"- {k[0]} {k[1]} level {k[2]} {k[3]}, {arm}: {old} to {new}."
               for k, arm, old, new in breed_changes[:6]]
              or ["No top breed label changes among matched predictions."]), "",
            "Breed softmax scores are model confidence, not calibrated probabilities of correctness. "
            "Species/breed changes are observations, not proof of true identity.", "",
            "## Cases worth showing", "", *(case_lines or ["No detection differences or confidence changes found."]), "",
            "## Reproduction", "",
            "With the project virtual environment active, run "
            "`python -m scripts.presentation_experiment` from the repository root, "
            "with the local YOLO, cat and dog checkpoints described in docs/petvision_pipeline.md. "
            "Use `--image PATH --output NEW_DIRECTORY` for an unusual image. "
            "Existing nonempty output directories are never overwritten.", ""]
    (output / "findings.md").write_text("\n".join(text), encoding="utf-8")


def run(images, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    originals = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 8:
            raise ValueError(f"Invalid or unreadable image: {image_path}")
        originals.append((image_path, image))
    pipeline = PetVisionPipeline()
    output.mkdir(parents=True, exist_ok=True)
    rows, anchors_by_image = [], {}
    for image_index, (image_path, original) in enumerate(originals):
        name = f"{image_index + 1:02d}_{image_path.stem}"
        anchors = pipeline.predict(original, adaptive_enhancement=False)["detections"]
        anchors_by_image[name] = anchors
        print(f"{name}: {len(anchors)} original-image anchors", flush=True)
        for family in FAMILIES:
            levels = []
            family_rows = []
            comparison = Path("comparisons") / f"{name}_{family}.jpg"
            for severity in range(5):
                degraded, parameter = degrade(original, family, severity, image_index)
                base = pipeline.predict(degraded, adaptive_enhancement=False)
                adaptive = pipeline.predict(degraded, adaptive_enhancement=True)
                enhanced_result = pipeline.enhancer.process(degraded)
                assert enhanced_result.action.value == adaptive["enhancement_action"]
                levels.append((degraded, enhanced_result.image,
                               adaptive["enhancement_action"], parameter))
                for arm, result, pixels in (("standard", base, degraded),
                                            ("adaptive", adaptive, enhanced_result.image)):
                    detections = result["detections"]
                    matched, extras = match_anchors(anchors, detections)
                    annotated = Path("annotated") / f"{name}_{family}_L{severity}_{arm}.jpg"
                    title = f"{name} | {family} L{severity} | {arm} | {result['enhancement_action']}"
                    save_jpeg(output / annotated,
                              draw_detections(pixels, detections, anchors, matched, extras, title))
                    for ai, anchor in enumerate(anchors):
                        di, iou = matched[ai] if ai in matched else (None, None)
                        row = result_row(name, family, severity, parameter, arm,
                                         f"A{ai + 1}", "matched" if di is not None else "missing",
                                         anchor["species"], detections[di] if di is not None else None,
                                         iou, result, annotated, comparison)
                        rows.append(row)
                        family_rows.append(row)
                    for di in extras:
                        row = result_row(name, family, severity, parameter, arm, "",
                                         "extra", "", detections[di], None, result,
                                         annotated, comparison)
                        rows.append(row)
                        family_rows.append(row)
                    if not anchors and not detections:
                        row = result_row(name, family, severity, parameter, arm, "",
                                         "no_detections", "", None, None, result,
                                         annotated, comparison)
                        rows.append(row)
                        family_rows.append(row)
            comparison_sheet(original, levels, family, output / comparison)
            confidence_plot(family_rows, anchors, name, family,
                            output / "graphs" / f"{name}_{family}.png")
            print(f"  {family}: complete", flush=True)
    with (output / "detections.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, anchors_by_image, output)
    (output / "experiment_config.json").write_text(json.dumps({
        "images": [str(path.resolve()) for path, _ in originals],
        "families": FAMILIES, "noise_seed": 2026,
        "iou_threshold": IOU_THRESHOLD, "anchor_source": "standard YOLO on original image",
        "breed_crop": "degraded image before adaptive enhancement",
        "inference_image_size": "original pixels; output JPEG only is downscaled",
    }, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} CSV rows to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", type=Path,
                        help="Image to test; repeat for several. Defaults to dog, cat, mixed samples.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/presentation_demo",
                        help="New or empty output directory; never overwrites nonempty directories.")
    args = parser.parse_args()
    output = args.output
    if args.output == ROOT / "runs/presentation_demo" and output.exists() \
            and any(output.iterdir()):
        output = output / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run(args.image or DEFAULT_IMAGES, output)


if __name__ == "__main__":
    main()
