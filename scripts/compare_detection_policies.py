"""Compare standard YOLO, adaptive V1, and adaptive V2 on one image partition.

The script never selects policy parameters from detector results.  It uses the
already-derived V1 defaults and V2 defaults/policy file, and evaluates exactly
the image directory supplied by the caller.  GPU evaluation requires the
explicit ``--run-gpu`` switch.

Example (do not run until GPU is authorized):
    .venv/Scripts/python -m scripts.compare_detection_policies \
      --images data/coco/images --labels data/coco/labels \
      --model models/yolo11n.pt --output runs/policy_comparison \
      --device 0 --run-gpu
"""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer
from src.preprocessing.adaptive_enhancer_v2 import AdaptiveEnhancerV2, EnhancementV2Thresholds


ARMS = ("standard", "adaptive_v1", "adaptive_v2")


class StatsCapture:
    """Capture Ultralytics per-image matching stats for AP bootstrap CIs."""

    def __init__(self, model):
        self.stats = None
        self.files = None
        model.add_callback("on_val_batch_end", self.batch_end)
        model.add_callback("on_val_end", self.val_end)

    def batch_end(self, validator):
        self.stats = {key: list(value) for key, value in validator.metrics.stats.items()}

    def val_end(self, validator):
        self.files = [Path(f).stem for f in validator.dataloader.dataset.im_files]

    def per_image(self):
        if self.files is None or len(self.files) != len(self.stats["tp"]):
            raise RuntimeError("Ultralytics per-image stats do not match images")
        return {stem: {key: value[i] for key, value in self.stats.items()}
                for i, stem in enumerate(self.files)}


def map_from(per_image, stems):
    from ultralytics.utils.metrics import ap_per_class
    stats = {key: np.concatenate([per_image[stem][key] for stem in stems], 0)
             for key in ("tp", "conf", "pred_cls", "target_cls")}
    if len(stats["target_cls"]) == 0:
        return np.nan, np.nan
    ap = ap_per_class(stats["tp"], stats["conf"], stats["pred_cls"],
                      stats["target_cls"])[5]
    return float(ap[:, 0].mean()), float(ap.mean())


def bootstrap_map_ci(per_image, resamples=200, seed=42):
    stems = sorted(per_image)
    rng = np.random.default_rng(seed)
    values = np.array([map_from(per_image,
                                [stems[i] for i in rng.integers(0, len(stems), len(stems))])
                       for _ in range(resamples)])
    return np.percentile(values, [2.5, 97.5], axis=0)


def image_files(directory):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in Path(directory).iterdir()
                  if p.is_file() and p.suffix.lower() in extensions)


def prepare_arm_images(images, root, v2_thresholds=None):
    """Create one temporary image tree; labels remain referenced by the caller."""
    enhancers = {"standard": None, "adaptive_v1": AdaptiveEnhancer(),
                 "adaptive_v2": AdaptiveEnhancerV2(v2_thresholds)}
    timings = {arm: [] for arm in ARMS}
    counts = {arm: 0 for arm in ARMS}
    for source in image_files(images):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {source}")
        for arm in ARMS:
            target = root / arm / "images" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if enhancers[arm] is None:
                output = image
                timings[arm].append(0.0)
            else:
                start = time.perf_counter()
                result = enhancers[arm].process(image)
                timings[arm].append((time.perf_counter() - start) * 1000)
                output = result.image
                if result.action.value != "none":
                    counts[arm] += 1
            if not cv2.imwrite(str(target), output):
                raise IOError(f"Could not write temporary image: {target}")
    return timings, counts


def write_dataset_yaml(root, labels, names):
    # Ultralytics accepts absolute paths and a shared label tree by symlink/copy.
    # The caller populates labels under root to keep validation self-contained.
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for label in Path(labels).iterdir():
        if label.is_file():
            shutil.copy2(label, root / "labels" / label.name)
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    name_lines = "\n".join(f"  {i}: {name}" for i, name in enumerate(names))
    (root / "dataset.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images\nval: images\n"
        f"names:\n{name_lines}\n")


def _iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_left = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    area_right = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    return intersection / (area_left + area_right - intersection) \
        if area_left + area_right - intersection else 0.0


def _image_stats(predictions, label_path, width, height):
    truths = []
    if label_path.is_file():
        for line in label_path.read_text().splitlines():
            cls, cx, cy, w, h = map(float, line.split()[:5])
            truths.append((int(cls), ((cx - w / 2) * width, (cy - h / 2) * height,
                                      (cx + w / 2) * width, (cy + h / 2) * height)))
    candidates = []
    for result in predictions:
        boxes = result.boxes
        for box, cls in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist()):
            candidates.append((int(cls), box))
    used = set()
    tp = 0
    for truth_cls, truth_box in truths:
        matches = [(i, _iou(truth_box, box)) for i, (cls, box) in enumerate(candidates)
                   if i not in used and cls == truth_cls]
        if matches and max(matches, key=lambda pair: pair[1])[1] >= 0.5:
            used.add(max(matches, key=lambda pair: pair[1])[0])
            tp += 1
    return tp, (len(candidates) - tp) + (len(truths) - tp)


def paired_effects(model, temp_root, images, labels, device):
    stats = {arm: [] for arm in ARMS}
    import torch

    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for source in image_files(images):
        for arm in ARMS:
            path = temp_root / arm / "images" / source.name
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            synchronize()
            start = time.perf_counter()
            predictions = model.predict(source=image, conf=0.25, iou=0.7,
                                        device=device, verbose=False)
            synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            h, w = image.shape[:2]
            tp, error = _image_stats(
                predictions, Path(labels) / f"{source.stem}.txt", w, h)
            stats[arm].append({"tp": tp, "error": error,
                               "latency_ms": elapsed_ms})
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--v2-policy", type=Path, required=True,
                        help="frozen JSON from derive_adaptive_v2_policy.py")
    parser.add_argument("--run-gpu", action="store_true",
                        help="required acknowledgement before model inference")
    args = parser.parse_args(argv)
    if not args.run_gpu:
        raise SystemExit("GPU evaluation is disabled. Re-run with --run-gpu after authorization.")
    if not args.images.is_dir() or not args.labels.is_dir() or not args.model.is_file():
        raise SystemExit("--images, --labels, and --model must be existing explicit paths")
    files = image_files(args.images)
    if not files:
        raise SystemExit("No images found")
    args.output.mkdir(parents=True, exist_ok=True)

    # Importing Ultralytics is delayed until the explicit run switch is present.
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    document = json.loads(args.v2_policy.read_text())
    if document.get("policy") != "adaptive_v2" or \
            document.get("provenance", {}).get("source") != \
            "original development partition only":
        raise SystemExit("V2 policy provenance is not development-only")
    policy_bytes = args.v2_policy.read_bytes()
    policy_sha256 = hashlib.sha256(policy_bytes).hexdigest()
    v2_thresholds = EnhancementV2Thresholds(**document["thresholds"])
    with tempfile.TemporaryDirectory(prefix="petvision_policy_") as temp:
        temp_root = Path(temp)
        timings, changed = prepare_arm_images(args.images, temp_root, v2_thresholds)
        rows = []
        for arm in ARMS:
            arm_root = temp_root / arm
            write_dataset_yaml(arm_root, args.labels, model.names)
            capture = StatsCapture(model)
            metrics = model.val(data=str(arm_root / "dataset.yaml"), split="val",
                                imgsz=640, batch=16, conf=args.conf,
                                iou=0.7, classes=[15, 16], device=args.device,
                                workers=0, plots=False,
                                project=str((args.output / "ultralytics").resolve()),
                                name=arm,
                                verbose=False)
            ap_lower, ap_upper = bootstrap_map_ci(capture.per_image())
            precision = float(metrics.box.mp)
            recall = float(metrics.box.mr)
            rows.append({"arm": arm, "mAP50": float(metrics.box.map50),
                         "mAP50-95": float(metrics.box.map),
                         "precision": precision, "recall": recall,
                         "F1": 2 * precision * recall / (precision + recall)
                         if precision + recall else 0.0,
                         "mAP50_ci95_lower": float(ap_lower[0]),
                         "mAP50_ci95_upper": float(ap_upper[0]),
                         "mAP50-95_ci95_lower": float(ap_lower[1]),
                         "mAP50-95_ci95_upper": float(ap_upper[1]),
                         "enhanced_images": changed[arm],
                         "enhancement_frequency": changed[arm] / len(files),
                         "latency_mean_ms": sum(timings[arm]) / len(files),
                         "latency_p95_ms": sorted(timings[arm])[int(.95 * (len(files)-1))]})
        stats = paired_effects(model, temp_root, args.images, args.labels,
                               args.device)
        for row in rows:
            if row["arm"] == "standard":
                row["recovered_detections"] = 0
                row["harmed_detections"] = 0
                row["recovered_images"] = 0
                row["harmed_images"] = 0
            else:
                arm_stats = stats[row["arm"]]
                baseline = stats["standard"]
                row["recovered_detections"] = sum(
                    max(0, arm_stats[i]["tp"] - baseline[i]["tp"])
                    for i in range(len(files)))
                row["harmed_detections"] = sum(
                    max(0, baseline[i]["tp"] - arm_stats[i]["tp"])
                    for i in range(len(files)))
                row["recovered_images"] = sum(
                    arm_stats[i]["error"] < baseline[i]["error"]
                    for i in range(len(files)))
                row["harmed_images"] = sum(
                    arm_stats[i]["error"] > baseline[i]["error"]
                    for i in range(len(files)))
            row["detector_latency_mean_ms"] = sum(
                x["latency_ms"] for x in stats[row["arm"]]) / len(files)
            row["detector_latency_p95_ms"] = sorted(
                x["latency_ms"] for x in stats[row["arm"]])[int(.95 * (len(files)-1))]
        if hashlib.sha256(args.v2_policy.read_bytes()).hexdigest() != policy_sha256:
            raise RuntimeError("V2 policy changed during evaluation")
        (args.output / "comparison.json").write_text(json.dumps(
            {"arms": rows, "images": len(files), "images_path": str(args.images),
             "labels_path": str(args.labels), "model_path": str(args.model),
             "device": args.device, "policy_selection": "original development only",
             "v2_policy_sha256": policy_sha256},
            indent=2) + "\n")
        with (args.output / "comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {args.output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
