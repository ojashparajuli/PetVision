"""Evaluate whether AdaptiveEnhancer improves YOLO11n detection.

Thresholds are frozen: the script refuses to run unless EnhancementThresholds()
equals runs/adaptive_enhancement/selected_policy.json.

Subsets (reported separately, never pooled):
    internal_validation  the 58 validation source images of the policy split
                         (data/coco). Already explored during development, so
                         this is an internal check, not an independent test.
    external             100 COCO val2017 images not among the 192 development
                         images (data/coco_external, see
                         scripts/prepare_external_coco_subset.py). Independent
                         of policy development, but part of the standard COCO
                         benchmark the pretrained model was evaluated on.

Conditions (parameters fixed before any evaluation):
    original
    dark, low_contrast, noisy, blurred        same parameters as the robustness
                                              experiment (both subsets)
    mild_dark, mild_low_contrast,
    mild_noisy, mild_blurred                  weaker versions (external only)
    low_light (dark + noise), hazy (low
    contrast + blur), motion_noise (blur +
    noise)                                    combined problems (external only)

Arms per condition:
    none       degraded image as-is
    adaptive   AdaptiveEnhancer.process() with the frozen default thresholds
    reference  the known enhancement for the applied degradation(s)
               (dark -> gamma 2.5, low contrast -> CLAHE, noise -> denoise,
               blur -> sharpen; combined conditions apply them in reverse
               order). For "original" the reference is no enhancement.

YOLO settings are those of scripts/evaluate_coco_robustness.py (VAL_ARGS)
except plots=False (plots do not affect the metrics). Differences between arms
are given with paired bootstrap 95% CIs (images resampled with replacement,
same resample for both arms), recomputed from Ultralytics' own per-image
matching statistics. Per-image effects of adaptive enhancement are measured
with YOLODetector at its deployment confidence (0.25), IoU >= 0.5, same class.

Images (data/adaptive_evaluation/, ignored by Git):
    <subset>/<condition>/<arm>/images/<stem>.png   lossless, original size
    <subset>/<condition>/<arm>/labels/<stem>.txt   unchanged source labels
Every arm of an image has identical dimensions and labels, so boxes and crops
stay aligned between original/degraded and enhanced images (checked for every
image). Conditions are processed one at a time and their images deleted after
evaluation to limit disk use; everything is deterministic and regenerable.
Pass --keep-images to keep them (about 2 GB).

Results (runs/adaptive_evaluation/):
    results.csv              one row per subset x condition x arm
    comparison.csv           adaptive/reference vs none, with bootstrap CIs
    decisions.csv            per-image adaptive decisions, timings, image paths
                             (none_image / adaptive_image point into
                             data/adaptive_evaluation/, which is deleted
                             during the run unless --keep-images is given;
                             summary.json records "images_kept")
    action_distribution.csv  adaptive actions per subset x condition
    image_effects.csv        per-image detection changes where adaptive acted
    summary.json             settings, frozen thresholds, verification
    map_by_condition.png, delta_map.png, actions.png

Usage (from the repository root):
    python -m scripts.evaluate_adaptive_enhancement [--keep-images]
"""

import csv
import json
import os
import shutil
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from scripts.evaluate_coco_robustness import (
    CAT, DOG, MODEL_PATH, VAL_ARGS, f1_operating_point, per_class,
)
from src.detection.yolo_detector import YOLODetector
from src.preprocessing.adaptive_enhancer import (
    AdaptiveEnhancer, Enhancement, EnhancementThresholds,
)
from src.preprocessing.image_degrader import ImageDegrader
from src.preprocessing.image_enhancer import ImageEnhancer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DATA_DIR = Path("data/adaptive_evaluation")
RESULTS_DIR = Path("runs/adaptive_evaluation")
POLICY_PATH = Path("runs/adaptive_enhancement/selected_policy.json")
SPLIT_PATH = Path("runs/adaptive_enhancement/split.csv")
VARIANTS_DIR = Path("data/coco_variants")

SEED = 42
BOOTSTRAP = 1000
DETECTOR_CONFIDENCE = 0.25
ARMS = ["none", "adaptive", "reference"]

# Each condition is a list of (degradation, parameters) applied in order
STRONG = {
    "original": [],
    "dark": [("dark", {"factor": 0.25})],
    "low_contrast": [("low_contrast", {"alpha": 0.4, "beta": 60})],
    "noisy": [("noise", {"sigma": 25})],
    "blurred": [("blur", {"kernel_size": 21})],
}
MILD = {
    "mild_dark": [("dark", {"factor": 0.5})],
    "mild_low_contrast": [("low_contrast", {"alpha": 0.7, "beta": 35})],
    "mild_noisy": [("noise", {"sigma": 10})],
    "mild_blurred": [("blur", {"kernel_size": 7})],
}
COMBINED = {
    "low_light": [("dark", {"factor": 0.4}), ("noise", {"sigma": 10})],
    "hazy": [("low_contrast", {"alpha": 0.6, "beta": 45}),
             ("blur", {"kernel_size": 9})],
    "motion_noise": [("blur", {"kernel_size": 9}), ("noise", {"sigma": 10})],
}
GROUP = {**{c: "strong" for c in STRONG}, **{c: "mild" for c in MILD},
         **{c: "combined" for c in COMBINED}, "original": "original"}
CONDITIONS = {**STRONG, **MILD, **COMBINED}

SUBSETS = {
    "internal_validation": {"source": Path("data/coco"),
                            "conditions": list(STRONG)},
    "external": {"source": Path("data/coco_external"),
                 "conditions": list(CONDITIONS)},
}

REFERENCE = {
    "dark": lambda img: ImageEnhancer.gamma_correction(img, gamma=2.5),
    "low_contrast": ImageEnhancer.clahe,
    "noise": ImageEnhancer.denoise,
    "blur": ImageEnhancer.sharpen,
}


# ------------------------------------------------------------ image creation

def degrade(image, condition, image_id):
    for kind, params in CONDITIONS[condition]:
        if kind == "dark":
            image = ImageDegrader.reduce_brightness(image, **params)
        elif kind == "low_contrast":
            image = ImageDegrader.reduce_contrast(image, **params)
        elif kind == "blur":
            image = ImageDegrader.gaussian_blur(image, **params)
        elif kind == "noise":
            # "noisy" reproduces data/coco_variants exactly; other conditions
            # get their own per-image stream
            key = [SEED, image_id] if condition == "noisy" else \
                [SEED, image_id, zlib.crc32(condition.encode())]
            image = ImageDegrader.add_gaussian_noise(
                image, np.random.default_rng(key), **params)
    return image


def reference_enhance(image, condition):
    for kind, _ in reversed(CONDITIONS[condition]):
        image = REFERENCE[kind](image)
    return image


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def arm_dirs(subset, condition, arm):
    root = DATA_DIR / subset / condition / arm
    return root, root / "images", root / "labels"


def write_dataset_yaml(root, names):
    with open(root / "dataset.yaml", "w") as file:
        yaml.safe_dump({"path": root.resolve().as_posix(), "train": "images",
                        "val": "images", "nc": len(names), "names": names},
                       file, sort_keys=False)


def subset_records(subset):
    source = SUBSETS[subset]["source"]
    with open(source / "selected_annotations.json") as file:
        records = json.load(file)

    if subset == "internal_validation":
        with open(SPLIT_PATH, newline="") as file:
            keep = {r["image"] for r in csv.DictReader(file)
                    if r["split"] == "validation"}
        records = [r for r in records if Path(r["file_name"]).stem in keep]
    return source, records


def build_condition(enhancer, names, subset, condition, checks):
    """Write the image sets of every arm for one condition; return decisions."""
    source, records = subset_records(subset)
    arms = ARMS if condition != "original" else ["none", "adaptive"]
    dirs = {arm: arm_dirs(subset, condition, arm) for arm in arms}
    for _, images, labels in dirs.values():
        images.mkdir(parents=True)
        labels.mkdir(parents=True)

    decisions = []
    for record in records:
        stem = Path(record["file_name"]).stem
        image = cv2.imread(str(source / "images" / record["file_name"]),
                           cv2.IMREAD_COLOR)
        degraded = degrade(image, condition, record["image_id"])

        if subset == "internal_validation" and condition != "original":
            stored = cv2.imread(str(VARIANTS_DIR / condition / "images"
                                    / f"{stem}.png"))
            if not np.array_equal(stored, degraded):
                raise RuntimeError(f"{condition}/{stem} differs from "
                                   "data/coco_variants")
            checks["internal_variants_identical"] += 1

        start = time.perf_counter()
        result = enhancer.process(degraded)
        adaptive_ms = (time.perf_counter() - start) * 1000

        reference_ms = ""
        outputs = {"none": degraded, "adaptive": result.image}
        if "reference" in arms:
            start = time.perf_counter()
            outputs["reference"] = reference_enhance(degraded, condition)
            reference_ms = (time.perf_counter() - start) * 1000

        # Coordinate alignment: same size everywhere, original kept
        if not np.array_equal(result.original, degraded) or any(
                o.shape != image.shape for o in outputs.values()):
            raise RuntimeError(f"Alignment broken for {stem}")
        checks["alignment_checked"] += 1

        paths = {}
        for arm, pixels in outputs.items():
            _, images, labels = dirs[arm]
            paths[arm] = images / f"{stem}.png"
            if arm == "adaptive" and result.action == Enhancement.NONE:
                link_or_copy(paths["none"], paths[arm])
            elif not cv2.imwrite(str(paths[arm]), pixels):
                raise IOError(f"Failed to write {paths[arm]}")
            shutil.copyfile(source / "labels" / f"{stem}.txt",
                            labels / f"{stem}.txt")

        m, d = result.measurements, result.decision
        decisions.append({
            "subset": subset, "condition": condition,
            "group": GROUP[condition], "image": stem,
            "action": result.action.value, "flags": "|".join(d.flags),
            "brightness": round(m.brightness, 4),
            "contrast": round(m.contrast, 4),
            "laplacian_variance": round(m.laplacian_variance, 4),
            "noise_sigma": round(m.noise_sigma, 4),
            "normalized_sharpness": "" if d.normalized_sharpness is None
            else round(d.normalized_sharpness, 6),
            "relative_noise": "" if d.relative_noise is None
            else round(d.relative_noise, 6),
            "adaptive_ms": round(adaptive_ms, 3),
            "reference_ms": "" if reference_ms == "" else round(reference_ms, 3),
            "none_image": paths["none"].as_posix(),
            "adaptive_image": paths["adaptive"].as_posix(),
            "reasoning": d.reasoning,
        })

    for root, _, _ in dirs.values():
        write_dataset_yaml(root, names)
    return decisions


# ---------------------------------------------------------------- YOLO runs

class StatsCapture:
    """Keep Ultralytics' per-image matching stats before they are cleared."""

    def __init__(self, model):
        self.stats, self.files, self.seen = None, None, None
        model.add_callback("on_val_batch_end", self.batch_end)
        model.add_callback("on_val_end", self.val_end)

    def batch_end(self, validator):
        self.stats = {k: list(v) for k, v in validator.metrics.stats.items()}

    def val_end(self, validator):
        self.files = [Path(f).stem for f in validator.dataloader.dataset.im_files]
        self.seen = validator.seen

    def per_image(self):
        if len(self.files) != len(self.stats["tp"]):
            raise RuntimeError("Per-image stats do not match image list")
        return {stem: {k: v[i] for k, v in self.stats.items()}
                for i, stem in enumerate(self.files)}


def map_from(per_image, stems):
    stats = {k: np.concatenate([per_image[s][k] for s in stems], 0)
             for k in ("tp", "conf", "pred_cls", "target_cls")}
    if len(stats["target_cls"]) == 0:
        return np.nan, np.nan
    ap = ap_per_class(stats["tp"], stats["conf"], stats["pred_cls"],
                      stats["target_cls"])[5]
    return float(ap[:, 0].mean()), float(ap.mean())


def run_yolo(model, capture, device, subset, condition, arm):
    root, _, _ = arm_dirs(subset, condition, arm)
    metrics = model.val(data=str(root / "dataset.yaml"), device=device,
                        project=str((RESULTS_DIR / "yolo" / subset).resolve()),
                        name=f"{condition}__{arm}",
                        **{**VAL_ARGS, "plots": False})
    per_image = capture.per_image()

    # Recomputing from the captured stats must reproduce Ultralytics' mAP
    map50, map50_95 = map_from(per_image, list(per_image))
    if not (np.isclose(map50, metrics.box.map50) and
            np.isclose(map50_95, metrics.box.map)):
        raise RuntimeError("Captured stats do not reproduce Ultralytics mAP")
    return metrics, per_image, capture.seen


# -------------------------------------------------- per-image detector check

def gt_boxes(label_path, width, height):
    boxes = []
    for line in label_path.read_text().splitlines():
        if line.strip():
            c, x, y, w, h = map(float, line.split())
            boxes.append((int(c), (x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(detections, truths, class_ids):
    """Greedy by confidence, IoU >= 0.5, same class. Returns TP, FP, FN."""
    used, tp = set(), 0
    for det in sorted(detections, key=lambda d: -d["confidence"]):
        cls = class_ids[det["species"]]
        best, best_iou = None, 0.5
        for i, (c, *box) in enumerate(truths):
            if i not in used and c == cls:
                value = iou(det["bbox"], box)
                if value >= best_iou:
                    best, best_iou = i, value
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(detections) - tp, len(truths) - tp


def image_effects(detector, decisions):
    class_ids = {name: i for i, name in detector.model.names.items()}
    rows = []

    for d in decisions:
        if d["action"] == "none":
            continue
        source = SUBSETS[d["subset"]]["source"]
        before = cv2.imread(d["none_image"])
        after = cv2.imread(d["adaptive_image"])
        truths = gt_boxes(source / "labels" / f"{d['image']}.txt",
                          before.shape[1], before.shape[0])

        counts = {}
        for name, pixels in (("none", before), ("adaptive", after)):
            counts[name] = match(detector.detect(pixels), truths, class_ids)

        errors = {k: v[1] + v[2] for k, v in counts.items()}
        change = errors["adaptive"] - errors["none"]
        rows.append({
            "subset": d["subset"], "condition": d["condition"],
            "image": d["image"], "action": d["action"],
            "ground_truth": len(truths),
            "tp_none": counts["none"][0], "fp_none": counts["none"][1],
            "fn_none": counts["none"][2],
            "tp_adaptive": counts["adaptive"][0],
            "fp_adaptive": counts["adaptive"][1],
            "fn_adaptive": counts["adaptive"][2],
            "error_change": change,
            "outcome": "improved" if change < 0 else
                       "harmed" if change > 0 else "unchanged",
        })
    return rows


# ----------------------------------------------------------------- analysis

def bootstrap_delta(base, other, rng):
    stems = sorted(base)
    full = np.subtract(map_from(other, stems), map_from(base, stems))
    if all(np.array_equal(base[s]["conf"], other[s]["conf"]) and
           np.array_equal(base[s]["tp"], other[s]["tp"]) for s in stems):
        return full, np.zeros((2, 2))  # identical predictions

    samples = []
    for _ in range(BOOTSTRAP):
        pick = [stems[i] for i in rng.integers(0, len(stems), len(stems))]
        samples.append(np.subtract(map_from(other, pick), map_from(base, pick)))
    samples = np.array(samples)
    return full, np.nanpercentile(samples, [2.5, 97.5], axis=0)


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------- plots

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ARM_COLORS = {"none": "#2a78d6", "adaptive": "#eb6834", "reference": "#1baf7a"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_map(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), dpi=150,
                             facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [5, 12]})
    for ax, subset in zip(axes, SUBSETS):
        rows = [r for r in results if r["subset"] == subset]
        conditions = SUBSETS[subset]["conditions"]
        style(ax)
        for i, condition in enumerate(conditions):
            for offset, arm in zip((-0.22, 0, 0.22), ARMS):
                row = next((r for r in rows if r["condition"] == condition
                            and r["arm"] == arm), None)
                if row:
                    ax.scatter(row["map50_95"], i + offset, s=34,
                               color=ARM_COLORS[arm], edgecolors=SURFACE,
                               linewidths=1, zorder=3,
                               label=arm if i == 0 or condition == "dark" else None)
        ax.set_yticks(range(len(conditions)),
                      [c.replace("_", " ") for c in conditions])
        ax.invert_yaxis()
        ax.set_xlabel("mAP50-95", fontsize=8.5, color=INK_2)
        ax.set_title(subset.replace("_", " "), fontsize=10, color=INK,
                     loc="left")

    handles, labels = axes[1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), [f"{k} enhancement" if k != "none" else
                                 "no enhancement" for k in unique],
               loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("YOLO11n mAP50-95 by condition and enhancement",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Internal validation: 58 images already explored "
             "during development. External: 100 separate COCO val2017 "
             "images. Reference for 'original' is no enhancement.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_delta(comparisons, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), dpi=150,
                             facecolor=SURFACE, sharex=True,
                             gridspec_kw={"width_ratios": [5, 12]})
    for ax, subset in zip(axes, SUBSETS):
        conditions = SUBSETS[subset]["conditions"]
        style(ax)
        ax.axvline(0, color=AXIS, linewidth=1)
        for i, condition in enumerate(conditions):
            for offset, arm in ((-0.15, "adaptive"), (0.15, "reference")):
                row = next((r for r in comparisons if r["subset"] == subset
                            and r["condition"] == condition
                            and r["arm"] == arm), None)
                if not row:
                    continue
                y = i + offset
                ax.plot([row["delta_map50_95_ci_low"],
                         row["delta_map50_95_ci_high"]], [y, y],
                        color=ARM_COLORS[arm], linewidth=2,
                        solid_capstyle="round")
                ax.scatter(row["delta_map50_95"], y, s=30,
                           color=ARM_COLORS[arm], edgecolors=SURFACE,
                           linewidths=1, zorder=3,
                           label=f"{arm} - none" if i == 1 else None)
        ax.set_yticks(range(len(conditions)),
                      [c.replace("_", " ") for c in conditions])
        ax.invert_yaxis()
        ax.set_xlabel("Change in mAP50-95 vs no enhancement",
                      fontsize=8.5, color=INK_2)
        ax.set_title(subset.replace("_", " "), fontsize=10, color=INK,
                     loc="left")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False,
               fontsize=8.5)
    fig.suptitle("Effect of enhancement on mAP50-95 (paired bootstrap 95% CI)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"{BOOTSTRAP} paired resamples of images. A CI "
             "crossing 0 means no reliable change. Adaptive with no enhanced "
             "image has a zero-width interval.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_actions(distribution, path):
    colors = {"none": "#c3c2b7", "clahe": "#2a78d6", "sharpen": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150,
                             facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [5, 12]})
    for ax, subset in zip(axes, SUBSETS):
        conditions = SUBSETS[subset]["conditions"]
        style(ax)
        left = np.zeros(len(conditions))
        for action in ("none", "clahe", "sharpen"):
            shares = np.array([next(r["share"] for r in distribution
                                    if r["subset"] == subset and
                                    r["condition"] == c and
                                    r["action"] == action)
                               for c in conditions])
            ax.barh(range(len(conditions)), shares, left=left, height=0.6,
                    color=colors[action], edgecolor=SURFACE, linewidth=2,
                    label=action)
            for i, share in enumerate(shares):
                if share >= 0.08:
                    ax.text(left[i] + share / 2, i, f"{share:.0%}",
                            ha="center", va="center", fontsize=7.5,
                            color=INK if action == "none" else "#ffffff")
            left += shares
        ax.set_yticks(range(len(conditions)),
                      [c.replace("_", " ") for c in conditions])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(subset.replace("_", " "), fontsize=10, color=INK,
                     loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False,
               fontsize=8.5)
    fig.suptitle("Adaptive enhancement decisions", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------- main

def check_frozen_thresholds():
    with open(POLICY_PATH) as file:
        saved = json.load(file)["thresholds"]
    current = asdict(EnhancementThresholds())
    if saved != current:
        raise RuntimeError(f"Thresholds changed since derivation: {saved} "
                           f"vs {current}")
    return current


def main():
    thresholds = check_frozen_thresholds()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(Path("data/coco/dataset.yaml")) as file:
        names = yaml.safe_load(file)["names"]

    keep_images = "--keep-images" in sys.argv
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

    enhancer = AdaptiveEnhancer()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL_PATH)
    capture = StatsCapture(model)
    detector = YOLODetector(MODEL_PATH, confidence=DETECTOR_CONFIDENCE)

    checks = {"internal_variants_identical": 0, "alignment_checked": 0}
    decisions, effects, results, stats = [], [], [], {}
    for subset, config in SUBSETS.items():
        for condition in config["conditions"]:
            # One condition at a time so disk use stays small: build every
            # arm, evaluate, check per-image effects, then delete the images
            # (all are deterministic and can be regenerated).
            print(f"\n=== {subset} / {condition} ===")
            condition_decisions = build_condition(enhancer, names, subset,
                                                  condition, checks)
            decisions.extend(condition_decisions)
            effects.extend(image_effects(detector, condition_decisions))

            for arm in ARMS:
                if condition == "original" and arm == "reference":
                    continue
                print(f"YOLO: {subset} / {condition} / {arm}")
                metrics, per_image, seen = run_yolo(
                    model, capture, device, subset, condition, arm)
                stats[(subset, condition, arm)] = per_image
                box = metrics.box
                f1, f1_conf = f1_operating_point(box)
                rows = [d for d in decisions if d["subset"] == subset
                        and d["condition"] == condition]
                offline = (np.mean([d["adaptive_ms"] for d in rows])
                           if arm == "adaptive" else
                           np.mean([d["reference_ms"] for d in rows])
                           if arm == "reference" else 0.0)
                speed = metrics.speed
                yolo_ms = speed["preprocess"] + speed["inference"] + \
                    speed["postprocess"]
                results.append({
                    "subset": subset, "condition": condition,
                    "group": GROUP[condition], "arm": arm,
                    "images": seen,
                    "instances": int(metrics.nt_per_class.sum()),
                    "enhanced_images": len(rows) if arm == "reference" else
                    sum(d["action"] != "none" for d in rows)
                    if arm == "adaptive" else 0,
                    "precision": float(box.mp), "recall": float(box.mr),
                    "f1": f1, "f1_confidence": f1_conf,
                    "map50": float(box.map50), "map50_95": float(box.map),
                    "cat_ap50_95": float(per_class(box, CAT)["ap50_95"]),
                    "dog_ap50_95": float(per_class(box, DOG)["ap50_95"]),
                    "ultralytics_preprocess_ms": speed["preprocess"],
                    "ultralytics_inference_ms": speed["inference"],
                    "ultralytics_postprocess_ms": speed["postprocess"],
                    "offline_ms": float(offline),
                    "measured_pipeline_ms": float(offline + yolo_ms),
                })

            if not keep_images:
                shutil.rmtree(DATA_DIR / subset / condition)

    # Original: reference = no enhancement
    for row in [r for r in results if r["condition"] == "original"
                and r["arm"] == "none"]:
        results.append({**row, "arm": "reference"})
        stats[(row["subset"], "original", "reference")] = \
            stats[(row["subset"], "original", "none")]

    rng = np.random.default_rng(SEED)
    comparisons = []
    for subset, config in SUBSETS.items():
        for condition in config["conditions"]:
            base = next(r for r in results if r["subset"] == subset and
                        r["condition"] == condition and r["arm"] == "none")
            for arm in ("adaptive", "reference"):
                other = next(r for r in results if r["subset"] == subset and
                             r["condition"] == condition and r["arm"] == arm)
                delta, ci = bootstrap_delta(stats[(subset, condition, "none")],
                                            stats[(subset, condition, arm)], rng)
                comparisons.append({
                    "subset": subset, "condition": condition,
                    "group": GROUP[condition], "arm": arm,
                    "enhanced_images": other["enhanced_images"],
                    "images": other["images"],
                    "delta_precision": other["precision"] - base["precision"],
                    "delta_recall": other["recall"] - base["recall"],
                    "delta_f1": other["f1"] - base["f1"],
                    "delta_map50": delta[0],
                    "delta_map50_ci_low": ci[0][0],
                    "delta_map50_ci_high": ci[1][0],
                    "delta_map50_95": delta[1],
                    "delta_map50_95_ci_low": ci[0][1],
                    "delta_map50_95_ci_high": ci[1][1],
                    "offline_ms_per_image": other["offline_ms"],
                })

    distribution = []
    for subset, config in SUBSETS.items():
        for condition in config["conditions"]:
            rows = [d for d in decisions if d["subset"] == subset and
                    d["condition"] == condition]
            for action in Enhancement:
                count = sum(d["action"] == action.value for d in rows)
                distribution.append({"subset": subset, "condition": condition,
                                     "group": GROUP[condition],
                                     "action": action.value, "count": count,
                                     "share": count / len(rows)})

    round_all = lambda rows: [{k: round(v, 4) if isinstance(v, float) else v
                               for k, v in r.items()} for r in rows]
    write_csv(RESULTS_DIR / "results.csv", round_all(results))
    write_csv(RESULTS_DIR / "comparison.csv", round_all(comparisons))
    write_csv(RESULTS_DIR / "decisions.csv", decisions)
    write_csv(RESULTS_DIR / "action_distribution.csv", round_all(distribution))
    write_csv(RESULTS_DIR / "image_effects.csv", effects)

    with open(RESULTS_DIR / "summary.json", "w") as file:
        json.dump({
            "frozen_thresholds": thresholds,
            "yolo_settings": {**{k: v for k, v in VAL_ARGS.items()},
                              "plots": False, "model": MODEL_PATH},
            "detector_confidence_for_image_effects": DETECTOR_CONFIDENCE,
            "bootstrap_resamples": BOOTSTRAP, "seed": SEED,
            "conditions": {c: CONDITIONS[c] for c in CONDITIONS},
            "subset_sizes": {s: len(subset_records(s)[1]) for s in SUBSETS},
            "checks": checks,
            "images_kept": keep_images,
        }, file, indent=2)

    plot_map(results, RESULTS_DIR / "map_by_condition.png")
    plot_delta(comparisons, RESULTS_DIR / "delta_map.png")
    plot_actions(distribution, RESULTS_DIR / "actions.png")

    print("\nmAP50-95 change vs no enhancement [95% CI]")
    for c in comparisons:
        print(f"{c['subset']:<20}{c['condition']:<19}{c['arm']:<10}"
              f"n_enh={c['enhanced_images']:>3}  "
              f"{c['delta_map50_95']:+.4f} [{c['delta_map50_95_ci_low']:+.4f},"
              f" {c['delta_map50_95_ci_high']:+.4f}]")
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
