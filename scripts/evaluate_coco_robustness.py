"""Evaluate pretrained YOLO11n on the original COCO pet subset and all
degraded / enhanced variants produced by scripts/generate_coco_variants.py.

Validation settings are identical to scripts/evaluate_coco.py (baseline).

Outputs (runs/coco_robustness/):
    <condition>/                      Ultralytics plots (PR, F1, P, R curves,
                                      confusion matrices) plus cat/dog/background
                                      confusion matrices
    robustness_results.csv            one row per condition (9 rows)
    enhancement_comparison.csv        degraded vs enhanced, per metric
    confusion_matrices_cat_dog.csv    3x3 cat/dog/background counts per condition

Metric definitions:
    precision, recall     Ultralytics box.mp / box.mr: class-mean P and R at the
                          single confidence that maximises the smoothed
                          (box filter, f=0.1) class-mean F1 curve.
    f1, f1_confidence     class-mean F1 (= mean of box.f1) and the confidence at
                          that same index, so P, R and F1 describe one operating
                          point. The "all classes X at Y" label in
                          BoxF1_curve.png shows the same confidence Y, but X is
                          the peak of the *smoothed* curve, so it can differ
                          slightly from the f1 column.

Confusion matrices:
    Built by Ultralytics during model.val() with conf=VAL_ARGS["conf"] (0.001;
    detections with conf > 0.001, at most 300 per image after NMS) and IoU 0.5
    class-agnostic matching. They are NOT at the f1_confidence operating
    point, so the background column counts many low-confidence false
    positives. Orientation is [predicted, true]: rows = predicted, columns =
    true; normalized plots divide by each true-class column, as Ultralytics
    does. The cat/dog/background matrices are the rows/columns 15, 16 and 80
    of the 81x81 matrix.

Timing columns (ms per image, batch-amortized over batch=16):
    ultralytics_*_ms      measured by Ultralytics during model.val()
                          (preprocess = batch to device, uint8 -> float, /255;
                          image decoding and letterboxing happen in the
                          dataloader and are not included)
    offline_enhancement_ms
                          our ImageEnhancer step (gamma / CLAHE / denoise /
                          sharpen), timed here on the degraded PNGs in memory,
                          excluding disk I/O. It is applied before YOLO and is
                          NOT part of the Ultralytics preprocess time.
    measured_pipeline_ms  offline_enhancement_ms + ultralytics preprocess +
                          inference + postprocess. It excludes image loading,
                          decoding, resizing/letterboxing and any other
                          application overhead, so it is not end-to-end latency.

Usage (from the repository root):
    python -m scripts.evaluate_coco_robustness
"""

import csv
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import smooth

from scripts.generate_coco_variants import CONDITIONS, OUTPUT_DIR as VARIANTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


MODEL_PATH = "models/yolo11n.pt"
RESULTS_DIR = Path("runs/coco_robustness")

CAT, DOG = 15, 16
MIN_GAP = 0.01  # minimum original-vs-degraded drop for gap_recovered_pct
PET_CLASSES = [CAT, DOG]

VAL_ARGS = dict(
    split="val",
    classes=PET_CLASSES,
    imgsz=640,
    batch=16,
    conf=0.001,
    iou=0.7,
    workers=0,
    plots=True,
    exist_ok=True,
    verbose=False,
)


def build_conditions():
    """Return [(name, stage, degradation, enhancement, dataset_yaml)]."""
    conditions = [("original", "original", "none", "none",
                   Path("data/coco/dataset.yaml"))]

    for degraded, (_, enhanced, _) in CONDITIONS.items():
        conditions.append((degraded, "degraded", degraded, "none",
                           VARIANTS_DIR / degraded / "dataset.yaml"))
        conditions.append((enhanced, "enhanced", degraded,
                           enhanced.removeprefix(f"{degraded}_"),
                           VARIANTS_DIR / enhanced / "dataset.yaml"))

    return conditions


def time_enhancement(degradation):
    """Mean ms/image of the offline enhancement for one degradation."""
    enhance = CONDITIONS[degradation][2]
    images = [
        cv2.imread(str(p))
        for p in sorted((VARIANTS_DIR / degradation / "images").glob("*.png"))
    ]

    enhance(images[0])  # warm-up (OpenCV lazy init)

    start = time.perf_counter()
    for image in images:
        enhance(image)
    return (time.perf_counter() - start) * 1000 / len(images)


def f1_operating_point(box):
    """F1 and confidence at the index Ultralytics uses for P and R."""
    index = smooth(box.f1_curve.mean(0), 0.1).argmax()
    f1, confidence = float(box.f1_curve.mean(0)[index]), float(box.px[index])

    # Guard against Ultralytics changing how it picks the operating point
    if not (np.isclose(f1, np.mean(box.f1)) and
            np.isclose(box.p_curve.mean(0)[index], box.mp) and
            np.isclose(box.r_curve.mean(0)[index], box.mr)):
        raise RuntimeError("F1 operating point does not match Ultralytics P/R")

    return f1, confidence


def per_class(box, class_id):
    classes = list(box.ap_class_index)

    if class_id not in classes:
        return dict(precision=0.0, recall=0.0, f1=0.0, ap50=0.0, ap50_95=0.0)

    i = classes.index(class_id)
    p, r, ap50, ap = box.class_result(i)
    return dict(precision=p, recall=r, f1=box.f1[i], ap50=ap50, ap50_95=ap)


def reduce_confusion_matrix(matrix, nt_per_class=None):
    """Keep only cat, dog and background rows/columns of the [pred, true] matrix."""
    background = matrix.shape[0] - 1
    keep = [CAT, DOG, background]
    reduced = matrix[np.ix_(keep, keep)]

    # With classes=[15, 16] and cat/dog-only labels, nothing should be lost
    if not np.isclose(reduced.sum(), matrix.sum()):
        raise ValueError(
            f"Reduced matrix drops {matrix.sum() - reduced.sum():.0f} entries"
        )

    # Columns are true classes: each must sum to that class's label count
    if nt_per_class is not None and not np.allclose(
            reduced[:, :2].sum(0), [nt_per_class[CAT], nt_per_class[DOG]]):
        raise ValueError("Confusion matrix orientation is not [pred, true]")

    return reduced


def plot_confusion_matrix(reduced, title, path, normalize):
    labels = ["cat", "dog", "background"]
    data = reduced.astype(float)

    if normalize:
        column_sums = data.sum(0, keepdims=True)
        data = np.divide(data, column_sums, out=np.zeros_like(data),
                         where=column_sums > 0)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    image = ax.imshow(data, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    threshold = data.max() / 2 if data.max() > 0 else 0
    for row in range(3):
        for col in range(3):
            if row == 2 and col == 2:
                text = "-"  # background/background is undefined
            else:
                text = f"{data[row, col]:.2f}" if normalize \
                    else f"{int(data[row, col])}"
            ax.text(col, row, text, ha="center", va="center",
                    color="white" if data[row, col] > threshold else "black")

    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title(
        f"{title}{' (normalized by true class)' if normalize else ''}\n"
        f"conf > {VAL_ARGS['conf']}, IoU 0.5",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate_condition(model, device, name, data_yaml, seen):
    seen.clear()

    metrics = model.val(
        data=str(data_yaml),
        device=device,
        project=str(RESULTS_DIR.resolve()),
        name=name,
        **VAL_ARGS,
    )
    return metrics, seen["images"]


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(results):
    by_name = {row["condition"]: row for row in results}
    original = by_name["original"]

    metrics = [
        "precision", "recall", "f1", "f1_confidence", "map50", "map50_95",
        "cat_precision", "cat_recall", "cat_ap50", "cat_ap50_95",
        "dog_precision", "dog_recall", "dog_ap50", "dog_ap50_95",
    ]

    rows = []
    for degraded, (_, enhanced, _) in CONDITIONS.items():
        for metric in metrics:
            d, e, o = by_name[degraded][metric], by_name[enhanced][metric], \
                original[metric]
            gap = o - d
            rows.append({
                "degradation": degraded,
                "enhanced_condition": enhanced,
                "metric": metric,
                "original": round(o, 4),
                "degraded": round(d, 4),
                "enhanced": round(e, 4),
                "delta_enhanced_minus_degraded": round(e - d, 4),
                "relative_change_pct": round((e - d) / d * 100, 2) if d else "",
                # share of the degradation loss that enhancement recovered;
                # left blank when the degradation barely changed the metric
                "gap_recovered_pct": round((e - d) / gap * 100, 2)
                if metric != "f1_confidence" and abs(gap) >= MIN_GAP else "",
            })
    return rows


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Evaluation device: {device}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL_PATH)

    # validator.seen (number of evaluated images) is not exposed on metrics
    seen = {}
    model.add_callback(
        "on_val_end", lambda validator: seen.update(images=validator.seen)
    )

    results, matrix_rows = [], []

    for name, stage, degradation, enhancement, data_yaml in build_conditions():
        print(f"\n=== {name} ({data_yaml}) ===")

        metrics, image_count = evaluate_condition(model, device, name, data_yaml, seen)
        box = metrics.box
        f1, f1_conf = f1_operating_point(box)
        cat, dog = per_class(box, CAT), per_class(box, DOG)
        speed = metrics.speed

        enhancement_ms = time_enhancement(degradation) \
            if stage == "enhanced" else 0.0
        ultralytics_ms = speed["preprocess"] + speed["inference"] + \
            speed["postprocess"]

        row = {
            "condition": name,
            "stage": stage,
            "degradation": degradation,
            "enhancement": enhancement,
            "images": image_count,
            "instances": int(metrics.nt_per_class.sum()),
            "cat_instances": int(metrics.nt_per_class[CAT]),
            "dog_instances": int(metrics.nt_per_class[DOG]),
            "precision": float(box.mp),
            "recall": float(box.mr),
            "f1": f1,
            "f1_confidence": f1_conf,
            "map50": float(box.map50),
            "map50_95": float(box.map),
        }
        for prefix, values in (("cat", cat), ("dog", dog)):
            for key, value in values.items():
                row[f"{prefix}_{key}"] = float(value)

        row.update({
            "ultralytics_preprocess_ms": speed["preprocess"],
            "ultralytics_inference_ms": speed["inference"],
            "ultralytics_postprocess_ms": speed["postprocess"],
            "ultralytics_total_ms": ultralytics_ms,
            "offline_enhancement_ms": enhancement_ms,
            "measured_pipeline_ms": ultralytics_ms + enhancement_ms,
            "save_dir": Path(metrics.save_dir).relative_to(Path.cwd()).as_posix(),
        })
        results.append({k: round(v, 4) if isinstance(v, float) else v
                        for k, v in row.items()})

        reduced = reduce_confusion_matrix(
            metrics.confusion_matrix.matrix, metrics.nt_per_class
        )
        for normalize in (False, True):
            suffix = "_normalized" if normalize else ""
            plot_confusion_matrix(
                reduced, name,
                Path(metrics.save_dir) / f"confusion_matrix_cat_dog{suffix}.png",
                normalize,
            )
        for p_i, predicted in enumerate(["cat", "dog", "background"]):
            for t_i, true in enumerate(["cat", "dog", "background"]):
                matrix_rows.append({
                    "condition": name, "predicted": predicted, "true": true,
                    "count": int(reduced[p_i, t_i]),
                })

        print(
            f"P={box.mp:.4f} R={box.mr:.4f} F1={f1:.4f}@{f1_conf:.3f} "
            f"mAP50={box.map50:.4f} mAP50-95={box.map:.4f} | "
            f"yolo {ultralytics_ms:.2f} ms + enhancement {enhancement_ms:.2f} ms"
        )

    write_csv(RESULTS_DIR / "robustness_results.csv", results)
    write_csv(RESULTS_DIR / "enhancement_comparison.csv",
              comparison_rows(results))
    write_csv(RESULTS_DIR / "confusion_matrices_cat_dog.csv", matrix_rows)

    print("\n--- Summary ---")
    print(f"{'condition':<20}{'imgs':>5}{'inst':>6}{'P':>8}{'R':>8}"
          f"{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for r in results:
        print(f"{r['condition']:<20}{r['images']:>5}{r['instances']:>6}"
              f"{r['precision']:>8.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}"
              f"{r['map50']:>8.4f}{r['map50_95']:>10.4f}")
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
