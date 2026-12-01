"""Measure image quality on the original COCO pet subset and its four degraded
variants, and quantify how well each measurement separates the conditions.

No thresholds are chosen here. Separability is reported with threshold-free
statistics:

    auc             P(value in condition > value in comparison group), with
                    ties counted as 0.5 (Mann-Whitney / ROC AUC). 0.5 = no
                    separation, 0 or 1 = perfect separation in either
                    direction.
    separation      |2 * auc - 1|, 0 = identical distributions, 1 = disjoint.
    paired_fraction_higher
                    share of images whose value is higher in the condition than
                    in the same image's original (only for vs_original). This
                    is what a per-image *reference* would allow; a deployed
                    system only ever sees one image, which is what auc measures.
    within_original_p5_p95
                    share of condition images whose value falls inside the
                    5th-95th percentile range of the original images.

Measurements use ImageQualityAnalyzer's default resolution policy
(downscale-only cap at 640 px, see src/preprocessing/image_quality.py). Every
selected COCO image is at most 640 px, so all are measured at native size.
As a sensitivity check the same images are also measured with every image
forced to a 640 px long side (upscale=True); those values appear only in
resolution_sensitivity.csv and in separability.csv rows marked
resolution=upscaled_to_640.

Outputs (runs/image_quality/):
    quality_measurements.csv          one row per image and condition
    quality_summary.csv               percentiles per condition and metric
    separability.csv                  AUC / overlap per metric and condition
    resolution_sensitivity.csv        upscaled-to-640 vs policy, rescaled images
    quality_distributions.png         four primary metrics, five conditions
    exploratory_normalized.png        contrast-normalised blur and noise
    quality_confounds.png             metric-vs-metric scatter plots
    separability_auc.png              AUC heatmaps (vs original, vs rest)

Usage (from the repository root):
    python -m scripts.analyze_image_quality
"""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from scripts.generate_coco_variants import (
    CONDITIONS as VARIANT_CONDITIONS,
    OUTPUT_DIR as VARIANTS_DIR,
    SOURCE_DIR,
)
from src.preprocessing.image_quality import ImageQualityAnalyzer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


OUTPUT_DIR = Path("runs/image_quality")
CONDITIONS = ["original", *VARIANT_CONDITIONS]  # original + 4 degradations

PRIMARY = ["brightness", "contrast", "laplacian_variance", "noise_sigma"]
# Exploratory, contrast-normalised versions (not part of the analyzer API):
# Laplacian variance scales with contrast^2 and noise with contrast under a
# pure intensity scaling, so these ratios try to remove that coupling.
EXPLORATORY = ["laplacian_per_contrast2", "noise_per_contrast"]
METRICS = PRIMARY + EXPLORATORY

LABELS = {
    "brightness": "Brightness (mean gray)",
    "contrast": "Contrast (gray std)",
    "laplacian_variance": "Laplacian variance (higher = sharper)",
    "noise_sigma": "Estimated noise sigma (gray levels)",
    "laplacian_per_contrast2": "Laplacian variance / contrast²",
    "noise_per_contrast": "Noise sigma / contrast",
}
LOG_SCALE = {"laplacian_variance", "noise_sigma",
             "laplacian_per_contrast2", "noise_per_contrast"}
# Metrics that can be exactly 0 get a symlog axis (linear below the threshold)
# so those images stay visible instead of being dropped by a log axis
SYMLOG_THRESHOLD = {"noise_sigma": 0.5, "noise_per_contrast": 0.01}

# The measurement each degradation is designed to change, and in which direction
TARGET = {
    "dark": ("brightness", "lower"),
    "low_contrast": ("contrast", "lower"),
    "noisy": ("noise_sigma", "higher"),
    "blurred": ("laplacian_variance", "lower"),
}

# Validated categorical palette (dataviz reference, light mode), fixed order
COLORS = dict(zip(CONDITIONS,
                  ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


# ----------------------------------------------------------------- measuring

def image_paths():
    with open(SOURCE_DIR / "selected_annotations.json") as file:
        records = json.load(file)

    paths = {"original": [SOURCE_DIR / "images" / r["file_name"]
                          for r in records]}
    for condition in VARIANT_CONDITIONS:
        paths[condition] = [
            VARIANTS_DIR / condition / "images" / f"{Path(r['file_name']).stem}.png"
            for r in records
        ]
    return records, paths


def with_exploratory(values):
    contrast = values["contrast"]
    values["laplacian_per_contrast2"] = (
        values["laplacian_variance"] / contrast ** 2 if contrast > 0 else np.nan)
    values["noise_per_contrast"] = (
        values["noise_sigma"] / contrast if contrast > 0 else np.nan)
    return values


def measure_all():
    records, paths = image_paths()
    policy = ImageQualityAnalyzer()
    upscaled = ImageQualityAnalyzer(upscale=True)
    rows, upscaled_rows = [], []

    for condition in CONDITIONS:
        print(f"Measuring {condition} ({len(paths[condition])} images)")

        for record, path in zip(records, paths[condition]):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {path}")

            base = {
                "condition": condition,
                "image": Path(record["file_name"]).stem,
                "original_width": image.shape[1],
                "original_height": image.shape[0],
            }
            rows.append({**base,
                         **with_exploratory(policy.measure(image).as_dict())})
            upscaled_rows.append({
                **base, **with_exploratory(upscaled.measure(image).as_dict())
            })

    return rows, upscaled_rows


# ------------------------------------------------------------------ analysis

def values_of(rows, condition, metric):
    return np.array([r[metric] for r in rows if r["condition"] == condition],
                    dtype=float)


def auc(positive, negative):
    """P(positive > negative) + 0.5 P(tie), over all pairs."""
    positive, negative = positive[:, None], negative[None, :]
    return float((positive > negative).mean() + 0.5 * (positive == negative).mean())


def separability(rows, resolution):
    out = []

    for metric in METRICS:
        original = values_of(rows, "original", metric)
        p5, p95 = np.percentile(original, [5, 95])

        for condition in CONDITIONS:
            values = values_of(rows, condition, metric)
            rest = np.concatenate([values_of(rows, c, metric)
                                   for c in CONDITIONS if c != condition])
            target = TARGET.get(condition, (None, None))

            comparisons = [("vs_rest", rest)]
            if condition != "original":
                comparisons.insert(0, ("vs_original", original))

            for comparison, other in comparisons:
                a = auc(values, other)
                out.append({
                    "resolution": resolution,
                    "metric": metric,
                    "condition": condition,
                    "comparison": comparison,
                    "targeted_metric": metric == target[0],
                    "auc": round(a, 4),
                    "separation": round(abs(2 * a - 1), 4),
                    "direction": "higher" if a > 0.5 else
                                 "lower" if a < 0.5 else "none",
                    "paired_fraction_higher": round(float(
                        (values > original).mean()), 4)
                    if comparison == "vs_original" else "",
                    "within_original_p5_p95": round(float(
                        ((values >= p5) & (values <= p95)).mean()), 4)
                    if comparison == "vs_original" else "",
                })
    return out


def summary(rows):
    out = []
    for condition in CONDITIONS:
        for metric in METRICS:
            v = values_of(rows, condition, metric)
            p = np.percentile(v, [5, 25, 50, 75, 95])
            out.append({"condition": condition, "metric": metric,
                        "n": len(v), "mean": v.mean(),
                        "p5": p[0], "p25": p[1], "median": p[2],
                        "p75": p[3], "p95": p[4]})
    return [{k: round(v, 4) if isinstance(v, float) else v
             for k, v in row.items()} for row in out]


def resolution_sensitivity(rows, upscaled_rows):
    """Upscaled-to-640 / policy ratio for images that upscaling changes."""
    out = []
    for condition in CONDITIONS:
        pairs = [(u, p) for p, u in zip(rows, upscaled_rows)
                 if p["condition"] == condition and u["scale"] != p["scale"]]
        for metric in PRIMARY:
            # A ratio is undefined when the policy value is 0 (possible for
            # noise_sigma on very smooth images); those images are skipped
            ratio = np.array([u[metric] / p[metric] for u, p in pairs
                              if p[metric] > 0])
            stats = (np.percentile(ratio, [50, 5, 95]).round(4).tolist()
                     if len(ratio) else ["", "", ""])
            out.append({
                "condition": condition, "metric": metric,
                "rescaled_images": len(pairs),
                "images_with_defined_ratio": len(ratio),
                "upscale_range": f"{min(u['scale'] for u, _ in pairs):.3f}-"
                                 f"{max(u['scale'] for u, _ in pairs):.3f}",
                "median_ratio_upscaled_to_policy": stats[0],
                "p5_ratio": stats[1],
                "p95_ratio": stats[2],
            })
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------ plotting

def set_scale(ax, axis, metric):
    setter = ax.set_yscale if axis == "y" else ax.set_xscale
    if metric in SYMLOG_THRESHOLD:
        setter("symlog", linthresh=SYMLOG_THRESHOLD[metric], linscale=0.5)
    elif metric in LOG_SCALE:
        setter("log")


def style(ax, y_metric=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if y_metric:
        set_scale(ax, "y", y_metric)


def distribution_panel(ax, rows, metric):
    rng = np.random.default_rng(0)  # fixed jitter so plots are reproducible
    data = [values_of(rows, c, metric) for c in CONDITIONS]
    style(ax, metric)

    p5, p95 = np.percentile(data[0], [5, 95])
    ax.axhspan(p5, p95, color=COLORS["original"], alpha=0.07, linewidth=0)

    for i, (condition, values) in enumerate(zip(CONDITIONS, data)):
        x = i + rng.uniform(-0.18, 0.18, len(values))
        ax.scatter(x, values, s=7, color=COLORS[condition], alpha=0.45,
                   linewidths=0)

    ax.boxplot(data, positions=range(len(CONDITIONS)), widths=0.5,
               showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="none", edgecolor=INK_2, linewidth=1),
               medianprops=dict(color=INK, linewidth=2),
               whiskerprops=dict(color=INK_2, linewidth=1),
               capprops=dict(color=INK_2, linewidth=1))

    ax.set_xticks(range(len(CONDITIONS)),
                  [c.replace("_", "\n") for c in CONDITIONS])
    ax.set_title(LABELS[metric], fontsize=10, color=INK, loc="left")


def plot_distributions(rows, metrics, path, title):
    columns = 2
    rows_n = int(np.ceil(len(metrics) / columns))
    fig, axes = plt.subplots(rows_n, columns, figsize=(11, 4.2 * rows_n),
                             dpi=150, facecolor=SURFACE, squeeze=False)

    for ax, metric in zip(axes.flat, metrics):
        distribution_panel(ax, rows, metric)

    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005,
             "Box = median and IQR, whiskers = 1.5 IQR, points = images "
             "(n = 192 per condition). Shaded band = 5th-95th percentile of "
             "the original images.\nMeasured at native size (downscale-only "
             "640 px cap; no image exceeds it). Log axes; noise axes are "
             "linear near 0 (symlog) so zero estimates stay visible.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_confounds(rows, path):
    pairs = [("brightness", "contrast"),
             ("contrast", "laplacian_variance"),
             ("laplacian_variance", "noise_sigma")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150,
                             facecolor=SURFACE)

    for ax, (x_metric, y_metric) in zip(axes, pairs):
        style(ax, y_metric)
        set_scale(ax, "x", x_metric)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        for condition in CONDITIONS:
            ax.scatter(values_of(rows, condition, x_metric),
                       values_of(rows, condition, y_metric),
                       s=9, alpha=0.6, color=COLORS[condition],
                       edgecolors=SURFACE, linewidths=0.3,
                       label=condition.replace("_", " "))
        ax.set_xlabel(LABELS[x_metric], fontsize=8.5, color=INK_2)
        ax.set_ylabel(LABELS[y_metric], fontsize=8.5, color=INK_2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=5, frameon=False,
               fontsize=8.5, markerscale=2)
    fig.suptitle("How the measurements move together", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_auc(separability_rows, path):
    # Diverging: blue (lower than comparison) - neutral gray - orange (higher)
    cmap = LinearSegmentedColormap.from_list(
        "diverging", ["#2a78d6", "#e1e0d9", "#eb6834"])
    panels = [("vs_original", CONDITIONS[1:], "Each condition vs original"),
              ("vs_rest", CONDITIONS, "Each condition vs the other four")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150,
                             facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [4, 5]})

    for ax, (comparison, conditions, title) in zip(axes, panels):
        grid = np.array([[next(r["auc"] for r in separability_rows
                               if r["metric"] == m and r["condition"] == c
                               and r["comparison"] == comparison
                               and r["resolution"] == "policy")
                          for c in conditions] for m in METRICS])
        image = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")

        for i, metric in enumerate(METRICS):
            for j, condition in enumerate(conditions):
                targeted = TARGET.get(condition, (None,))[0] == metric
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=8.5, color=INK,
                        fontweight="bold" if targeted else "normal")
                if targeted:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                               fill=False, edgecolor=INK,
                                               linewidth=1.5))

        ax.set_xticks(range(len(conditions)),
                      [c.replace("_", "\n") for c in conditions])
        # Both panels share rows; label them once, on the left
        ax.set_yticks(range(len(METRICS)),
                      [LABELS[m].split(" (")[0] for m in METRICS]
                      if ax is axes[0] else [])
        ax.axhline(len(PRIMARY) - 0.5, color=SURFACE, linewidth=3)
        ax.tick_params(colors=INK_2, labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=10, color=INK, loc="left")

    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("AUC = P(condition > comparison)", fontsize=8, color=INK_2)
    bar.ax.tick_params(labelsize=7, colors=INK_2)
    fig.text(0.01, 0.01,
             "0.5 = indistinguishable; near 0 or 1 = separable. Outlined = the "
             "measurement the degradation targets. Bottom two rows are "
             "exploratory contrast-normalised ratios.",
             fontsize=7.5, color=MUTED)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- main

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, upscaled_rows = measure_all()
    for condition in CONDITIONS:
        count = sum(r["condition"] == condition for r in rows)
        if count != 192:
            raise ValueError(f"{condition}: expected 192 images, got {count}")

    sep = separability(rows, "policy") + \
        separability(upscaled_rows, "upscaled_to_640")

    write_csv(OUTPUT_DIR / "quality_measurements.csv",
              [{k: round(v, 4) if isinstance(v, float) else v
                for k, v in r.items()} for r in rows])
    write_csv(OUTPUT_DIR / "quality_summary.csv", summary(rows))
    write_csv(OUTPUT_DIR / "separability.csv", sep)
    write_csv(OUTPUT_DIR / "resolution_sensitivity.csv",
              resolution_sensitivity(rows, upscaled_rows))

    plot_distributions(rows, PRIMARY, OUTPUT_DIR / "quality_distributions.png",
                       "Image quality measurements by condition")
    plot_distributions(rows, EXPLORATORY,
                       OUTPUT_DIR / "exploratory_normalized.png",
                       "Exploratory: contrast-normalised blur and noise")
    plot_confounds(rows, OUTPUT_DIR / "quality_confounds.png")
    plot_auc(sep, OUTPUT_DIR / "separability_auc.png")

    print("\nAUC = P(condition > comparison); 0.5 = no separation\n")
    print(f"{'metric':<25}" + "".join(f"{c:>14}" for c in CONDITIONS[1:]))
    for metric in METRICS:
        cells = [next(r for r in sep if r["metric"] == metric and
                      r["condition"] == c and r["comparison"] == "vs_original"
                      and r["resolution"] == "policy") for c in CONDITIONS[1:]]
        print(f"{metric:<25}" + "".join(
            f"{('*' if r['targeted_metric'] else '') + format(r['auc'], '.3f'):>14}"
            for r in cells))
    print("(* = metric targeted by that degradation; vs original)")
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
