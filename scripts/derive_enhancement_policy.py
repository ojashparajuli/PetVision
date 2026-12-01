"""Derive and internally validate the AdaptiveEnhancer decision thresholds.

Data: the 192 selected COCO source images and their synthetic variants
(original, dark, low_contrast, noisy, blurred), measured by
ImageQualityAnalyzer (runs/image_quality/quality_measurements.csv).

1. Split source images into development (70%) and internal validation (30%),
   stratified by label composition (cat / dog / cat_and_dog / negative) with
   seed 42. All variants of a source image share its split.
   NOTE: this dataset was already explored when designing the measurements and
   the robustness experiment, so the validation split is an internal check,
   not an independent test.

2. Derive candidate thresholds from the development distributions only:
     dark_brightness     midpoint of the gap between the brightest dark image
                         and the darkest low-contrast image (the condition the
                         dark gate must not block)
     blur_sharpness      geometric midpoint of the gap in
                         laplacian_variance / contrast^2 between blurred
                         images and all other conditions; plus the 1st and
                         5th percentile of originals for comparison
     low_contrast        1st, 2nd, 5th, 10th percentile of original contrast
                         (distributions overlap, so this sets the trade-off)
     max_relative_noise  off, or the 1st percentile of noise/contrast of
                         noisy images
     min_contrast        fixed numerical safety floor (5.0), not tuned

3. Score every candidate combination on development data and select:
     a. false enhancement rate on original images <= FER_BUDGET (2%),
     b. highest mean of (low_contrast -> CLAHE) and (blurred -> sharpen) rates,
     c. fewest enhancements of dark / noisy images,
     d. most conservative thresholds.
   Selected thresholds are rounded and the ROUNDED values are what is
   validated and used as AdaptiveEnhancer defaults.

4. Run AdaptiveEnhancer.process() with those thresholds on every validation
   image (live, not from the CSV) and report the same rates with Wilson 95%
   confidence intervals.

"Missed opportunity" means a low_contrast image not given CLAHE or a blurred
image not sharpened: the condition-level YOLO gains came from those pairings.
Dark and noisy images are expected to get no enhancement. A correct decision
does not guarantee better detection for that image: per-image YOLO effects,
and the effect of CLAHE/sharpening on images that did not need it, have not
been measured.

Outputs (runs/adaptive_enhancement/):
    split.csv               source image -> stratum, split
    candidates.csv          every candidate scored on development data
    selected_policy.json    selected thresholds, derivation, budget
    decisions.csv           per-image live decisions on validation images
    summary.csv             rates with Wilson 95% CI, development + validation
    action_distribution.csv action counts per split and condition

Usage (from the repository root):
    python -m scripts.derive_enhancement_policy
"""

import csv
import itertools
import json
import math
from dataclasses import asdict, fields
from pathlib import Path

import cv2
import numpy as np

from scripts.analyze_image_quality import CONDITIONS, image_paths
from scripts.generate_coco_variants import SOURCE_DIR
from src.preprocessing.adaptive_enhancer import (
    AdaptiveEnhancer,
    Enhancement,
    EnhancementThresholds,
)
from src.preprocessing.image_quality import QualityMeasurements


MEASUREMENTS_CSV = Path("runs/image_quality/quality_measurements.csv")
OUTPUT_DIR = Path("runs/adaptive_enhancement")

SEED = 42
DEV_FRACTION = 0.7
FER_BUDGET = 0.02           # max share of dev originals that may be enhanced
MIN_CONTRAST = 5.0          # safety floor, not tuned
NOISE_GATE_OFF = None       # disables the relative-noise gate

CONTRAST_QUANTILES = [1, 2, 5, 10]
EXPECTED = {"low_contrast": Enhancement.CLAHE, "blurred": Enhancement.SHARPEN}
MEASUREMENT_FIELDS = [f.name for f in fields(QualityMeasurements)]


# --------------------------------------------------------------------- split

def stratum(stem):
    tokens = (SOURCE_DIR / "labels" / f"{stem}.txt").read_text().split()
    classes = {int(tokens[i]) for i in range(0, len(tokens), 5)}
    return {frozenset(): "negative", frozenset({15}): "cat",
            frozenset({16}): "dog"}.get(frozenset(classes), "cat_and_dog")


def make_split(stems):
    rng = np.random.default_rng(SEED)
    by_stratum = {}
    for stem in sorted(stems):
        by_stratum.setdefault(stratum(stem), []).append(stem)

    split = {}
    for name in sorted(by_stratum):
        members = np.array(by_stratum[name])
        rng.shuffle(members)
        n_dev = round(len(members) * DEV_FRACTION)
        for i, stem in enumerate(members):
            split[stem] = (name, "development" if i < n_dev else "validation")
    return split


# ------------------------------------------------------------- measurements

def load_measurements():
    rows = []
    with open(MEASUREMENTS_CSV, newline="") as file:
        for row in csv.DictReader(file):
            values = {k: float(row[k]) for k in MEASUREMENT_FIELDS}
            for k in ("measured_width", "measured_height"):
                values[k] = int(values[k])
            rows.append({"condition": row["condition"], "image": row["image"],
                         "m": QualityMeasurements(**values)})
    return rows


def ratio(m, kind):
    if m.contrast <= 0:
        return np.nan
    return m.laplacian_variance / m.contrast ** 2 if kind == "sharpness" \
        else m.noise_sigma / m.contrast


def values(rows, condition, getter):
    return np.array([getter(r["m"]) for r in rows
                     if r["condition"] == condition])


# ---------------------------------------------------------------- candidates

def derive_candidates(dev):
    brightness = lambda m: m.brightness
    sharpness = lambda m: ratio(m, "sharpness")
    rel_noise = lambda m: ratio(m, "noise")

    dark_max = values(dev, "dark", brightness).max()
    lc_min = values(dev, "low_contrast", brightness).min()
    if dark_max >= lc_min:
        raise ValueError("No brightness gap between dark and low_contrast")
    dark = (dark_max + lc_min) / 2

    blurred_max = np.nanmax(values(dev, "blurred", sharpness))
    others_min = min(np.nanmin(values(dev, c, sharpness))
                     for c in CONDITIONS if c != "blurred")
    original_sharpness = values(dev, "original", sharpness)
    blur = {"gap_geometric_midpoint": math.sqrt(blurred_max * others_min)}
    if blurred_max >= others_min:
        raise ValueError("No sharpness gap between blurred and other images")
    for q in (1, 5):
        blur[f"original_p{q}"] = float(np.nanpercentile(original_sharpness, q))

    original_contrast = values(dev, "original", lambda m: m.contrast)
    contrast = {f"original_p{q}": float(np.percentile(original_contrast, q))
                for q in CONTRAST_QUANTILES}

    noise = {"off": NOISE_GATE_OFF,
             "noisy_p1": float(np.nanpercentile(
                 values(dev, "noisy", rel_noise), 1))}

    evidence = {
        "dark_max_brightness": float(dark_max),
        "low_contrast_min_brightness": float(lc_min),
        "blurred_max_sharpness": float(blurred_max),
        "other_conditions_min_sharpness": float(others_min),
        "original_relative_noise_p95": float(np.nanpercentile(
            values(dev, "original", rel_noise), 95)),
    }
    return dark, blur, contrast, noise, evidence


def score(rows, enhancer):
    actions = {}
    for r in rows:
        actions.setdefault(r["condition"], []).append(
            enhancer.decide(r["m"]).action)
    return rates(actions)


def rates(actions):
    share = lambda c, pred: (sum(map(pred, actions[c])), len(actions[c]))
    enhanced = lambda a: a != Enhancement.NONE

    out = {
        "false_enhancement_original": share("original", enhanced),
        "clahe_on_low_contrast": share("low_contrast",
                                       lambda a: a == Enhancement.CLAHE),
        "sharpen_on_blurred": share("blurred",
                                    lambda a: a == Enhancement.SHARPEN),
        "enhanced_dark": share("dark", enhanced),
        "enhanced_noisy": share("noisy", enhanced),
        "wrong_enhancement": (
            sum(a == Enhancement.SHARPEN for a in actions["low_contrast"]) +
            sum(a == Enhancement.CLAHE for a in actions["blurred"]),
            len(actions["low_contrast"]) + len(actions["blurred"])),
    }
    out["missed_low_contrast"] = (out["clahe_on_low_contrast"][1] -
                                  out["clahe_on_low_contrast"][0],
                                  out["clahe_on_low_contrast"][1])
    out["missed_blurred"] = (out["sharpen_on_blurred"][1] -
                             out["sharpen_on_blurred"][0],
                             out["sharpen_on_blurred"][1])
    return out


def rate(pair):
    return pair[0] / pair[1] if pair[1] else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def round_thresholds(t):
    return EnhancementThresholds(
        dark_brightness=round(float(t.dark_brightness), 1),
        low_contrast=round(t.low_contrast, 1),
        blur_sharpness=float(f"{t.blur_sharpness:.3g}"),
        max_relative_noise=None
        if t.max_relative_noise is None
        else round(t.max_relative_noise, 3),
        min_contrast=t.min_contrast,
    )


def evaluate_candidates(dev, dark, blur, contrast, noise):
    out = []
    for (b_name, b), (c_name, c), (n_name, n) in itertools.product(
            blur.items(), contrast.items(), noise.items()):
        t = EnhancementThresholds(dark_brightness=dark, low_contrast=c,
                                  blur_sharpness=b, max_relative_noise=n,
                                  min_contrast=MIN_CONTRAST)
        r = score(dev, AdaptiveEnhancer(t))
        out.append({
            "low_contrast_rule": c_name, "blur_rule": b_name,
            "noise_gate": n_name,
            "dark_brightness": dark, "low_contrast": c, "blur_sharpness": b,
            "max_relative_noise": "" if n is None else n,
            "false_enhancement_original": rate(r["false_enhancement_original"]),
            "clahe_on_low_contrast": rate(r["clahe_on_low_contrast"]),
            "sharpen_on_blurred": rate(r["sharpen_on_blurred"]),
            "mean_recall": (rate(r["clahe_on_low_contrast"]) +
                            rate(r["sharpen_on_blurred"])) / 2,
            "enhanced_dark_or_noisy": rate((
                r["enhanced_dark"][0] + r["enhanced_noisy"][0],
                r["enhanced_dark"][1] + r["enhanced_noisy"][1])),
            "wrong_enhancement": rate(r["wrong_enhancement"]),
            "within_budget": rate(r["false_enhancement_original"]) <= FER_BUDGET,
            "_thresholds": t,
        })
    return out


def select(candidates):
    eligible = [c for c in candidates if c["within_budget"]]
    if not eligible:
        raise ValueError("No candidate meets the false-enhancement budget")
    # Highest recall, then fewest dark/noisy enhancements, then most
    # conservative: lowest contrast and blur thresholds, noise gate on
    return min(eligible, key=lambda c: (
        -round(c["mean_recall"], 9), c["enhanced_dark_or_noisy"],
        c["false_enhancement_original"], c["low_contrast"],
        c["blur_sharpness"], c["noise_gate"] == "off"))


# ---------------------------------------------------------------- validation

def validate(enhancer, records, paths, split, csv_rows):
    by_key = {(r["condition"], r["image"]): r["m"] for r in csv_rows}
    decisions, actions = [], {}
    max_measurement_diff = 0.0

    for condition in CONDITIONS:
        for record, path in zip(records, paths[condition]):
            stem = Path(record["file_name"]).stem
            if split[stem][1] != "validation":
                continue

            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            result = enhancer.process(image)

            if result.image.shape != image.shape or \
                    not np.array_equal(result.original, image):
                raise RuntimeError(f"Original not preserved for {path}")

            stored = by_key[(condition, stem)]
            for name in ("brightness", "contrast", "laplacian_variance",
                         "noise_sigma"):
                max_measurement_diff = max(max_measurement_diff, abs(
                    getattr(result.measurements, name) - getattr(stored, name)))

            actions.setdefault(condition, []).append(result.action)
            d = result.decision
            decisions.append({
                "condition": condition, "image": stem,
                "stratum": split[stem][0],
                "action": result.action.value,
                "flags": "|".join(d.flags),
                **{k: round(getattr(result.measurements, k), 4) for k in
                   ("brightness", "contrast", "laplacian_variance",
                    "noise_sigma")},
                "normalized_sharpness": "" if d.normalized_sharpness is None
                else round(d.normalized_sharpness, 6),
                "relative_noise": "" if d.relative_noise is None
                else round(d.relative_noise, 6),
                "reasoning": d.reasoning,
            })

    return decisions, actions, max_measurement_diff


def summary_rows(split_name, r):
    out = []
    for metric, (k, n) in r.items():
        low, high = wilson(k, n)
        out.append({"split": split_name, "metric": metric, "count": k, "n": n,
                    "rate": round(k / n, 4), "ci95_low": round(low, 4),
                    "ci95_high": round(high, 4)})
    return out


def distribution_rows(split_name, actions):
    return [{"split": split_name, "condition": c, "action": a.value,
             "count": sum(x == a for x in actions[c]),
             "share": round(sum(x == a for x in actions[c]) / len(actions[c]), 4)}
            for c in CONDITIONS for a in Enhancement]


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records, paths = image_paths()
    stems = [Path(r["file_name"]).stem for r in records]
    split = make_split(stems)

    write_csv(OUTPUT_DIR / "split.csv", [
        {"image": s, "stratum": split[s][0], "split": split[s][1]}
        for s in sorted(stems)])

    csv_rows = load_measurements()
    dev = [r for r in csv_rows if split[r["image"]][1] == "development"]

    dark, blur, contrast, noise, evidence = derive_candidates(dev)
    candidates = evaluate_candidates(dev, dark, blur, contrast, noise)
    chosen = select(candidates)
    thresholds = round_thresholds(chosen["_thresholds"])

    write_csv(OUTPUT_DIR / "candidates.csv", [
        {k: round(v, 6) if isinstance(v, float) else v
         for k, v in c.items() if k != "_thresholds"} for c in candidates])

    enhancer = AdaptiveEnhancer(thresholds)
    dev_actions = {}
    for r in dev:
        dev_actions.setdefault(r["condition"], []).append(
            enhancer.decide(r["m"]).action)
    decisions, val_actions, diff = validate(enhancer, records, paths, split,
                                            csv_rows)
    dev_rates, val_rates = rates(dev_actions), rates(val_actions)

    write_csv(OUTPUT_DIR / "decisions.csv", decisions)
    write_csv(OUTPUT_DIR / "summary.csv",
              summary_rows("development", dev_rates) +
              summary_rows("validation", val_rates))
    write_csv(OUTPUT_DIR / "action_distribution.csv",
              distribution_rows("development", dev_actions) +
              distribution_rows("validation", val_actions))

    defaults_match = thresholds == EnhancementThresholds()
    policy = {
        "thresholds": asdict(thresholds),
        "selected_candidate": {k: chosen[k] for k in
                               ("low_contrast_rule", "blur_rule", "noise_gate")},
        "unrounded": {k: chosen[k] for k in
                      ("dark_brightness", "low_contrast", "blur_sharpness",
                       "max_relative_noise")},
        "evidence": evidence,
        "false_enhancement_budget": FER_BUDGET,
        "split": {"seed": SEED, "development_fraction": DEV_FRACTION,
                  "development_sources": sum(v[1] == "development"
                                             for v in split.values()),
                  "validation_sources": sum(v[1] == "validation"
                                            for v in split.values())},
        "adaptive_enhancer_defaults_match": defaults_match,
        "max_live_vs_csv_measurement_difference": diff,
    }
    with open(OUTPUT_DIR / "selected_policy.json", "w") as file:
        json.dump(policy, file, indent=2)

    print("Split:", policy["split"])
    print("\nCandidates within budget (development):")
    print(f"{'contrast':<14}{'blur':<24}{'noise':<10}{'FER':>7}"
          f"{'CLAHE|lc':>10}{'sharp|bl':>10}{'dark/noisy':>11}")
    for c in sorted(candidates, key=lambda c: (c["low_contrast"],
                                               c["blur_sharpness"])):
        mark = "*" if c is chosen else " " if c["within_budget"] else "x"
        print(f"{mark}{c['low_contrast_rule']:<13}{c['blur_rule']:<24}"
              f"{c['noise_gate']:<10}{c['false_enhancement_original']:>7.3f}"
              f"{c['clahe_on_low_contrast']:>10.3f}"
              f"{c['sharpen_on_blurred']:>10.3f}"
              f"{c['enhanced_dark_or_noisy']:>11.3f}")
    print("(* selected, x over budget)")
    print("\nSelected thresholds:", asdict(thresholds))
    print("Evidence:", {k: round(v, 4) for k, v in evidence.items()})
    print(f"AdaptiveEnhancer defaults match: {defaults_match}")
    print(f"Max live vs CSV measurement difference: {diff:.2e}")

    print(f"\n{'metric':<28}{'development':>22}{'validation':>22}")
    for metric in dev_rates:
        cells = []
        for r in (dev_rates, val_rates):
            k, n = r[metric]
            low, high = wilson(k, n)
            cells.append(f"{k:>3}/{n:<3} {k / n:5.1%} [{low:.2f},{high:.2f}]")
        print(f"{metric:<28}{cells[0]:>22}{cells[1]:>22}")

    if not defaults_match:
        print("\nWARNING: update EnhancementThresholds defaults to the "
              "selected thresholds above.")


if __name__ == "__main__":
    main()
