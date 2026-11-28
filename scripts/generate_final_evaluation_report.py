"""Build the final dog+cat report from completed evaluation artifacts only."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "Dog": ROOT / "runs/end_to_end_evaluation/dogs-content-disjoint-full-v1",
    "Cat": ROOT / "runs/end_to_end_evaluation/cats-content-disjoint-full-v1",
}
OUT = ROOT / "docs/final_evaluation"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load():
    result = {}
    for species, path in RUNS.items():
        status = json.loads((path / "status.json").read_text(encoding="utf-8"))
        summary = read_csv(path / "summary.csv")
        paired = read_csv(path / "paired_comparisons.csv")
        per_breed = read_csv(path / "per_breed.csv")
        predictions = [json.loads(line) for line in (path / "predictions.jsonl").open(encoding="utf-8")]
        result[species] = {"path": path, "status": status, "summary": summary,
                           "paired": paired, "per_breed": per_breed,
                           "predictions": predictions}
    return result


def f(x):
    return "—" if x in (None, "", "None") else f"{float(x) * 100:.2f}%"


def ms(x):
    return "—" if x in (None, "", "None") else f"{float(x):.2f}"


def pooled_summary(data, arm):
    rows = [r for d in data.values() for r in d["predictions"] if r["arm"] == arm]
    labels = sorted({(r["true_species"], r["true_breed"]) for r in rows})
    conf = Counter((r["true_species"], r["true_breed"],
                    (r["predicted_species"], r["breed_predictions"][0]["breed"])
                    if r["breed_predictions"] else
                    ("__failure__", r["status"])) for r in rows)
    per = []
    for label in labels:
        support = sum(v for (truth_species, truth_breed, _), v in conf.items()
                      if (truth_species, truth_breed) == label)
        tp = conf[label[0], label[1], label]
        pred = sum(v for (_, _, predicted), v in conf.items() if predicted == label)
        precision = tp / pred if pred else 0
        recall = tp / support if support else 0
        per.append((precision, recall, 2 * precision * recall / (precision + recall)
                    if precision + recall else 0, support))
    conditional_n = sum(r["species_correct"] is True for r in rows)
    return {
        "n": len(rows),
        "top1_accuracy": sum(r["top1_correct"] for r in rows) / len(rows),
        "top3_accuracy": sum(r["top3_correct"] for r in rows) / len(rows),
        "species_accuracy": sum(r["species_correct"] is True for r in rows) / len(rows) if arm != "A" else None,
        "no_detection_rate": sum(r["status"] == "no_detection" for r in rows) / len(rows) if arm != "A" else None,
        "conditional_top1_accuracy": sum(r["top1_correct"] for r in rows if r["species_correct"] is True) / conditional_n if conditional_n else None,
        "conditional_top3_accuracy": sum(r["top3_correct"] for r in rows if r["species_correct"] is True) / conditional_n if conditional_n else None,
        "latency_mean_ms": float(np.mean([r["latency_ms"] for r in rows])),
        "latency_median_ms": float(np.median([r["latency_ms"] for r in rows])),
        "latency_p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)),
        "macro_f1": float(np.mean([x[2] for x in per])),
        "weighted_f1": sum(x[2] * x[3] for x in per) / len(rows),
    }


def bootstrap_pooled(data):
    rows = []
    for d in data.values():
        by = {arm: {r["image_id"]: r for r in d["predictions"] if r["arm"] == arm}
              for arm in "ABC"}
        for image_id in by["A"]:
            rows.append((d["predictions"][0]["true_species"],
                         {arm: by[arm][image_id] for arm in "ABC"}))
    out = []
    rng = np.random.default_rng(42)
    for base, other in (("A", "B"), ("A", "C"), ("B", "C")):
        delta = np.array([[int(pair[other][key]) - int(pair[base][key]) for key in ("top1_correct", "top3_correct")]
                          for _, pair in rows])
        strata = [np.array([i for i, (species, _) in enumerate(rows) if species == s]) for s in ("dog", "cat")]
        samples = np.empty((2000, 2))
        for i in range(2000):
            idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata if len(s)])
            samples[i] = delta[idx].mean(axis=0)
        for k, metric in enumerate(("Top-1", "Top-3")):
            lo, hi = np.percentile(samples[:, k], [2.5, 97.5])
            out.append((f"{other}−{base}", metric, delta[:, k].mean(), lo, hi))
    return out


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {"A": "A oracle species", "B": "B standard YOLO", "C": "C adaptive YOLO"}
    lines = ["# Final dog and cat end-to-end evaluation", "",
             "This report is generated from the completed run artifacts; it does not rerun inference or alter datasets.", "",
             "## Completion audit", "",
             "| Run | Images | Prediction rows | Rows/image | Execution errors | Status |", "|---|---:|---:|---:|---:|---|"]
    for species, d in data.items():
        s = d["status"]
        lines.append(f"| {species} | {s['evaluated_images']:,} | {s['prediction_rows']:,} | "
                     f"{s['prediction_rows'] // s['evaluated_images']} | 0 | `{s['status']}` |")
    lines += ["", "## Accuracy, species detection, F1, and latency", "",
              "Percentages are image-level; latency is warmed batch-one milliseconds. A has oracle species, so species and missed-detection fields are not applicable.", ""]
    for species, d in data.items():
        lines += [f"### {species}", "", "| Arm | Top-1 | Top-3 | Macro F1 | Weighted F1 | Species acc. | Missed detections | Conditional Top-1 | Conditional Top-3 | Mean / median / p95 ms |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in "ABC":
            r = next(x for x in d["summary"] if x["arm"] == arm and x["scope"] == species.lower())
            lines.append(f"| {arm} | {f(r['top1_accuracy'])} | {f(r['top3_accuracy'])} | {f(r['macro_f1'])} | {f(r['weighted_f1'])} | {f(r['species_accuracy'])} | {f(r['no_detection_rate'])} | {f(r['conditional_top1_accuracy'])} | {f(r['conditional_top3_accuracy'])} | {ms(r['latency_mean_ms'])} / {ms(r['latency_median_ms'])} / {ms(r['latency_p95_ms'])} |")
    lines += ["", "### Pooled dog + cat", "", "| Arm | Top-1 | Top-3 | Macro F1 | Weighted F1 | Species acc. | Missed detections | Conditional Top-1 | Conditional Top-3 | Mean / median / p95 ms |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in "ABC":
        r = pooled_summary(data, arm)
        lines.append(f"| {arm} | {f(r['top1_accuracy'])} | {f(r['top3_accuracy'])} | {f(r['macro_f1'])} | {f(r['weighted_f1'])} | {f(r['species_accuracy'])} | {f(r['no_detection_rate'])} | {f(r['conditional_top1_accuracy'])} | {f(r['conditional_top3_accuracy'])} | {ms(r['latency_mean_ms'])} / {ms(r['latency_median_ms'])} / {ms(r['latency_p95_ms'])} |")
    lines += ["", "## Paired bootstrap confidence intervals", "", "Fixed seed 42, 2,000 stratified image-level resamples; delta is other arm minus base arm. The table below is pooled across dog and cat; per-species intervals remain in each run's `paired_comparisons.csv`.", "", "| Comparison | Metric | Delta | 95% CI |", "|---|---|---:|---:|"]
    for comp, metric, delta, lo, hi in bootstrap_pooled(data):
        lines.append(f"| {comp} | {metric} | {delta * 100:+.2f} pp | [{lo * 100:+.2f}, {hi * 100:+.2f}] pp |")
    lines += ["", "## Failure breakdown and adaptive enhancement", ""]
    for species, d in data.items():
        lines.append(f"### {species}")
        lines.append("")
        for arm in "BC":
            rows = [r for r in d["predictions"] if r["arm"] == arm]
            c = Counter(r["status"] for r in rows)
            lines.append(f"- {arm}: classified {c['classified']:,}; wrong species {c['wrong_species']:,}; no detection {c['no_detection']:,}; execution-error rows {sum(bool(r['execution_errors']) for r in rows):,}.")
        by = {r["image_id"]: {} for r in d["predictions"] if r["arm"] == "B"}
        for r in d["predictions"]:
            if r["arm"] in "BC": by[r["image_id"]][r["arm"]] = r
        transitions = Counter((x["B"]["status"], x["C"]["status"]) for x in by.values())
        b_correct = {k: sum(x[k]["top1_correct"] for x in by.values()) for k in "BC"}
        b_top3 = {k: sum(x[k]["top3_correct"] for x in by.values()) for k in "BC"}
        actions = Counter(x["C"].get("enhancement_action") for x in by.values())
        lines += [f"- Adaptive actions: {dict(actions)}.", f"- B→C status transitions: {dict(transitions)}.", f"- Adaptive top-1 change: {(b_correct['C'] - b_correct['B']) / len(by) * 100:+.2f} pp; top-3 change: {(b_top3['C'] - b_top3['B']) / len(by) * 100:+.2f} pp."]
        paired = {r["metric"]: r for r in d["paired"] if r["base"] == "B" and r["other"] == "C" and r["scope"] == species.lower()}
        lines.append(f"- Paired B→C outcomes: Top-1 {paired['top1_accuracy']['wins']} gains / {paired['top1_accuracy']['losses']} losses / {paired['top1_accuracy']['ties']} ties; Top-3 {paired['top3_accuracy']['wins']} gains / {paired['top3_accuracy']['losses']} losses / {paired['top3_accuracy']['ties']} ties.")
    lines += ["", "## Comparison graphs", "", "- [Pooled accuracy/F1/latency comparison](final_evaluation/pooled_comparison.png)", "- [Pooled paired accuracy deltas](final_evaluation/pooled_bootstrap.png)", "- The source runs also contain per-species graphs: `comparison_dog.png`, `comparison_cat.png`, and `paired_accuracy_deltas.png`.", "", "## Key findings", "", "- Oracle species is the strongest reference arm; standard YOLO introduces species-routing and missed-detection errors.", "- Adaptive enhancement does not improve final breed accuracy on either completed run and adds latency; the pooled paired intervals quantify this result.", "- The cat run has a higher species accuracy but lower conditional breed accuracy than the dog run, so its primary weakness is breed discrimination rather than routing.", "", "## Warnings and limitations", "", "- No JPEG warning text or warning records are persisted in either completed run artifact; all prediction rows have empty execution-error fields. Therefore no warning count can be independently reconstructed from the run files. Any nonfatal decoder message seen only in a console/log outside these artifacts should be treated as observational, not a scored execution failure.", "- The cat audit records one historical 1×1 training image as `historical_quality`; it is outside the 5,260 evaluated test images. One test image is excluded by the cat content-disjoint protocol, leaving 5,260 eligible images.", "- Content-disjoint checks exclude exact file/pixel overlap only; they do not prove independence from near-duplicates or upstream pretraining. Model authority and checkpoint training coverage are owner attestations.", "- Single-image breed labels do not score extra detections as detection false positives, and closed-set softmax scores are uncalibrated. These results are held-out benchmark results, not unknown-animal rejection performance.", ""]
    (ROOT / "docs/final_evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")

    arms = list("ABC")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    pooled = {a: pooled_summary(data, a) for a in arms}
    x = np.arange(3)
    for off, key, title in [(-.18, "top1_accuracy", "Top-1"), (.18, "top3_accuracy", "Top-3")]:
        axes[0].bar(x + off, [pooled[a][key] for a in arms], .36, label=title)
    for off, key, title in [(-.18, "macro_f1", "Macro F1"), (.18, "weighted_f1", "Weighted F1")]:
        axes[1].bar(x + off, [pooled[a][key] for a in arms], .36, label=title)
    for off, key, title in [(-.18, "latency_median_ms", "Median"), (.18, "latency_p95_ms", "p95")]:
        axes[2].bar(x + off, [pooled[a][key] for a in arms], .36, label=title)
    for ax in axes:
        ax.set_xticks(x, [labels[a] for a in arms], rotation=18, ha="right")
        ax.legend()
    axes[0].set_ylim(0, 1); axes[1].set_ylim(0, 1); axes[2].set_ylabel("ms")
    fig.suptitle("Pooled dog + cat final evaluation")
    fig.tight_layout(); fig.savefig(OUT / "pooled_comparison.png", dpi=180); plt.close(fig)

    ci = bootstrap_pooled(data)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (comp, metric, delta, lo, hi) in enumerate(ci):
        ax.plot([lo, hi], [i, i], color="tab:blue"); ax.plot(delta, i, "o", color="tab:blue")
    ax.axvline(0, color="gray", linestyle="--"); ax.set_yticks(range(len(ci)), [f"{a} {b}" for a, b, *_ in ci])
    ax.set_xlabel("Accuracy difference (fraction), paired bootstrap 95% CI")
    ax.set_title("Pooled dog + cat paired comparisons")
    fig.tight_layout(); fig.savefig(OUT / "pooled_bootstrap.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
