"""CSV/JSON artifacts and standalone report plots (no interactive dependencies)."""

import csv
import json
from pathlib import Path

from src.evaluation.dataset_manifest import write_json_new


def write_csv_new(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_results(output, metrics, comparisons, *, context=None):
    output = Path(output)
    context = context or {}
    metrics = {k: [dict(row, **context) for row in values] for k, values in metrics.items()}
    comparisons = [dict(row, **context) for row in comparisons]
    write_csv_new(output / "summary.csv", metrics["summary"])
    write_csv_new(output / "per_breed.csv", metrics["per_breed"])
    write_csv_new(output / "confusion_counts.csv", metrics["confusion_counts"])
    write_csv_new(output / "paired_comparisons.csv", comparisons)
    comparison_plots(output, metrics["summary"], comparisons)
    write_json_new(output / "metrics.json", dict(metrics, paired_comparisons=comparisons,
                   **context, status="pilot_complete" if context.get("mode") == "pilot" else "complete",
                   metric_units="fractions, latency in milliseconds"))


def comparison_plots(output, summaries, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["A: oracle species", "B: standard YOLO", "C: adaptive YOLO"]
    for scope in ("dog", "cat", "combined"):
        rows = [r for r in summaries if r["scope"] == scope]
        if not rows or not rows[0]["n"]:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        x = np.arange(3)
        for offset, key, label in ((-.18, "top1_accuracy", "Top-1"), (.18, "top3_accuracy", "Top-3")):
            axes[0].bar(x + offset, [r[key] for r in rows], width=.36, label=label)
        axes[0].set(ylabel="Overall breed accuracy", ylim=(0, 1))
        axes[0].legend()
        for offset, key, label in ((-.18, "macro_f1", "Macro F1"), (.18, "weighted_f1", "Weighted F1")):
            axes[1].bar(x + offset, [r[key] for r in rows], width=.36, label=label)
        axes[1].set(ylabel="Breed F1", ylim=(0, 1))
        axes[1].legend()
        for offset, key, label in ((-.18, "latency_median_ms", "Median"), (.18, "latency_p95_ms", "p95")):
            axes[2].bar(x + offset, [r[key] for r in rows], width=.36, label=label)
        axes[2].set(ylabel="Warmed batch-one latency (ms)")
        axes[2].legend()
        for ax in axes:
            ax.set_xticks(x, labels, rotation=18, ha="right")
        prefix = "PILOT — " if rows[0].get("mode") == "pilot" else ""
        protocol = rows[0].get("protocol", "strict")
        caveat = " — NOT leakage-free" if protocol == "stanford-official-v1" else ""
        fig.suptitle(f"{prefix}{protocol}{caveat}\n{scope}, n={rows[0]['n']} (A has known species)")
        fig.tight_layout()
        fig.savefig(Path(output) / f"comparison_{scope}.png", dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, row in enumerate(comparisons):
        delta = row["delta_other_minus_base"]
        ax.plot([row["ci95_lower"], row["ci95_upper"]], [i, i], color="tab:blue")
        ax.plot(delta, i, "o", color="tab:blue")
    ax.set_yticks(range(len(comparisons)), [f"{r['scope']} {r['other']}−{r['base']} {r['metric']}" for r in comparisons])
    ax.axvline(0, color="gray", linestyle="--")
    prefix = "PILOT — " if comparisons and comparisons[0].get("mode") == "pilot" else ""
    protocol = comparisons[0].get("protocol", "strict") if comparisons else "strict"
    caveat = " — NOT leakage-free" if protocol == "stanford-official-v1" else ""
    ax.set(xlabel="Accuracy difference (fraction), paired bootstrap 95% CI",
           title=f"{prefix}{protocol}{caveat}\nPaired comparisons on identical images")
    fig.tight_layout()
    fig.savefig(Path(output) / "paired_accuracy_deltas.png", dpi=180)
    plt.close(fig)


def set_status(output, status, **details):
    # Only this run's own status is updated. All substantive artifacts use 'x'.
    path = Path(output) / "status.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(dict(status=status, **details), stream, indent=2, allow_nan=False)
    temporary.replace(path)
