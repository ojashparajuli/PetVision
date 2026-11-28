"""Create tables, plots, and a report from completed policy comparisons."""

import csv
import json
import math
from pathlib import Path


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, centre - half), min(1, centre + half)


def read_rows(root):
    rows = []
    for path in sorted(Path(root).glob("*/**/comparison.csv")):
        partition, condition = path.relative_to(root).parts[:2]
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                row["partition"] = partition
                row["condition"] = condition
                for key in row:
                    if key not in {"arm", "partition", "condition"}:
                        row[key] = float(row[key])
                rows.append(row)
    if not rows:
        raise ValueError(f"No comparison CSVs under {root}")
    return rows


def summarize(rows):
    for row in rows:
        n = int(row["enhanced_images"] / row["enhancement_frequency"] \
                if row["enhancement_frequency"] else 0)
        # All rows in a comparison have the same image count; recover it from
        # the corresponding JSON when the arm enhanced nothing.
        directory = Path(row["_path"]).parent
        document = json.loads((directory / "comparison.json").read_text())
        n = int(document["images"])
        for kind in ("recovered", "harmed"):
            count = int(row[f"{kind}_images"])
            lo, hi = wilson(count, n)
            row[f"{kind}_images_ci95_lower"] = lo
            row[f"{kind}_images_ci95_upper"] = hi
        row["diagnostic"] = row["partition"] == "development"
        row.pop("_path", None)
    return rows


def write_outputs(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = {"standard": "Standard YOLO", "adaptive_v1": "Adaptive V1",
            "adaptive_v2": "Adaptive V2"}
    colors = {"standard": "#2a78d6", "adaptive_v1": "#eb6834",
              "adaptive_v2": "#1baf7a"}
    groups = sorted({(r["partition"], r["condition"]) for r in rows})
    labels = [f"{p}\n{c}" for p, c in groups]
    for metric, filename, title in (("mAP50", "map50.png", "mAP50"),
                                    ("mAP50-95", "map50_95.png", "mAP50-95")):
        fig, ax = plt.subplots(figsize=(max(10, len(groups) * 1.5), 6))
        x = list(range(len(groups)))
        width = .24
        for index, arm in enumerate(arms):
            values = [next(r[metric] for r in rows if r["partition"] == p
                           and r["condition"] == c and r["arm"] == arm)
                      for p, c in groups]
            ax.bar([v + (index - 1) * width for v in x], values, width,
                   label=arms[arm], color=colors[arm])
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for arm in ("adaptive_v1", "adaptive_v2"):
        selected = [r for r in rows if r["arm"] == arm]
        axes[0].scatter([r["enhancement_frequency"] for r in selected],
                        [r["latency_mean_ms"] for r in selected],
                        label=arms[arm], color=colors[arm])
        axes[1].scatter([r["recovered_images"] - r["harmed_images"] for r in selected],
                        [r["mAP50"] for r in selected],
                        label=arms[arm], color=colors[arm])
    axes[0].set(xlabel="Enhancement frequency", ylabel="Policy latency (ms)")
    axes[1].set(xlabel="Recovered images − harmed images", ylabel="mAP50")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "frequency_latency_effects.png", dpi=160)
    plt.close(fig)

    policy = Path("runs/adaptive_enhancement_v2/selected_policy.json")
    document = json.loads(policy.read_text())
    with (output / "report.md").open("w") as file:
        file.write("# Three-arm adaptive enhancement comparison\n\n")
        file.write("V2 parameters were frozen before evaluation. Development is "
                   "diagnostic only; validation and external results are reported "
                   "separately and are not pooled. AP uses the low-confidence "
                   "validation threshold (`conf=0.001`).\n\n")
        file.write(f"Frozen policy: `{policy}`; development images: "
                   f"{document['provenance']['images']}; SHA-256 recorded in each "
                   "comparison JSON.\n\n")
        file.write("Recovered/harmed image intervals are Wilson 95% intervals; "
                   "detector latency is CUDA-synchronized deployment-confidence "
                   "timing.\n\n")
        file.write("| Partition | Condition | Arm | Images | mAP50 | mAP50-95 | "
                   "Precision | Recall | F1 | Enhanced | Frequency | Recovered "
                   "detections | Harmed detections | Mean detector ms |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            n = int(json.loads((Path(root) / r["partition"] / r["condition"] /
                                "comparison.json").read_text())["images"])
            file.write(f"| {r['partition']} {'(diagnostic)' if r['diagnostic'] else ''} | "
                       f"{r['condition']} | {r['arm']} | {n} | {r['mAP50']:.4f} | "
                       f"{r['mAP50-95']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                       f"{r['F1']:.4f} | {int(r['enhanced_images'])} | "
                       f"{r['enhancement_frequency']:.3f} | "
                       f"{int(r['recovered_detections'])} | {int(r['harmed_detections'])} | "
                       f"{r['detector_latency_mean_ms']:.2f} |\n")


def main():
    global root
    root = Path("runs/policy_comparison_suite")
    rows = []
    for path in sorted(root.glob("*/**/comparison.csv")):
        partition, condition = path.relative_to(root).parts[:2]
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                row["partition"], row["condition"], row["_path"] = partition, condition, str(path)
                for key in row:
                    if key not in {"arm", "partition", "condition", "_path"}:
                        row[key] = float(row[key])
                rows.append(row)
    write_outputs(summarize(rows), root)
    print(f"Wrote {root / 'summary.csv'}, graphs, and {root / 'report.md'}")


if __name__ == "__main__":
    main()
