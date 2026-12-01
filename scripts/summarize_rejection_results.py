"""Summarize matched rejection benchmark artifacts and make review plots."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.rejection_benchmark import load_manifest, scored_rows
from src.rejection import decide


def rows_for(manifest_path, scores_path):
    manifest = load_manifest(Path(manifest_path))
    scores = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    return manifest, scored_rows(scores, manifest)


def summarize(rows, policy=None):
    out = {k: 0 for k in ("total", "scored", "no_detection", "known_scored",
                          "unknown_scored", "accepted", "accepted_known",
                          "accepted_unknown", "correct_known")}
    for row in rows:
        out["total"] += 1
        if row["state"] == "no_detection":
            out["no_detection"] += 1
            continue
        out["scored"] += 1
        key = "known_scored" if row["known"] else "unknown_scored"
        out[key] += 1
        accepted = policy is None or decide(row["scores"], row["species"], policy)["state"] == "accepted"
        if accepted:
            out["accepted"] += 1
            if row["known"]:
                out["accepted_known"] += 1
                out["correct_known"] += int(row["correct"])
            else:
                out["accepted_unknown"] += 1
    out["known_false_rejection_rate"] = ((out["known_scored"] - out["accepted_known"]) /
                                           out["known_scored"] if out["known_scored"] else None)
    out["unknown_false_acceptance_scored"] = (out["accepted_unknown"] / out["unknown_scored"]
                                               if out["unknown_scored"] else None)
    out["coverage"] = out["accepted"] / out["total"] if out["total"] else None
    out["scored_coverage"] = out["scored"] / out["total"] if out["total"] else None
    out["accepted_accuracy"] = (out["correct_known"] / out["accepted_known"]
                                 if out["accepted_known"] else None)
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    outdir = root / "runs" / "rejection"
    manifest, dev_rows = rows_for(root / "data/rejection/manifest.json", outdir / "development_v2.json")
    _, test_rows = rows_for(root / "data/rejection/manifest.json", outdir / "heldout_v2.json")
    report = json.loads((outdir / "report_v2.json").read_text(encoding="utf-8"))
    policy = json.loads((outdir / "policy_v2.json").read_text(encoding="utf-8"))
    summary = {
        "manifest_sha256": report["manifest_sha256"],
        "policy_sha256": report["policy_sha256"],
        "development": {"standard": summarize(dev_rows), "rejection": summarize(dev_rows, policy)},
        "heldout": {"standard": summarize(test_rows), "rejection": summarize(test_rows, policy)},
        "heldout_report_metrics": report["metrics"],
        "failure_examples": [],
    }
    for row in test_rows:
        decision = None if row["state"] == "no_detection" else decide(row["scores"], row["species"], policy)
        if row["state"] == "no_detection" or (not row["known"] and decision and decision["state"] == "accepted") or (row["known"] and decision and decision["state"] == "rejected"):
            summary["failure_examples"].append({"id": row["id"], "category": row["category"],
                "state": row["state"], "species": row.get("species"), "breed": row.get("breed"),
                "correct": row.get("correct"), "rejection_reasons": None if decision is None else decision["rejection_reasons"]})
    (outdir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (outdir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["partition", "policy", "known_false_rejection_rate", "unknown_false_acceptance_scored", "coverage", "scored_coverage", "accepted_accuracy", "total", "scored", "no_detection"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for part, rows in (("development", dev_rows), ("heldout", test_rows)):
            for label, pol in (("standard", None), ("rejection", policy)):
                d = summarize(rows, pol); w.writerow({"partition": part, "policy": label, **{k: d.get(k) for k in fields[2:]}})
    try:
        import matplotlib.pyplot as plt
        for route, points in report["metrics"]["risk_coverage_known_scored_by_route"].items():
            valid = [p for p in points if p["risk"] is not None]
            if valid:
                plt.plot([p["coverage"] for p in valid], [p["risk"] for p in valid], label=route)
        plt.xlabel("Known scored coverage"); plt.ylabel("Risk (1 - accepted accuracy)"); plt.legend(); plt.grid(True, alpha=.3); plt.tight_layout()
        plt.savefig(outdir / "risk_coverage.png", dpi=160); plt.close()
        au = report["metrics"]["auroc_unknown_positive_by_route"].get("dog", {})
        labels = [k for k, v in au.items() if v is not None]
        if labels:
            plt.bar(labels, [au[k] for k in labels]); plt.ylim(0, 1)
            plt.ylabel("AUROC"); plt.title("Held-out unknown score AUROC (dog route)")
            plt.xticks(rotation=30, ha="right"); plt.grid(axis="y", alpha=.3); plt.tight_layout()
            plt.savefig(outdir / "score_auroc.png", dpi=160); plt.close()
    except ImportError:
        pass
    (outdir / "benchmark_reproducibility.md").write_text("""# Unknown-animal rejection benchmark\n\nThis draft uses the fixed 820-row manifest and matched v2 score caches. Thresholds were fit on development only with `min_msp` and a maximum 5% known-pet rejection constraint, then frozen for held-out evaluation. The standard baseline accepts every scored candidate; no-detection remains uncovered.\n\nCommands:\n\n```text\npython -B -m scripts.rejection_benchmark validate --manifest data/rejection/manifest.json\npython -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition development --model-root <original PetVision>/models --device cuda:0 --output runs/rejection/development_v2.json\npython -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition heldout --model-root <original PetVision>/models --device cuda:0 --output runs/rejection/heldout_v2.json\npython -B -m scripts.rejection_benchmark develop --manifest data/rejection/manifest.json --scores runs/rejection/development_v2.json --rule min_msp --max-known-rejection 0.05 --output runs/rejection/policy_v2.json\npython -B -m scripts.rejection_benchmark evaluate --manifest data/rejection/manifest.json --scores runs/rejection/heldout_v2.json --policy runs/rejection/policy_v2.json --output runs/rejection/report_v2.json\npython -B scripts/summarize_rejection_results.py\n```\n\nThe wildlife evaluation contains only 5 foxes and 5 wolves in each partition. It is an exploratory rejection check, not a claim of general open-set recognition. Stuffed and printed animals were not quantitatively evaluated. Reused presentation images remain qualitative evidence only.\n""", encoding="utf-8")
    print(json.dumps(summary["heldout"], indent=2))


if __name__ == "__main__":
    main()
