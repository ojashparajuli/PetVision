"""Failure-aware image-level metrics and paired image bootstrap comparisons."""

from collections import Counter
from itertools import combinations

import numpy as np

from src.evaluation.end_to_end import ARMS


def qualified(species, breed):
    return f"{species}::{breed}"


def predicted_label(row):
    if row["breed_predictions"]:
        return qualified(row["predicted_species"], row["breed_predictions"][0]["breed"])
    return "__no_detection__" if row["status"] == "no_detection" else "__classification_failure__"


def summarize(rows, class_names):
    """Macro averages use the configured breeds, including zero-support classes.

    Failure columns count false negatives but are not averaged as extra breeds.
    Species-specific groups select rows by TRUE species.
    """
    summaries, per_breed, confusions = [], [], []
    for arm in ARMS:
        for scope in ("dog", "cat", "combined"):
            selected = [r for r in rows if r["arm"] == arm and
                        (scope == "combined" or r["true_species"] == scope)]
            n = len(selected)
            species = [s for s in class_names if any(r["true_species"] == s for r in rows)] \
                if scope == "combined" else [scope]
            labels = [qualified(s, b) for s in species for b in class_names.get(s, [])]
            pairs = Counter((qualified(r["true_species"], r["true_breed"]), predicted_label(r))
                            for r in selected)
            confusions.extend({"arm": arm, "scope": scope, "true_label": a,
                               "predicted_label": b, "count": count}
                              for (a, b), count in sorted(pairs.items()))
            support = Counter(a for a, _ in pairs.elements())
            predicted = Counter(b for _, b in pairs.elements())
            breed_rows = []
            for label in labels:
                tp = pairs[label, label]
                p = tp / predicted[label] if predicted[label] else 0.0
                recall = tp / support[label] if support[label] else 0.0
                f1 = 2 * p * recall / (p + recall) if p + recall else 0.0
                matching = [r for r in selected if qualified(r["true_species"], r["true_breed"]) == label]
                breed_rows.append({"arm": arm, "scope": scope, "breed": label,
                    "support": support[label], "precision": p, "recall": recall, "f1": f1,
                    "top1_accuracy": recall if support[label] else None,
                    "top3_accuracy": sum(r["top3_correct"] for r in matching) / len(matching) if matching else None,
                    "no_detection_count": sum(r["status"] == "no_detection" for r in matching),
                    "classification_failure_count": sum(not r["breed_predictions"] and r["status"] != "no_detection" for r in matching)})
            per_breed.extend(breed_rows)
            conditional = [r for r in selected if r["species_correct"] is True]
            latency = np.array([r["latency_ms"] for r in selected], dtype=float)
            summary = {"arm": arm, "approach": ARMS[arm], "scope": scope, "n": n,
                "top1_accuracy": sum(r["top1_correct"] for r in selected) / n if n else None,
                "top3_accuracy": sum(r["top3_correct"] for r in selected) / n if n else None,
                "species_accuracy": sum(r["species_correct"] is True for r in selected) / n if n and arm != "A" else None,
                "no_detection_rate": sum(r["status"] == "no_detection" for r in selected) / n if n and arm != "A" else None,
                "conditional_species_n": len(conditional) if arm != "A" else None,
                "conditional_top1_accuracy": sum(r["top1_correct"] for r in conditional) / len(conditional) if conditional else None,
                "conditional_top3_accuracy": sum(r["top3_correct"] for r in conditional) / len(conditional) if conditional else None,
                "execution_error_rows": sum(bool(r["execution_errors"]) for r in selected),
                "latency_mean_ms": float(latency.mean()) if n else None,
                "latency_median_ms": float(np.median(latency)) if n else None,
                "latency_p95_ms": float(np.percentile(latency, 95)) if n else None}
            for metric in ("precision", "recall", "f1"):
                summary[f"macro_{metric}"] = float(np.mean([r[metric] for r in breed_rows])) if n else None
                summary[f"weighted_{metric}"] = sum(r[metric] * r["support"] for r in breed_rows) / n if n else None
            summaries.append(summary)
    return {"summary": summaries, "per_breed": per_breed, "confusion_counts": confusions}


def validate_pairs(rows):
    lookup = {arm: {} for arm in ARMS}
    for row in rows:
        if row["arm"] not in lookup or row["image_id"] in lookup[row["arm"]]:
            raise ValueError("Duplicate image ID / unknown arm in paired predictions")
        lookup[row["arm"]][row["image_id"]] = row
    ids = set(lookup["A"])
    if not ids or any(set(group) != ids for group in lookup.values()):
        raise ValueError("Paired comparisons require identical nonempty image IDs")
    for image_id in ids:
        truth = {(lookup[a][image_id]["true_species"], lookup[a][image_id]["true_breed"]) for a in ARMS}
        if len(truth) != 1:
            raise ValueError("Paired truth labels disagree")
    return lookup


def paired_bootstrap(rows, resamples=2000, seed=42):
    if type(resamples) is not int or resamples < 1:
        raise ValueError("resamples must be positive")
    lookup = validate_pairs(rows)
    result = []
    for scope in ("dog", "cat", "combined"):
        ids = sorted(i for i, r in lookup["A"].items() if scope == "combined" or r["true_species"] == scope)
        if not ids:
            continue
        strata = [np.array([j for j, i in enumerate(ids) if lookup["A"][i]["true_species"] == s])
                  for s in ("dog", "cat")]
        strata = [s for s in strata if len(s)]
        for base, other in combinations(ARMS, 2):
            delta = np.array([[int(lookup[other][i][key]) - int(lookup[base][i][key])
                               for key in ("top1_correct", "top3_correct")] for i in ids])
            rng = np.random.default_rng(seed)
            samples = np.empty((resamples, 2))
            for b in range(resamples):
                indices = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
                samples[b] = delta[indices].mean(axis=0)
            lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
            for k, metric in enumerate(("top1_accuracy", "top3_accuracy")):
                result.append({"scope": scope, "base": base, "other": other, "metric": metric,
                    "n": len(ids), "delta_other_minus_base": float(delta[:, k].mean()),
                    "ci95_lower": float(lower[k]), "ci95_upper": float(upper[k]),
                    "wins": int((delta[:, k] > 0).sum()), "losses": int((delta[:, k] < 0).sum()),
                    "ties": int((delta[:, k] == 0).sum()), "seed": seed, "resamples": resamples,
                    "method": "paired percentile bootstrap; stratified by true species"})
    return result
