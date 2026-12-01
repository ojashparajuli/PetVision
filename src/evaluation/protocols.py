"""Versioned content protocols and checkpoint-independent pilot selection."""

from collections import Counter, defaultdict
import hashlib
import json

STRICT = "strict"
OFFICIAL = "stanford-official-v1"
DISJOINT = "stanford-content-disjoint-v1"
CAT_DISJOINT = "cat-content-disjoint-v1"
PROTOCOLS = (STRICT, OFFICIAL, DISJOINT, CAT_DISJOINT)
MIN_IMAGE_DIMENSION = 8


def fingerprint(rows):
    """Independent of paths, checkpoint, provenance text, and input ordering."""
    values = sorted((r["image_id"], r["species"], r["breed"], r["sha256"], r["pixel_sha256"]) for r in rows)
    return hashlib.sha256(json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def content_groups(rows):
    """Connected components of file-hash OR decoded-pixel-hash equivalence."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for field in ("sha256", "pixel_sha256"):
            key = (field, row[field])
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[find(i)].append(row)
    return sorted((sorted(g, key=lambda r: r["image_id"]) for g in grouped.values()),
                  key=lambda g: g[0]["image_id"])


def derive_protocol(rows, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown evaluation protocol")
    if protocol == CAT_DISJOINT and any(r["species"] != "cat" for r in rows):
        raise ValueError("Cat protocol is restricted to cats")
    eligible, decisions, duplicates = [], [], []
    for group in content_groups(rows):
        tests = [r for r in group if r["split"] == "test"]
        train = [r for r in group if r["split"] != "test"]
        conflicting = len({(r["species"], r["breed"]) for r in tests}) > 1
        group_id = "content:" + fingerprint(group)
        if len(group) > 1:
            if protocol == STRICT:
                raise ValueError("Duplicate content / decoded pixels under strict protocol")
            duplicates.append({"group_id": group_id, "members": [
                {k: r[k] for k in ("image_id", "path", "species", "breed", "split", "sha256", "pixel_sha256")}
                for r in group], "cross_split": bool(train and tests), "conflicting_test_labels": conflicting})
        candidates = [r for r in tests if protocol != CAT_DISJOINT or
                      min(r["shape"][:2]) >= MIN_IMAGE_DIMENSION]
        representative = candidates[0]["image_id"] if candidates and not train and not conflicting else None
        for row in tests:
            reasons = []
            if protocol == CAT_DISJOINT and min(row["shape"][:2]) < MIN_IMAGE_DIMENSION:
                reasons.append("test_dimension_violation")
            if train:
                reasons.append("content_in_training_pool")
            if conflicting:
                reasons.append("conflicting_test_labels")
            if not train and not conflicting and row in candidates and row["image_id"] != representative:
                reasons.append("same_label_duplicate_nonrepresentative")
            included = protocol not in (DISJOINT, CAT_DISJOINT) or not reasons
            if included:
                eligible.append(row)
            decisions.append({**{k: row[k] for k in ("image_id", "path", "species", "breed", "sha256", "pixel_sha256")},
                "duplicate_group_id": group_id, "eligible": included,
                "exclusion_reasons": reasons if not included else [],
                "known_content_issues": reasons, "representative_id": representative})
    eligible.sort(key=lambda r: r["image_id"])
    decisions.sort(key=lambda r: r["image_id"])
    excluded = [r for r in decisions if not r["eligible"]]
    counts = Counter(reason for r in excluded for reason in r["exclusion_reasons"])
    report = {"protocol": protocol, "official_test_count": len(decisions), "eligible_test_count": len(eligible),
        "excluded_unique_images": len(excluded), "exclusion_reason_counts": dict(counts),
        "reason_counts_may_overlap": True,
        "eligible_fingerprint": fingerprint(eligible),
        "per_breed": [{"species": s, "breed": b,
                       "official": sum(r["species"] == s and r["breed"] == b for r in decisions),
                       "eligible": sum(r["species"] == s and r["breed"] == b for r in eligible),
                       "excluded": sum(r["species"] == s and r["breed"] == b for r in excluded)}
                      for s, b in sorted({(r["species"], r["breed"]) for r in decisions})],
        "duplicate_groups": duplicates, "test_decisions": decisions,
        "warning": ("Official benchmark preserves known content overlap; NOT leakage-free."
                    if protocol == OFFICIAL else
                    "Content checks exclude exact file/pixel overlap only; near-duplicates and pretraining overlap are not ruled out.")}
    return eligible, report


def select_pilot(rows, seed=42):
    """Up to two per true species/breed, ranked by seeded SHA256 (stable across Python versions)."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Pilot seed must be a nonnegative integer")
    breeds = defaultdict(list)
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pilot image IDs")
    for row in rows:
        breeds[row["species"], row["breed"]].append(row)
    chosen = []
    def rank(row):
        return hashlib.sha256(json.dumps([seed, row["image_id"]], separators=(",", ":")).encode()).hexdigest(), row["image_id"]
    for key in sorted(breeds):
        chosen.extend(sorted(breeds[key], key=rank)[:2])
    return sorted(chosen, key=lambda r: r["image_id"])
