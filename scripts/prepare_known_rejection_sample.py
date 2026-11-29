"""Prepare deterministic, breed-balanced known-pet sample drafts.

This only selects rows from an already verified membership artifact. It never
approves checkpoint provenance and never loads a model or image pixels.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def load_cat_csv(path: Path, split: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return [{"id": r["image_id"], "path": r["filename"], "breed": r["breed"],
             "species": "cat", "source": str(path), "membership": split} for r in rows]


def load_dog_manifest(path: Path, split: str) -> list[dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    # The approved content-disjoint manifest intentionally preserves all 8,580
    # official test rows.  Eligibility is authoritative in its companion CSV;
    # fail closed if that artifact is absent for the content-disjoint protocol.
    eligibility = None
    if document.get("protocol") == "stanford-content-disjoint-v1" and split == "test":
        csv_path = path.with_name(path.name.replace(".json", ".exclusions.csv"))
        if not csv_path.exists():
            raise ValueError(f"Missing eligibility artifact: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            eligibility = {r["image_id"]: r.get("eligible", "").lower() == "true" for r in csv.DictReader(handle)}
    return [{"id": r["image_id"], "path": r["path"], "breed": r["breed"],
             "species": "dog", "source": str(path), "membership": split}
            for r in document["images"] if r.get("split") == split
            and (eligibility is None or eligibility.get(r["image_id"], False))]


def balanced_sample(rows: list[dict], count: int, seed: int = 42) -> list[dict]:
    if count > len(rows):
        raise ValueError(f"requested {count}, only {len(rows)} membership rows available")
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["breed"], []).append(dict(row))
    for values in groups.values():
        rng.shuffle(values)
    selected = []
    breeds = sorted(groups)
    while len(selected) < count:
        progressed = False
        for breed in breeds:
            if groups[breed] and len(selected) < count:
                selected.append(groups[breed].pop())
                progressed = True
        if not progressed:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", choices=("cat", "dog"), required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--split", required=True, help="cat CSV membership name or dog manifest split")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.species == "cat":
        rows = load_cat_csv(args.membership, args.split)
    else:
        rows = load_dog_manifest(args.membership, args.split)
    selected = balanced_sample(rows, args.count, args.seed)
    document = {"version": 1, "status": "draft_membership_selection",
                "approval_state": "cat_provenance_pending" if args.species == "cat" else "membership_only",
                "seed": args.seed, "species": args.species, "source_split": args.split,
                "count": len(selected), "images": selected}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"count": len(selected), "species": args.species, "status": document["status"]}))


if __name__ == "__main__":
    main()
