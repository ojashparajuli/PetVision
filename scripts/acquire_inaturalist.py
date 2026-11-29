"""Bounded iNaturalist Research Grade photo acquisition for foxes and wolves."""
from __future__ import annotations

import argparse
import html
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from scripts.acquire_commons import atomic_write_json, decoded_hashes, make_contact_sheet
except ModuleNotFoundError:  # direct ``python scripts/acquire_inaturalist.py`` execution
    from acquire_commons import atomic_write_json, decoded_hashes, make_contact_sheet

API = "https://api.inaturalist.org/v1/observations"
UA = "PetVision-rejection-benchmark/0.1 (research contact)"
ALLOWED = {"cc0", "cc-by", "cc-by-sa", "cc-by 4.0", "cc-by-sa 4.0"}
TAXA = {"fox": "Vulpes", "wolf": "Canis lupus"}
# Explicit IDs verified from the iNaturalist taxonomy API.  Substring matching
# is unsafe: Pygopleurus vulpes (taxon 494101) is an insect.
ALLOWED_TAXON_IDS = {
    "fox": {42069, 1081616},
    "wolf": {42048, 337848, 881669},
}
EXCLUDE_TERMS = {
    "infrared", "trail camera", "trailcam", "camera trap", "thermal",
    "night vision", "fog", "mist", "blurry", "motion blur", "severe blur",
}


def api_json(params: dict, delay: float) -> dict:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = json.load(response)
    time.sleep(delay)
    return payload


def license_ok(value: str | None) -> bool:
    return (value or "").strip().lower().replace("_", "-") in ALLOWED


def original_url(url: str) -> str:
    """Prefer the highest-resolution iNat variant represented by a photo URL."""
    for variant in ("square", "small", "medium", "large"):
        url = url.replace(f"/{variant}.", "/original.")
    return url


def taxon_allowed(category: str, taxon: dict) -> bool:
    try:
        return int(taxon.get("id")) in ALLOWED_TAXON_IDS[category]
    except (TypeError, ValueError, KeyError):
        return False


def acquire(root: Path, category: str, count: int, delay: float) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    manifest_path = root / "inat_candidates.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"version": 1, "status": "in_progress", "samples": []}
    rows = manifest.setdefault("samples", [])
    existing_obs = {str(row.get("observation_id")) for row in rows}
    seen = {row.get(key) for row in rows for key in ("sha256", "pixel_sha256", "perceptual_sha256")}
    author_counts = {}
    for row in rows:
        author_counts[row.get("author", "unknown")] = author_counts.get(row.get("author", "unknown"), 0) + 1
    atomic_write_json(manifest_path, manifest)
    try:
        observations = []
        # A bounded 20-page search gives the stricter wildlife filters enough
        # candidates without turning this into a bulk external-dataset download.
        for page in range(1, 21):
            response = api_json({"taxon_name": TAXA[category], "quality_grade": "research", "photo_license": "any",
                                 "has[]": "photos", "per_page": 100, "page": page,
                                 "order_by": "created_at", "order": "desc"}, delay)
            observations.extend(response.get("results", []))
            if len([r for r in rows if r["category"] == category]) >= count:
                break
        for observation in observations:
            if len([r for r in rows if r["category"] == category]) >= count:
                break
            observation_id = str(observation.get("id"))
            if observation_id in existing_obs or observation.get("quality_grade") != "research":
                continue
            taxon = observation.get("taxon") or {}
            taxon_name = (taxon.get("name") or "").lower()
            if not taxon_allowed(category, taxon):
                continue
            user = (observation.get("user") or {}).get("login") or "unknown"
            searchable = " ".join(str(observation.get(key) or "") for key in
                                  ("description", "place_guess", "species_guess")) + " " + taxon_name
            if any(term in searchable.casefold() for term in EXCLUDE_TERMS):
                continue
            # Avoid over-representing one photographer while retaining the existing records.
            if author_counts.get(user, 0) >= 2:
                continue
            for photo in observation.get("photos", []):
                photo_license = photo.get("license_code") or photo.get("license")
                if not license_ok(photo_license) or not photo.get("url"):
                    continue
                dimensions = photo.get("original_dimensions") or {}
                if max(int(dimensions.get("width") or 0), int(dimensions.get("height") or 0)) < 800:
                    continue
                url = original_url(photo["url"])
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": UA})
                    with urllib.request.urlopen(request, timeout=60) as response_bytes:
                        raw = response_bytes.read(8 * 1024 * 1024 + 1)
                    if len(raw) > 8 * 1024 * 1024:
                        continue
                    file_sha, pixel_sha, size, phash = decoded_hashes(raw)
                except (OSError, ValueError, urllib.error.HTTPError):
                    continue
                if file_sha in seen or pixel_sha in seen or phash in seen:
                    continue
                sample_id = f"inat-{category}-{len([r for r in rows if r['category'] == category]) + 1:03d}"
                path = root / "images" / f"{sample_id}.jpg"
                temporary = path.with_name(path.name + ".tmp")
                temporary.write_bytes(raw)
                temporary.replace(path)
                row = {
                    "id": sample_id, "category": category, "partition": "review_pending", "known": False,
                    "species": None, "breed": None, "single_target": True, "path": str(path.resolve()),
                    "source": "inaturalist", "source_group": f"inat-observation:{observation_id}",
                    "observation_id": observation_id, "source_title": taxon_name,
                    "file_page": f"https://www.inaturalist.org/observations/{observation_id}",
                    "download_url": url, "author": user, "attribution": photo.get("attribution"),
                    "license": photo_license, "observation_license": observation.get("license"),
                    "place_guess": observation.get("place_guess"), "description": observation.get("description"),
                    "observed_on": observation.get("observed_on"),
                    "taxon_id": taxon.get("id"), "quality_grade": observation.get("quality_grade"),
                    "sha256": file_sha, "pixel_sha256": pixel_sha, "perceptual_sha256": phash,
                    "width": size[0], "height": size[1], "bytes": len(raw),
                    "semantic_review": "pending", "license_review": "verified_from_photo_metadata",
                }
                rows.append(row); existing_obs.add(observation_id); seen.update((file_sha, pixel_sha, phash))
                author_counts[user] = author_counts.get(user, 0) + 1
                manifest["status"] = "in_progress"
                atomic_write_json(manifest_path, manifest)
                make_contact_sheet(root, rows)
                break
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        manifest["status"] = "interrupted"
        atomic_write_json(manifest_path, manifest)
        make_contact_sheet(root, rows)
        return manifest
    manifest["status"] = "review_pending"
    atomic_write_json(manifest_path, manifest)
    make_contact_sheet(root, rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/rejection/inaturalist"))
    parser.add_argument("--category", choices=("fox", "wolf"), required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    manifest = acquire(args.root, args.category, args.count, args.delay)
    print(json.dumps({"status": manifest["status"], "count": sum(r["category"] == args.category for r in manifest["samples"])}, indent=2))


if __name__ == "__main__":
    main()
