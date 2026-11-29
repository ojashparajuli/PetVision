"""Import reviewer-supplied iNaturalist or Wikimedia source URLs.

This is intentionally source-driven: it performs no search or candidate discovery.
Each row in the input CSV is one URL selected by a human reviewer.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from scripts.acquire_commons import (
        atomic_write_json, decoded_hashes, download_bytes, file_metadata, make_contact_sheet,
    )
except ModuleNotFoundError:
    from acquire_commons import atomic_write_json, decoded_hashes, download_bytes, file_metadata, make_contact_sheet

INAT_API = "https://api.inaturalist.org/v1/observations/{}"
UA = "PetVision-rejection-benchmark/0.1 (manual source import)"
ALLOWED = {"cc0", "cc-by", "cc-by-sa", "cc-by 4.0", "cc-by-sa 4.0"}


def _inat_id(url: str) -> str | None:
    match = re.search(r"inaturalist\.org/(?:observations|projects/[^/]+/observations)/([0-9]+)", url)
    return match.group(1) if match else None


def _inat_observation(observation_id: str) -> dict:
    request = urllib.request.Request(INAT_API.format(observation_id), headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response).get("results", [{}])[0]


def _license_ok(value: str | None) -> bool:
    return (value or "").strip().lower().replace("_", "-") in ALLOWED


def import_sources(root: Path, source_file: Path, delay: float = 2.0) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    manifest_path = root / "inat_candidates.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "version": 1, "status": "in_progress", "samples": []
    }
    rows = manifest.setdefault("samples", [])
    seen_sources = {str(r.get("source_url") or r.get("file_page")) for r in rows}
    seen_hashes = {r.get(k) for r in rows for k in ("sha256", "pixel_sha256", "perceptual_sha256")}
    atomic_write_json(manifest_path, manifest)

    for item in csv.DictReader(source_file.open(newline="", encoding="utf-8")):
        category = (item.get("category") or "").strip().lower()
        partition = (item.get("partition") or "review_pending").strip()
        source_url = (item.get("source_url") or "").strip()
        if category not in {"fox", "wolf"} or partition not in {"development", "held_out", "review_pending"} or not source_url:
            continue
        if source_url in seen_sources:
            continue
        metadata = {}
        if "inaturalist.org" in source_url:
            observation_id = _inat_id(source_url)
            if not observation_id:
                continue
            observation = _inat_observation(observation_id)
            taxon = observation.get("taxon") or {}
            photos = observation.get("photos") or []
            photo = next((p for p in photos if _license_ok(p.get("license_code") or p.get("license")) and p.get("url")), None)
            if not photo:
                continue
            metadata = {
                "source": "inaturalist", "source_group": f"inat-observation:{observation_id}",
                "observation_id": observation_id, "file_page": source_url,
                "download_url": photo["url"].replace("/square.", "/original.").replace("/small.", "/original.").replace("/medium.", "/original."),
                "author": (observation.get("user") or {}).get("login") or "unknown",
                "attribution": photo.get("attribution"), "license": photo.get("license_code") or photo.get("license"),
                "observation_license": observation.get("license"), "taxon_id": taxon.get("id"),
                "source_title": taxon.get("name"), "quality_grade": observation.get("quality_grade"),
            }
        elif "commons.wikimedia.org" in source_url:
            title = urllib.parse.unquote(urllib.parse.urlparse(source_url).path.rsplit("/", 1)[-1]).replace("_", " ")
            metadata = file_metadata(title, delay) or {}
            metadata.update({"source": "wikimedia_commons", "source_group": f"commons:{title}", "file_page": source_url})
        else:
            continue
        try:
            raw = download_bytes(metadata["download_url"], delay)
            file_sha, pixel_sha, size, perceptual = decoded_hashes(raw)
        except (KeyError, OSError, ValueError, TypeError):
            continue
        if file_sha in seen_hashes or pixel_sha in seen_hashes or perceptual in seen_hashes:
            continue
        sample_id = f"manual-{category}-{len([r for r in rows if r.get('category') == category]) + 1:03d}"
        path = root / "images" / f"{sample_id}.jpg"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(raw); temporary.replace(path)
        row = {
            "id": sample_id, "category": category, "partition": partition, "known": False,
            "species": None, "breed": None, "single_target": True, "path": str(path.resolve()),
            "source_url": source_url, "sha256": file_sha, "pixel_sha256": pixel_sha,
            "perceptual_sha256": perceptual, "width": size[0], "height": size[1], "bytes": len(raw),
            "semantic_review": "pending", "license_review": "pending", **metadata,
        }
        rows.append(row); seen_sources.add(source_url); seen_hashes.update((file_sha, pixel_sha, perceptual))
        manifest["status"] = "in_progress"
        atomic_write_json(manifest_path, manifest); make_contact_sheet(root, rows)
    manifest["status"] = "review_pending"
    atomic_write_json(manifest_path, manifest); make_contact_sheet(root, rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-file", type=Path, required=True, help="Human-curated CSV; no discovery is performed")
    parser.add_argument("--root", type=Path, default=Path("data/rejection/inaturalist"))
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    result = import_sources(args.root, args.source_file, args.delay)
    print(json.dumps({"status": result["status"], "samples": len(result["samples"])}, indent=2))


if __name__ == "__main__":
    main()
