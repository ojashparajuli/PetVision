import io
import json
import urllib.error
from pathlib import Path

import pytest
from PIL import Image

import scripts.acquire_commons as commons
import scripts.acquire_inaturalist as inaturalist
from scripts.prepare_known_rejection_sample import balanced_sample, load_dog_manifest


def test_inaturalist_taxonomy_filter_rejects_pygopleurus_vulpes():
    assert inaturalist.taxon_allowed("fox", {"id": 42069, "name": "Vulpes vulpes"})
    assert inaturalist.taxon_allowed("fox", {"id": 1081616, "name": "Vulpes vulpes crucigera"})
    assert not inaturalist.taxon_allowed("fox", {"id": 494101, "name": "Pygopleurus vulpes"})


def jpeg_bytes(color=(20, 40, 60)):
    out = io.BytesIO()
    Image.new("RGB", (12, 8), color).save(out, format="JPEG")
    return out.getvalue()


def test_atomic_manifest_recovery_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "commons"
    root.mkdir()
    existing = {"version": 1, "status": "in_progress", "samples": [{
        "id": "old", "category": "fox", "source_title": "File:rejected.jpg",
        "semantic_review": "rejected", "sha256": "old", "pixel_sha256": "old", "perceptual_sha256": "old",
    }]}
    commons.atomic_write_json(root / "commons_candidates.json", existing)
    monkeypatch.setattr(commons, "search_category", lambda category, limit, delay: [{"title": "File:rejected.jpg"}, {"title": "File:new.jpg"}])
    monkeypatch.setattr(commons, "file_metadata", lambda title, delay: {
        "title": title, "file_page": "https://example.test/file", "download_url": "https://example.test/image.jpg",
        "mime": "image/jpeg", "source_sha1": "s", "bytes": 1, "author": "a", "license": "CC0",
        "description": "wildlife photograph", "categories": [],
    })
    monkeypatch.setattr(commons, "download_bytes", lambda url, delay: jpeg_bytes())
    monkeypatch.setattr(commons.time, "sleep", lambda _: None)
    result = commons.acquire(root, ["fox"], 1, 0)
    assert [r["id"] for r in result["samples"]] == ["old", "commons-fox-002"]
    assert json.loads((root / "commons_candidates.json").read_text())["status"] == "review_pending"
    assert not list(root.glob("*.tmp"))


def test_duplicate_prevention(tmp_path, monkeypatch):
    root = tmp_path / "commons"
    monkeypatch.setattr(commons, "search_category", lambda category, limit, delay: [{"title": f"File:{i}.jpg"} for i in range(3)])
    monkeypatch.setattr(commons, "file_metadata", lambda title, delay: {
        "title": title, "file_page": "https://example.test/file", "download_url": "https://example.test/image.jpg",
        "mime": "image/jpeg", "source_sha1": "s", "bytes": 1, "author": "a", "license": "CC0",
        "description": "wildlife photograph", "categories": [],
    })
    monkeypatch.setattr(commons, "download_bytes", lambda url, delay: jpeg_bytes())
    monkeypatch.setattr(commons.time, "sleep", lambda _: None)
    result = commons.acquire(root, ["fox"], 3, 0)
    assert len(result["samples"]) == 1


def test_rate_limit_retry_after_stops_and_writes_manifest(tmp_path, monkeypatch):
    root = tmp_path / "commons"
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise urllib.error.HTTPError("https://example.test", 429, "busy", {"Retry-After": "0"}, None)

    monkeypatch.setattr(commons.urllib.request, "urlopen", fail)
    sleeps = []
    monkeypatch.setattr(commons.time, "sleep", lambda seconds: sleeps.append(seconds))
    with pytest.raises(commons.RateLimitStop):
        commons.request_json({"action": "query"}, 0)
    assert len(calls) == 6
    assert sleeps and all(value >= 1 for value in sleeps)


def test_interrupted_download_does_not_leave_partial_file(tmp_path, monkeypatch):
    root = tmp_path / "commons"
    monkeypatch.setattr(commons, "search_category", lambda category, limit, delay: [{"title": "File:broken.jpg"}])
    monkeypatch.setattr(commons, "file_metadata", lambda title, delay: {
        "title": title, "file_page": "https://example.test/file", "download_url": "https://example.test/image.jpg",
        "mime": "image/jpeg", "source_sha1": "s", "bytes": 1, "author": "a", "license": "CC0",
        "description": "wildlife photograph", "categories": [],
    })
    monkeypatch.setattr(commons, "download_bytes", lambda url, delay: (_ for _ in ()).throw(OSError("interrupted")))
    monkeypatch.setattr(commons.time, "sleep", lambda _: None)
    result = commons.acquire(root, ["fox"], 1, 0)
    assert result["samples"] == []
    assert not list((root / "images").glob("*.tmp"))
    assert (root / "review.html").exists()


def test_known_sampling_is_seeded_and_approximately_balanced():
    rows = [{"id": f"{breed}-{i}", "breed": breed} for breed in ("a", "b", "c") for i in range(20)]
    first = balanced_sample(rows, 12, seed=42)
    second = balanced_sample(rows, 12, seed=42)
    assert [r["id"] for r in first] == [r["id"] for r in second]
    counts = {breed: sum(r["breed"] == breed for r in first) for breed in ("a", "b", "c")}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_dog_content_disjoint_sampling_filters_excluded_rows(tmp_path):
    manifest = tmp_path / "dogs_content_disjoint.approved.json"
    manifest.write_text(json.dumps({
        "protocol": "stanford-content-disjoint-v1",
        "images": [
            {"image_id": "eligible", "path": "e.jpg", "breed": "a", "split": "test"},
            {"image_id": "excluded", "path": "x.jpg", "breed": "b", "split": "test"},
        ],
    }), encoding="utf-8")
    manifest.with_name("dogs_content_disjoint.approved.exclusions.csv").write_text(
        "image_id,eligible\neligible,True\nexcluded,False\n", encoding="utf-8")
    rows = load_dog_manifest(manifest, "test")
    assert [row["id"] for row in rows] == ["eligible"]


def test_dog_content_disjoint_sampling_fails_closed_without_eligibility(tmp_path):
    manifest = tmp_path / "dogs_content_disjoint.approved.json"
    manifest.write_text(json.dumps({"protocol": "stanford-content-disjoint-v1", "images": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="eligibility"):
        load_dog_manifest(manifest, "test")
