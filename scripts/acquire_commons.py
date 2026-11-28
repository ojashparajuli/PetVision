"""Small, auditable Wikimedia Commons acquisition helper.

This tool deliberately downloads only a bounded candidate batch.  It records
the Commons file page, author, license, source group, bytes and three duplicate
signals before a row can enter a review manifest.  It does not run PetVision.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import time
import urllib.parse
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
UA = "PetVision-rejection-benchmark/0.1 (research provenance contact)"
CATEGORIES = {
    "fox": "Foxes",
    "wolf": "Wolf",
    "stuffed_animal": "Stuffed animals",
    "printed_animal": "Prints of animals",
}
SEARCH_QUERIES = {
    "fox": [
        'fox photograph wildlife -painting -drawing -illustration -stereoscopic -sculpture -taxidermy -logo',
        '"wildlife photograph" fox -painting -drawing -illustration -stereoscopic -sculpture -taxidermy -logo',
        'incategory:"Wildlife photographs of foxes" fox -painting -drawing -illustration -stereoscopic -sculpture -taxidermy',
    ],
    "wolf": [
        'wolf photograph wildlife -painting -drawing -illustration -sculpture -taxidermy -logo',
        '"wildlife photograph" wolf -painting -drawing -illustration -sculpture -taxidermy -logo',
        'incategory:"Wildlife photographs of wolves" wolf -painting -drawing -illustration -sculpture -taxidermy',
    ],
    "stuffed_animal": [
        'stuffed cat photograph OR stuffed dog photograph -vehicle -car -truck -logo',
        '"stuffed cat" OR "stuffed dog" OR "plush cat" OR "plush dog" -vehicle -car -truck -logo',
        'incategory:"Stuffed cats" OR incategory:"Stuffed dogs" plush -vehicle -car -truck',
    ],
    "printed_animal": [
        'cat poster photograph OR dog poster photograph OR cat sign photograph OR dog sign photograph -shirt -textile -fabric -pattern -logo',
        '"cat poster" OR "dog poster" OR "cat sign" OR "dog sign" -shirt -textile -fabric -pattern -logo',
        'incategory:"Prints of cats" OR incategory:"Prints of dogs" -shirt -textile -fabric -pattern',
    ],
}
EXCLUDE_TERMS = {
    "fox": ("painting", "illustration", "drawing", "stereoscop", "sculpture", "statue", "taxiderm", "logo"),
    "wolf": ("painting", "illustration", "drawing", "sculpture", "statue", "taxiderm", "logo"),
    "stuffed_animal": ("vehicle", "car", "truck", "bus", "logo", "pattern", "textile"),
    "printed_animal": ("shirt", "textile", "fabric", "pattern", "repetitive", "logo"),
}
ALLOWED_LICENSE_HINTS = ("cc0", "public domain", "cc by", "cc-by")
class RateLimitStop(RuntimeError):
    """Raised when the remote service remains rate limited after retries."""


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def retry_after_seconds(exc: urllib.error.HTTPError, default: float) -> float:
    value = exc.headers.get("Retry-After") if exc.headers else None
    if value:
        try:
            return max(float(value), 0.0)
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)
            except (TypeError, ValueError, OverflowError):
                pass
    return default


def request_json(params: dict, delay: float) -> dict:
    query = urllib.parse.urlencode({"format": "json", "formatversion": 2, **params})
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            if attempt == 5:
                raise RateLimitStop("Commons rate limit persisted after retries") from exc
            time.sleep(max(retry_after_seconds(exc, delay * (2 ** attempt)), 1.0))
    time.sleep(delay)
    return payload


def download_bytes(url: str, delay: float, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError("candidate exceeds acquisition size limit")
            time.sleep(delay)
            return raw
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            if attempt == 5:
                raise RateLimitStop("Commons download rate limit persisted") from exc
            time.sleep(max(retry_after_seconds(exc, delay * (2 ** attempt)), 1.0))
    raise RateLimitStop("Commons download did not complete")


def search_category(category: str, limit: int, delay: float) -> list[dict]:
    """Search narrow Commons queries; do not enumerate a broad category dump."""
    rows, seen, cont = [], set(), {}
    for query in SEARCH_QUERIES[category]:
        cont = {}
        while len(rows) < limit:
            page = request_json({"action": "query", "list": "search", "srnamespace": 6,
                                 "srsearch": query, "srlimit": min(50, limit-len(rows)), **cont}, delay)
            for item in page.get("query", {}).get("search", []):
                if item["title"] not in seen:
                    seen.add(item["title"]); rows.append(item)
            cont = page.get("continue", {})
            if not cont:
                break
        if len(rows) >= limit:
            break
    return rows[:limit]


def file_metadata(title: str, delay: float) -> dict | None:
    page = request_json({
        "action": "query", "titles": title,
        "prop": "imageinfo|categories", "iiprop": "url|size|mime|extmetadata|sha1",
        "iiurlwidth": 1600, "cllimit": "max",
    }, delay)
    pages = page.get("query", {}).get("pages", [])
    if not pages or "imageinfo" not in pages[0]:
        return None
    p = pages[0]
    info = p["imageinfo"][0]
    meta = info.get("extmetadata", {})
    def text(name: str) -> str:
        value = meta.get(name, {}).get("value", "")
        return re.sub(r"<[^>]+>", "", value).strip()
    return {
        "title": title, "file_page": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
        "download_url": info.get("thumburl") or info.get("url"), "mime": info.get("mime"),
        "source_sha1": info.get("sha1"), "bytes": info.get("size"),
        "author": text("Artist") or text("Credit"), "license": text("LicenseShortName") or text("UsageTerms"),
        "description": text("ImageDescription"),
        "categories": [c.get("title", "") for c in p.get("categories", [])],
    }


def decoded_hashes(raw: bytes) -> tuple[str, str, tuple[int, int]]:
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    pixels = image.tobytes()
    pixel_sha = hashlib.sha256(f"{image.size}".encode("ascii") + pixels).hexdigest()
    # A small deterministic average hash catches resized/recompressed duplicates.
    tiny = image.resize((32, 32))
    values = list(tiny.getdata())
    luminance = [sum(px) / 3 for px in values]
    mean = sum(luminance) / len(luminance)
    perceptual = hashlib.sha256(bytes(1 if v >= mean else 0 for v in luminance)).hexdigest()
    return hashlib.sha256(raw).hexdigest(), pixel_sha, (image.width, image.height), perceptual


def license_status(value: str) -> str:
    normalized = (value or "").lower()
    if any(hint in normalized for hint in ALLOWED_LICENSE_HINTS):
        return "candidate_requires_file_page_review"
    return "manual_review_required"


def acquire(root: Path, categories: list[str], per_category: int, delay: float) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir(exist_ok=True)
    manifest_path = root / "commons_candidates.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {"version": 1, "status": "recovered_with_empty_manifest", "samples": []}
    else:
        manifest = {"version": 1, "status": "in_progress", "samples": []}
    rows = manifest.setdefault("samples", [])
    seen_titles = {r.get("source_title") for r in rows}
    seen_bytes = {r.get("sha256") for r in rows}
    seen_pixels = {r.get("pixel_sha256") for r in rows}
    seen_phash = {r.get("perceptual_sha256") for r in rows}
    atomic_write_json(manifest_path, manifest)
    for category in categories:
        accepted = sum(r.get("category") == category and r.get("semantic_review") != "rejected" for r in rows)
        try:
            candidates = search_category(category, max(per_category * 3, per_category), delay)
        except RateLimitStop:
            manifest["status"] = "rate_limited"
            atomic_write_json(manifest_path, manifest)
            make_contact_sheet(root, rows)
            return manifest
        for candidate in candidates:
            if accepted >= per_category or candidate["title"] in seen_titles:
                continue
            try:
                meta = file_metadata(candidate["title"], delay)
            except RateLimitStop:
                manifest["status"] = "rate_limited"
                atomic_write_json(manifest_path, manifest)
                make_contact_sheet(root, rows)
                return manifest
            if not meta or not meta.get("download_url") or meta.get("mime", "").lower() not in {"image/jpeg", "image/png", "image/webp", "image/tiff"}:
                continue
            searchable = " ".join([meta.get("title", ""), meta.get("description", ""), *meta.get("categories", [])]).lower()
            if any(term in searchable for term in EXCLUDE_TERMS[category]):
                continue
            try:
                raw = download_bytes(meta["download_url"], delay)
                file_sha, pixel_sha, size, phash = decoded_hashes(raw)
            except RateLimitStop:
                manifest["status"] = "rate_limited"
                atomic_write_json(manifest_path, manifest)
                make_contact_sheet(root, rows)
                return manifest
            except (OSError, ValueError, TypeError):
                continue
            if file_sha in seen_bytes or pixel_sha in seen_pixels or phash in seen_phash:
                continue
            seen_bytes.add(file_sha); seen_pixels.add(pixel_sha); seen_phash.add(phash)
            sample_id = f"commons-{category}-{len([r for r in rows if r['category'] == category])+1:03d}"
            path = images / f"{sample_id}{Path(urllib.parse.urlparse(meta['download_url']).path).suffix.lower() or '.bin'}"
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)
            rows.append({
                "id": sample_id, "category": category, "partition": "review_pending",
                "known": False, "species": None, "breed": None, "single_target": True,
                "path": str(path.resolve()), "source": "wikimedia_commons",
                "source_group": f"commons:{meta['title']}", "source_title": meta["title"],
                "file_page": meta["file_page"], "download_url": meta["download_url"],
                "author": meta["author"], "license": meta["license"],
                "license_status": license_status(meta["license"]),
                "source_sha1": meta["source_sha1"], "sha256": file_sha,
                "pixel_sha256": pixel_sha, "perceptual_sha256": phash,
                "width": size[0], "height": size[1], "bytes": len(raw),
                "semantic_review": "pending", "license_review": "pending",
            })
            seen_titles.add(candidate["title"]); seen_bytes.add(file_sha); seen_pixels.add(pixel_sha); seen_phash.add(phash)
            accepted += 1
            manifest["status"] = "in_progress"
            manifest["categories"] = CATEGORIES
            atomic_write_json(manifest_path, manifest)
            make_contact_sheet(root, rows)
    manifest["status"] = "review_pending"
    manifest["categories"] = CATEGORIES
    atomic_write_json(manifest_path, manifest)
    make_contact_sheet(root, rows)
    return manifest


def make_contact_sheet(root: Path, rows: list[dict]) -> None:
    cards = []
    source_label = "iNaturalist observation" if any(r.get("source") == "inaturalist" for r in rows) else "Source page"
    for row in rows:
        image_name = Path(row.get("path", "")).name
        file_page = html.escape(row.get("file_page", "#"))
        cards.append(f"<figure><a href='{file_page}' target='_blank'><img src='images/{html.escape(image_name)}'></a><figcaption><b>{html.escape(row.get('id', ''))}</b><br>{html.escape(row.get('category', ''))}<br>{row.get('width', '?')} × {row.get('height', '?')} px<br>{html.escape(row.get('license') or 'license missing')}<br><a href='{file_page}' target='_blank'>{source_label}</a></figcaption></figure>")
    (root / "review.html").write_text("""<!doctype html><meta charset='utf-8'><style>body{font-family:sans-serif;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:20px}figure{margin:0;padding:10px;border:1px solid #ccc}img{width:100%;height:420px;object-fit:contain;background:#eee}figcaption{font-size:14px;line-height:1.5}</style><h1>Candidate review</h1><p>Click an image or source-page link for the original. Record semantic and license review decisions in the manifest after checking each file.</p><main>""" + "".join(cards) + "</main>", encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/rejection/commons"))
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--categories", nargs="+", choices=sorted(CATEGORIES), default=sorted(CATEGORIES))
    args = parser.parse_args()
    manifest = acquire(args.root, args.categories, args.per_category, args.delay)
    print(json.dumps({"downloaded": len(manifest["samples"]), "by_category": {c: sum(r["category"] == c for r in manifest["samples"]) for c in CATEGORIES}}, indent=2))


if __name__ == "__main__":
    main()

