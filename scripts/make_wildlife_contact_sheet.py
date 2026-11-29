"""Build a combined, read-only review sheet from existing wildlife manifests."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def load_rows(root: Path) -> list[dict]:
    paths = [root / "inaturalist" / "inat_candidates.json"]
    paths.extend(sorted(root.glob("commons*/commons_candidates.json")))
    rows = []
    for manifest in paths:
        if not manifest.exists():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for row in data.get("samples", []):
            if row.get("category") not in {"fox", "wolf"}:
                continue
            if row.get("semantic_review") == "rejected":
                continue
            path = Path(row.get("path", ""))
            if not path.exists():
                continue
            row = dict(row)
            row["manifest"] = str(manifest)
            rows.append(row)
    return rows


def write_sheet(output: Path, rows: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    cards = []
    counters = {"fox": 0, "wolf": 0}
    for row in rows:
        category = row["category"]
        counters[category] += 1
        number = counters[category]
        image = Path(row["path"]).name
        page = html.escape(row.get("file_page") or row.get("source_url") or "#")
        scientific = row.get("source_title") or {"fox": "Vulpes vulpes", "wolf": "Canis lupus"}[category]
        source = html.escape(row.get("source", "unknown"))
        cards.append(
            f"<figure><div class='number'>{category} {number:02d}</div>"
            f"<a href='{page}' target='_blank'><img src='{html.escape(Path(row['path']).as_uri())}'></a>"
            f"<figcaption><b>{html.escape(row.get('id',''))}</b><br>"
            f"<span class='scientific'>{html.escape(scientific)}</span><br>"
            f"{source} · {row.get('width','?')} × {row.get('height','?')} px<br>"
            f"<a href='{page}' target='_blank'>Open source page</a></figcaption></figure>"
        )
    body = """<!doctype html><meta charset='utf-8'><title>PetVision wildlife candidates</title>
<style>body{font-family:system-ui,sans-serif;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px}figure{margin:0;padding:12px;border:1px solid #bbb;border-radius:6px}img{display:block;width:100%;height:420px;object-fit:contain;background:#eee}.number{font-weight:700;font-size:18px;margin-bottom:8px}.scientific{font-style:italic}figcaption{line-height:1.5;margin-top:8px}</style>
<h1>PetVision wildlife candidates</h1><p>Previously rejected records remain in their source manifests but are omitted here. Review taxonomy, image semantics, source license and source-group separation. Click each preview or source link for the original record.</p><main>""" + "".join(cards) + "</main>"
    (output / "review.html").write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/rejection"))
    parser.add_argument("--output", type=Path, default=Path("data/rejection/wildlife_review"))
    args = parser.parse_args()
    rows = load_rows(args.root)
    write_sheet(args.output, rows)
    print(json.dumps({"displayed": len(rows), "by_category": {c: sum(r["category"] == c for r in rows) for c in ("fox", "wolf")}, "output": str((args.output / "review.html").resolve())}, indent=2))


if __name__ == "__main__":
    main()
