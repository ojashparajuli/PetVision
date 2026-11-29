"""Create/validate a small natural robustness manifest without copying images."""
import argparse, hashlib, json
from pathlib import Path
from src.evaluation.natural_robustness import CONDITIONS, content_hash

def validate(rows, roots=()):
    ids=[r["image_id"] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError("duplicate image_id")
    groups={}
    for r in rows:
        if not r.get("source_group"): raise ValueError(f"missing source_group: {r['image_id']}")
        if r.get("split") not in {"development","held_out","pilot"}: raise ValueError("invalid split")
        if r.get("split")=="held_out" and not r.get("annotations_frozen",False): raise ValueError("held-out annotations must be frozen")
        if set(r.get("conditions",[]))-set(CONDITIONS): raise ValueError("unknown condition")
        if r["source_group"] in groups and groups[r["source_group"]]!=r["split"]: raise ValueError("source group crosses split")
        groups[r["source_group"]]=r["split"]
        if r.get("path") and not Path(r["path"]).exists(): raise ValueError(f"missing image: {r['path']}")
    hashes=[r.get("content_sha256") for r in rows if r.get("content_sha256")]
    if len(hashes)!=len(set(hashes)): raise ValueError("content overlap detected")
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("input"); ap.add_argument("output"); ap.add_argument("--hash",action="store_true")
    a=ap.parse_args(); rows=json.loads(Path(a.input).read_text())
    if a.hash:
        for r in rows: r["content_sha256"]=content_hash(r["path"])
    validate(rows); Path(a.output).write_text(json.dumps({"schema":"natural-robustness-v1","policy":"C:/Users/crisu/Desktop/PetVision/runs/adaptive_enhancement/selected_policy.json","rows":rows},indent=2))
if __name__=='__main__': main()
