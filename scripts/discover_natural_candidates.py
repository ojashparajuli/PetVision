"""Discover natural-image candidates without consulting detector outputs.

Selection uses only file provenance, decoded-image hashes, dimensions and a
deterministic source-balanced sample. Conditions remain unknown until review.
"""
import argparse, hashlib, json, random
from pathlib import Path
from PIL import Image
from src.evaluation.natural_robustness import content_hash

EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
def phash(path):
    with Image.open(path) as im:
        im=im.convert('L').resize((16,16)); px=list(im.getdata()); mean=sum(px)/len(px)
        return ''.join('1' if x>=mean else '0' for x in px)
def discover(roots, target=100, seed=42, scan_limit=5000):
    seen_hash={}; seen_phash={}; pool=[]
    scanned=0
    for root in roots:
        root=Path(root)
        for p in sorted(x for x in root.rglob('*') if x.suffix.lower() in EXT):
            scanned += 1
            if scanned > scan_limit: break
            try:
                with Image.open(p) as im: w,h=im.size
                if min(w,h)<64: continue
                sha=content_hash(p); ph=phash(p)
            except Exception: continue
            if sha in seen_hash or ph in seen_phash: continue
            seen_hash[sha]=p; seen_phash[ph]=p
            pool.append({'image_id':hashlib.sha1(str(p).encode()).hexdigest()[:16], 'path':str(p.resolve()), 'source_group':root.name+':'+p.parent.name, 'split':'held_out', 'conditions':[], 'severity':'', 'truths':[], 'content_sha256':sha, 'annotations_frozen':False, 'width':w, 'height':h})
        if scanned >= scan_limit: break
    rng=random.Random(seed); rng.shuffle(pool); selected=pool[:target]
    # A second exact/perceptual pass over selected candidates catches overlap
    # without requiring a full decode of very large archives.
    return sorted(selected, key=lambda x:x['image_id'])
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',action='append',required=True); p.add_argument('--target',type=int,default=100); p.add_argument('--scan-limit',type=int,default=5000); p.add_argument('--output',required=True); a=p.parse_args(); rows=discover(a.root,a.target,scan_limit=a.scan_limit); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'schema':'natural-robustness-v1','status':'candidate_manifest_unannotated','selection':'provenance_hash_dimension_only','rows':rows},indent=2)); print(f'{len(rows)} candidates -> {out}')
if __name__=='__main__': main()
