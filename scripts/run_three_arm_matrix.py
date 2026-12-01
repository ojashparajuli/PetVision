"""Execute the frozen three-arm policy matrix using the existing comparator.

Images are symlinked into temporary partition views; source datasets are not
copied or modified. Synthetic variants are explicitly marked as such.
"""
import argparse, csv, json, os, shutil, subprocess, tempfile, sys
from pathlib import Path

ORIGINAL=Path(r"C:/Users/crisu/Desktop/PetVision")
ENHANCEMENT=Path(r"C:/Users/crisu/Desktop/PetVision-enhancement")
COMPARE=ENHANCEMENT/"scripts/compare_detection_policies.py"
V2_POLICY=ENHANCEMENT/"runs/adaptive_enhancement_v2/selected_policy.json"

def link_tree(records, source_images, source_labels, root):
    (root/'images').mkdir(parents=True); (root/'labels').mkdir(parents=True)
    for stem in records:
        src=source_images/f'{stem}.jpg'
        if not src.exists(): src=source_images/f'{stem}.png'
        if not src.exists(): continue
        os.link(src.resolve(), root/'images'/src.name)
        lab=source_labels/f'{stem}.txt'
        if lab.exists(): os.link(lab.resolve(), root/'labels'/lab.name)
    return root

def run_partition(name, images, labels, output, variant=None, stems=None):
    with tempfile.TemporaryDirectory(prefix='petvision_matrix_') as td:
        view=Path(td)/'view'; view=link_tree(stems or [p.stem for p in images.glob('*') if p.suffix.lower() in {'.jpg','.png'}], images, labels, view)
        cmd=[sys.executable,str(COMPARE),'--images',str(view/'images'),'--labels',str(view/'labels'),'--model',str(ORIGINAL/'models/yolo11n.pt'),'--v2-policy',str(V2_POLICY),'--output',str((Path.cwd()/output/name).resolve()),'--device','0','--run-gpu']
        env=os.environ.copy(); env['PYTHONPATH']=str(ENHANCEMENT)
        subprocess.run(cmd,cwd=str(ENHANCEMENT),env=env,check=True)
        return json.loads((output/name/'comparison.json').read_text())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='runs/three_arm_matrix'); a=ap.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    split={r['image']:r['split'] for r in csv.DictReader((ORIGINAL/'runs/adaptive_enhancement/split.csv').open())}
    images=ORIGINAL/'data/coco/images'; labels=ORIGINAL/'data/coco/labels'; all_stems=sorted(split)
    jobs=[]
    for part in ('development','validation'):
        stems=[s for s in all_stems if split[s]==part]; jobs.append((part,images,labels,stems,'original'))
    ext=ORIGINAL/'data/coco_external'; jobs.append(('external',ext/'images',ext/'labels',None,'original'))
    results=[]
    for name,im,lab,stems,condition in jobs:
        doc=run_partition(name,im,lab,out,stems=stems); results.extend(dict(r,partition=name,condition=condition) for r in doc['arms'])
    # Synthetic variants are available for the COCO policy pool; run validation
    # slices only to keep the matrix bounded and reproducible.
    for condition in ('dark','low_contrast','blurred','noisy'):
        im=ORIGINAL/'data/coco_variants'/condition/'images'; lab=ORIGINAL/'data/coco_variants'/condition/'labels'; stems=[s for s in all_stems if split[s]=='validation']
        doc=run_partition(f'validation_{condition}',im,lab,out,stems=stems); results.extend(dict(r,partition='validation',condition=condition,synthetic=True) for r in doc['arms'])
    fields=sorted({k for r in results for k in r});
    with (out/'three_arm_results.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(results)
    (out/'matrix_manifest.json').write_text(json.dumps({'v1_policy':str(ORIGINAL/'runs/adaptive_enhancement/selected_policy.json'),'v2_policy':str(V2_POLICY),'conditions':'original external/development/validation; synthetic dark, low_contrast, blurred, noisy validation','results':len(results)},indent=2))
if __name__=='__main__': main()
