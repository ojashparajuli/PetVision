"""Run validator-equivalent per-image three-arm predictions and bootstrap deltas."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(r'C:/Users/crisu/Desktop/PetVision'); ENH=Path(r'C:/Users/crisu/Desktop/PetVision-enhancement')
from src.evaluation.natural_robustness import map_metrics,bootstrap_delta,match
sys.path.insert(0,str(ENH))
from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer
from src.preprocessing.adaptive_enhancer_v2 import AdaptiveEnhancerV2,EnhancementV2Thresholds
def truth(path,w,h):
 out=[]
 for line in path.read_text().splitlines() if path.exists() else []:
  c,x,y,bw,bh=map(float,line.split()[:5]); out.append({'class_id':int(c),'bbox':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
 return out
def main():
 p=argparse.ArgumentParser(); p.add_argument('--output',default='runs/three_arm_per_image'); p.add_argument('--device',default='0'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 from ultralytics import YOLO
 model=YOLO(str(ROOT/'models/yolo11n.pt')); v1=AdaptiveEnhancer(); doc=json.loads((ENH/'runs/adaptive_enhancement_v2/selected_policy.json').read_text()); v2=AdaptiveEnhancerV2(EnhancementV2Thresholds(**doc['thresholds'])); sha=hashlib.sha256((ENH/'runs/adaptive_enhancement_v2/selected_policy.json').read_bytes()).hexdigest()
 split={r['image']:r['split'] for r in csv.DictReader((ROOT/'runs/adaptive_enhancement/split.csv').open())}; jobs=[]
 for stem,part in split.items():
  if part in ('development','validation'): jobs.append((stem,part,ROOT/'data/coco/images',ROOT/'data/coco/labels','original'))
 for r in json.loads((ROOT/'data/coco_external/selected_annotations.json').read_text()): jobs.append((str(r['image_id']),'external',ROOT/'data/coco_external/images',ROOT/'data/coco_external/labels','original'))
 for cond in ('dark','low_contrast','blurred','noisy'):
  for stem,part in split.items():
   if part=='validation': jobs.append((stem,part,ROOT/'data/coco_variants'/cond/'images',ROOT/'data/coco_variants'/cond/'labels',cond))
 from torch import cuda
 def infer(im,device):
  if cuda.is_available() and str(device).isdigit(): cuda.synchronize(int(device))
  t=time.perf_counter(); r=model.predict(source=im,device=device,classes=[15,16],conf=.001,iou=.7,imgsz=640,augment=False,verbose=False)[0]
  if cuda.is_available() and str(device).isdigit(): cuda.synchronize(int(device))
  ps=[{'class_id':int(c),'class':'cat' if int(c)==15 else 'dog','confidence':float(q),'bbox':[float(x) for x in b]} for b,q,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist())]
  return ps,(time.perf_counter()-t)*1000
 records=[]
 for stem,part,root,labels,cond in jobs:
  image=next((root/f'{stem}{e}' for e in ('.jpg','.png') if (root/f'{stem}{e}').exists()),None)
  if image is None: continue
  im=cv2.imread(str(image)); gt=truth(labels/f'{stem}.txt',im.shape[1],im.shape[0]); arms={}
  for name,enh in [('standard',None),('adaptive_v1',v1),('adaptive_v2',v2)]:
   z=enh.process(im) if enh else None; ps,ms=infer(z.image if z else im,a.device); arms[name]={'predictions':ps,'truths':gt,'latency_ms':ms,'action':z.action.value if z else 'none'}
  records.append({'image_id':f'{part}:{cond}:{stem}','partition':part,'condition':cond,'arms':arms})
 (out/'per_image.json').write_text(json.dumps({'v2_policy_sha256':sha,'confidence':.001,'iou':.7,'records':records},indent=2))
 rows=[]
 for part in sorted({r['partition'] for r in records}):
  for cond in sorted({r['condition'] for r in records if r['partition']==part}):
   rs=[r for r in records if r['partition']==part and r['condition']==cond]
   for arm in ('standard','adaptive_v1','adaptive_v2'):
    ar=[r['arms'][arm] for r in rs]; m=map_metrics(ar); c=[match(x['predictions'],x['truths']) for x in ar]; tp=sum(x[0] for x in c); fp=sum(x[1] for x in c); fn=sum(x[2] for x in c); pr=tp/(tp+fp) if tp+fp else 0; re=tp/(tp+fn) if tp+fn else 0; row={'partition':part,'condition':cond,'arm':arm,**m,'precision':pr,'recall':re,'f1':2*pr*re/(pr+re) if pr+re else 0,'images':len(rs),'enhancement_frequency':sum(x.get('action')!='none' for x in ar)/len(ar),'latency_mean_ms':float(np.mean([x['latency_ms'] for x in ar]))}
    if arm!='standard':
     base={x['image_id']:x['arms']['standard'] for x in rs}; other={x['image_id']:x['arms'][arm] for x in rs}; d,ci=bootstrap_delta(base,other,1000,42); row.update({'delta_map50':d,'ci95_low':ci[0],'ci95_high':ci[1]})
    rows.append(row)
 with (out/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
