"""Evaluate saved standard/adaptive predictions; never runs inference."""
import argparse, csv, json
from pathlib import Path
from src.evaluation.natural_robustness import fixed_metrics,map_metrics,bootstrap_delta,match

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("predictions"); ap.add_argument("output"); ap.add_argument("--bootstrap",type=int,default=1000); a=ap.parse_args()
    m=json.loads(Path(a.manifest).read_text()); p=json.loads(Path(a.predictions).read_text()); rows=m.get('rows',m)
    status=m.get('status','')
    if not (status == 'retrospective_not_held_out' or (status in {'approved_held_out','approved_fresh'} and rows and all(r.get('annotations_frozen') for r in rows))):
        raise RuntimeError('manifest is not approved for evaluation')
    standard,adaptive={},{}
    for r in rows:
        k=r['image_id']; standard[k]=p[k]['standard']; adaptive[k]=p[k]['adaptive']
    summary=[]; per_image=[]
    for arm,data in [('standard',standard),('adaptive',adaptive)]:
        rec=list(data.values()); counts=[dict(zip(('tp','fp','fn'),__import__('src.evaluation.natural_robustness',fromlist=['match']).match(x['predictions'],x['truths']))) for x in rec]
        summary.append({'arm':arm,**fixed_metrics(counts),**map_metrics(rec),'images':len(rec),
                        'mean_latency_ms':sum(x.get('latency_ms',0) for x in rec)/len(rec) if rec else 0})
    for k in sorted(standard):
        s=match(standard[k]['predictions'],standard[k]['truths']); d=match(adaptive[k]['predictions'],adaptive[k]['truths'])
        per_image.append({'image_id':k,'standard_tp':s[0],'standard_fp':s[1],'standard_fn':s[2],
                          'adaptive_tp':d[0],'adaptive_fp':d[1],'adaptive_fn':d[2],
                          'recovered_detections':max(0,s[2]-d[2]),'newly_missed_detections':max(0,d[2]-s[2]),
                          'standard_latency_ms':standard[k].get('latency_ms',0),'adaptive_latency_ms':adaptive[k].get('latency_ms',0),
                          'enhancement_action':adaptive[k].get('enhancement_action','none')})
    delta,ci=bootstrap_delta(standard,adaptive,a.bootstrap); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    with (out/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    (out/'paired_delta.json').write_text(json.dumps({'map50_delta':delta,'ci95':ci,'bootstrap':a.bootstrap}))
    with (out/'per_image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=per_image[0] if per_image else ['image_id']); w.writeheader(); w.writerows(per_image)
if __name__=='__main__': main()
