import argparse,csv
from pathlib import Path
def main():
 p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('out'); a=p.parse_args(); rows=list(csv.DictReader(open(a.csv))); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 keys=[]
 for r in rows:
  k=(r['partition'],r['condition']);
  if k not in keys: keys.append(k)
 arms=['standard','adaptive_v1','adaptive_v2']; x=range(len(keys)); width=.25
 for metric,title in [('mAP50','mAP50'),('mAP50-95','mAP50-95'),('detector_latency_mean_ms','Detector latency (ms)')]:
  fig,ax=plt.subplots(figsize=(12,5))
  for j,arm in enumerate(arms):
   vals=[]
   for k in keys:
    z=next(r for r in rows if (r['partition'],r['condition'])==k and r['arm']==arm); vals.append(float(z[metric]))
   ax.bar([i+(j-1)*width for i in x],vals,width,label=arm)
  ax.set_xticks(list(x),[f'{p}:{c}' for p,c in keys],rotation=40,ha='right'); ax.set_title(title); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric.replace("-","_")}.png',dpi=150); plt.close(fig)
 lines=['# Three-arm comparison summary','', 'Results include original development, validation and external partitions plus fixed synthetic validation conditions. Paired mAP confidence intervals are not present in the upstream comparator artifacts; no intervals are fabricated.','', '| Partition | Condition | Arm | mAP50 | mAP50-95 | Precision | Recall | F1 | Enhancement frequency | Recovered | Harmed |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows: lines.append(f"| {r['partition']} | {r['condition']} | {r['arm']} | {float(r['mAP50']):.4f} | {float(r['mAP50-95']):.4f} | {float(r['precision']):.4f} | {float(r['recall']):.4f} | {float(r['F1']):.4f} | {float(r['enhancement_frequency']):.3f} | {r['recovered_detections']} | {r['harmed_detections']} |")
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
