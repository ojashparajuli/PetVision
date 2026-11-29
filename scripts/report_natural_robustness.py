"""Summarize condition slices from an evaluation prediction bundle."""
import argparse,csv,json
from pathlib import Path
from src.evaluation.natural_robustness import fixed_metrics, match, map_metrics
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('predictions'); ap.add_argument('output'); a=ap.parse_args()
    rows=json.loads(Path(a.manifest).read_text()).get('rows',[]); pred=json.loads(Path(a.predictions).read_text()); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    result=[]
    for c in sorted({x for r in rows for x in r.get('conditions',[]) }):
        selected=[r for r in rows if c in r.get('conditions',[])]; actions=[pred[r['image_id']].get('adaptive_action','none') for r in selected]
        result.append({'condition':c,'images':len(selected),'enhanced_images':sum(x!='none' for x in actions),'enhancement_frequency':sum(x!='none' for x in actions)/len(actions) if actions else 0})
    with (out/'condition_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0] if result else ['condition']); w.writeheader(); w.writerows(result)
    (out/'comparison.md').write_text('# Natural robustness comparison\n\nCondition slices are reported only where manually annotated. This report does not infer or impute condition coverage.\n\n| Condition | Images | Enhanced | Frequency |\n|---|---:|---:|---:|\n' + ''.join(f"| {r['condition']} | {r['images']} | {r['enhanced_images']} | {r['enhancement_frequency']:.3f} |\n" for r in result))
    if result:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.bar([r['condition'] for r in result],[r['enhancement_frequency'] for r in result]); plt.xticks(rotation=35,ha='right'); plt.ylabel('Adaptive enhancement frequency'); plt.tight_layout(); plt.savefig(out/'enhancement_frequency.png',dpi=140); plt.close()
    records = {'standard': [], 'adaptive': []}
    failures = []
    for row in rows:
        item = pred[row['image_id']]
        for arm in records:
            records[arm].append(item[arm])
        s = match(item['standard']['predictions'], item['standard']['truths'])
        a = match(item['adaptive']['predictions'], item['adaptive']['truths'])
        if s[1] or s[2] or a[1] or a[2]:
            failures.append({
                'image_id': row['image_id'],
                'conditions': ','.join(row.get('conditions', [])) or 'none',
                'standard_tp': s[0], 'standard_fp': s[1], 'standard_fn': s[2],
                'adaptive_tp': a[0], 'adaptive_fp': a[1], 'adaptive_fn': a[2],
                'adaptive_action': item.get('adaptive_action', 'none'),
            })
    failure_fields = list(failures[0]) if failures else ['image_id','conditions','standard_tp','standard_fp','standard_fn','adaptive_tp','adaptive_fp','adaptive_fn','adaptive_action']
    with (out/'failure_analysis.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=failure_fields); w.writeheader(); w.writerows(failures)
    summary = []
    for arm in ('standard', 'adaptive'):
        counts = [dict(zip(('tp','fp','fn'), match(x['predictions'], x['truths']))) for x in records[arm]]
        summary.append({'arm': arm, **fixed_metrics(counts), **map_metrics(records[arm])})
    with (out/'failure_analysis.md').open('w', encoding='utf-8') as f:
        f.write('# Failure analysis\n\n')
        f.write(f'Rows with at least one FP or FN in either arm: **{len(failures)} / {len(rows)}**.\n\n')
        f.write('This is an exploratory analysis against AI-assisted annotations with partial human verification.\n')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    labels = ['mAP50', 'Precision', 'Recall', 'F1']
    keys = ['map50', 'precision', 'recall', 'f1']
    x = list(range(len(labels))); width = .36
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, arm in enumerate(('standard', 'adaptive')):
        vals = [summary[j][k] for k in keys]
        ax.bar([v + (j-.5)*width for v in x], vals, width, label=arm)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel('Score'); ax.set_title('Natural robustness: standard vs adaptive'); ax.legend(); fig.tight_layout(); fig.savefig(out/'standard_vs_adaptive_metrics.png', dpi=180); plt.close(fig)
if __name__=='__main__': main()
