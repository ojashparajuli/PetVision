"""Reproducible metrics for the natural-image robustness experiment.

The module is inference-agnostic: predictions are supplied by a future runner,
which keeps tests and annotation review independent of model execution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CONDITIONS = ("low_lighting", "motion_blur", "partial_occlusion", "low_contrast",
              "unusual_angle", "small_distant", "crowded", "complex_background")
CLASS_IDS = {"cat": 15, "dog": 16}

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    area = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1]) - inter
    return inter / area if area else 0.

def match(predictions, truths, threshold=.5):
    used, tp = set(), 0
    for p in sorted(predictions, key=lambda x: -float(x["confidence"])):
        cls = CLASS_IDS.get(p["class"], p.get("class_id"))
        candidates = [(iou(p["bbox"], t["bbox"]), i) for i,t in enumerate(truths)
                      if i not in used and t["class_id"] == cls]
        if candidates and max(candidates)[0] >= threshold:
            _, i = max(candidates); used.add(i); tp += 1
    return tp, len(predictions)-tp, len(truths)-tp

def fixed_metrics(rows):
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    p = tp/(tp+fp) if tp+fp else 0.; r = tp/(tp+fn) if tp+fn else 0.
    return {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0., "tp": tp, "fp": fp, "fn": fn}

def _ap(records, iou_threshold=.5):
    truths = sum((r["truths"] for r in records), [])
    n = len(truths)
    if not n: return 0.
    ordered = sorted(((float(p["confidence"]), i, j, p) for i,r in enumerate(records) for j,p in enumerate(r["predictions"])), key=lambda x: -x[0])
    used={i:set() for i in range(len(records))}; tp=[]; fp=[]
    for _, i, _, p in ordered:
        candidates=[(iou(p["bbox"],t["bbox"]),j) for j,t in enumerate(records[i]["truths"])
                    if j not in used[i] and t["class_id"]==CLASS_IDS.get(p["class"],p.get("class_id"))]
        if candidates and max(candidates)[0] >= iou_threshold: used[i].add(max(candidates)[1]); tp.append(1); fp.append(0)
        else: tp.append(0); fp.append(1)
    precision=np.cumsum(tp)/(np.cumsum(tp)+np.cumsum(fp)); recall=np.cumsum(tp)/n
    mrec=np.r_[0., recall, 1.]; mpre=np.r_[0., precision, 0.]
    for i in range(len(mpre)-1, 0, -1): mpre[i-1]=max(mpre[i-1],mpre[i])
    changes=np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes+1]-mrec[changes])*mpre[changes+1]))

def map_metrics(records):
    return {"map50": _ap(records,.5), "map50_95": float(np.mean([_ap(records,x) for x in np.arange(.5,1.,.05)]))}

def bootstrap_delta(standard, adaptive, resamples=1000, seed=42):
    if not standard or set(standard) != set(adaptive):
        raise ValueError("paired bootstrap requires identical non-empty image keys")
    keys=sorted(set(standard)&set(adaptive)); rng=np.random.default_rng(seed); deltas=[]
    for _ in range(resamples):
        sample=rng.choice(keys,len(keys),replace=True)
        deltas.append(map_metrics([adaptive[k] for k in sample])["map50"]-map_metrics([standard[k] for k in sample])["map50"])
    return float(np.mean(deltas)), (float(np.percentile(deltas,2.5)),float(np.percentile(deltas,97.5)))

def content_hash(path):
    h=hashlib.sha256();
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
