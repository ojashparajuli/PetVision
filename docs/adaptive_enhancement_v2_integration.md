# Adaptive enhancement integration

V1 remains the default and its implementation is unchanged. The frozen V2
policy is tracked in
[`configs/adaptive_enhancement_v2_policy.json`](../configs/adaptive_enhancement_v2_policy.json).
The full comparison output remains at
`runs/policy_comparison_suite/summary.csv` with figures beside it; `runs/` is
intentionally ignored because it contains generated evaluation output.

## Selecting a policy

Use the same detector checkpoint and select one arm explicitly at construction:

```python
from src.petvision_pipeline import PetVisionPipeline

common = {"detector_model_path": r"C:\Users\crisu\Desktop\PetVision\models\yolo11n.pt"}
standard = PetVisionPipeline(adaptive_enhancement=False, **common)
v1 = PetVisionPipeline(adaptive_enhancement=True, enhancement_policy="v1", **common)
v2 = PetVisionPipeline(adaptive_enhancement=True, enhancement_policy="v2", **common)
```

For an existing pipeline, `predict(..., adaptive_enhancement=False)` selects
Standard, while `predict(..., adaptive_enhancement=True,
enhancement_policy="v1"|"v2")` selects the requested adaptive arm. V2 reads
its frozen policy defaults from the implementation; the tracked JSON is the
reproducibility record used by the experiment suite.

## Evaluation interpretation

The suite's `mAP50_ci95_*` and `mAP50-95_ci95_*` columns are 200-resample
bootstrap percentile 95% CIs for each arm's AP estimate, resampling that arm's
per-image matching statistics. They are **individual-arm estimates**, not CIs
for Standard-to-adaptive paired differences. Recovered/harmed detections are
paired per-image changes at deployment confidence 0.25; their image-rate CIs
are Wilson intervals. AP retains low-confidence predictions (`conf=0.001`),
as required for AP calculation.

The development partition (134 images) is diagnostic only. Validation (58)
and external COCO (100 previously evaluated images) are reported separately;
they were not used to derive or tune V2. The external comparator's Standard
mAP50 is 0.8467. The retrospective value reported near 0.6697 is consistent
with its `mAP50-95` field, not mAP50 (its mAP50 is about 0.8464), so those
figures are not the same metric.

The 200 resamples provide a coarse, seed-dependent uncertainty indication and
are not a substitute for a larger bootstrap or a new held-out cohort. The
external result is also limited by reuse of previously evaluated images and
therefore should not be treated as an independent fresh benchmark.

## Reproduction records

The policy derivation and comparison entry points are
`scripts/derive_adaptive_v2_policy.py` and
`scripts/compare_detection_policies.py`; summarization is handled by
`scripts/summarize_policy_comparison_suite.py`. Use the original environment
and explicit paths below (Git Bash):

```bash
cd /c/Users/crisu/Desktop/PetVision-enhancement
export PYTHONPATH=/c/Users/crisu/Desktop/PetVision-enhancement
PY=/c/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe

# Policy derivation (historical; do not rerun when using the frozen policy)
"$PY" -m scripts.derive_adaptive_v2_policy \
  --images /c/Users/crisu/Desktop/PetVision/data/coco/images \
  --split /c/Users/crisu/Desktop/PetVision/runs/adaptive_enhancement/split.csv \
  --output /c/Users/crisu/Desktop/PetVision-enhancement/configs/adaptive_enhancement_v2_policy.json

# Three-arm comparison with the frozen policy
"$PY" -m scripts.compare_detection_policies \
  --images /c/Users/crisu/Desktop/PetVision/data/coco/images \
  --labels /c/Users/crisu/Desktop/PetVision/data/coco/labels \
  --model /c/Users/crisu/Desktop/PetVision/models/yolo11n.pt \
  --v2-policy /c/Users/crisu/Desktop/PetVision-enhancement/configs/adaptive_enhancement_v2_policy.json \
  --output /c/Users/crisu/Desktop/PetVision-enhancement/runs/policy_comparison_suite \
  --device 0 --run-gpu

"$PY" -m scripts.summarize_policy_comparison_suite \
  --input /c/Users/crisu/Desktop/PetVision-enhancement/runs/policy_comparison_suite \
  --output /c/Users/crisu/Desktop/PetVision-enhancement/runs/policy_comparison_suite
```

The derivation command is historical and must not be rerun for integration;
the comparison command must consume the frozen JSON. The generated CSV and
figures should remain locally available but ignored. Track source, tests,
this guide, and the small frozen policy JSON; do not track datasets, weights,
temporary enhanced images, Ultralytics run directories, caches, or plots.
