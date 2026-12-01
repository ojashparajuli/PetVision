# Adaptive enhancement V2

V1 remains the default and is unchanged in `src/preprocessing/adaptive_enhancer.py`.
V2 is selected with `enhancement_policy="v2"` on `PetVisionPipeline`, or by
using `AdaptiveEnhancerV2` directly.

V2 requires a strong, unambiguous signal, blocks dark/noisy/flat images,
treats low-contrast plus blur as ambiguous, and uses lower-strength CLAHE plus
controlled unsharp masking.

## CPU-only policy derivation

Use the original development images only—not generated variants, external COCO,
internal validation, or dog/cat test results:

```powershell
export PYTHONPATH="/c/Users/crisu/Desktop/PetVision-enhancement"
PY=/c/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe
"$PY" -m scripts.derive_adaptive_v2_policy \
  --images /c/Users/crisu/Desktop/PetVision/data/coco/images \
  --split /c/Users/crisu/Desktop/PetVision/runs/adaptive_enhancement/split.csv \
  --output /c/Users/crisu/Desktop/PetVision-enhancement/runs/adaptive_enhancement_v2/selected_policy.json
```

The current checkout has no `.venv`, ignored `data/`, model weights, or `runs/`
artifacts, so this command requires the original environment and data restored
at those explicit paths. It performs no model inference.

## GPU comparison (wait for authorization)

```powershell
export PYTHONPATH="/c/Users/crisu/Desktop/PetVision-enhancement"
PY=/c/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe
"$PY" -m scripts.compare_detection_policies \
  --images /c/Users/crisu/Desktop/PetVision/data/coco/images \
  --labels /c/Users/crisu/Desktop/PetVision/data/coco/labels \
  --model /c/Users/crisu/Desktop/PetVision/models/yolo11n.pt \
  --v2-policy /c/Users/crisu/Desktop/PetVision-enhancement/runs/adaptive_enhancement_v2/selected_policy.json \
  --output /c/Users/crisu/Desktop/PetVision-enhancement/runs/policy_comparison \
  --device 0 --run-gpu
```

The runner reports mAP50, mAP50-95, precision, recall, F1, enhancement count
and frequency, CPU policy latency, and paired per-image recovered/harmed counts
at deployment confidence 0.25. Temporary enhanced images are deleted after
evaluation; the source dataset is not permanently copied.

Limitations: policy selection uses global no-reference statistics; it is not
tuned from detector results; recovered/harmed counts use greedy IoU-0.5
matching; and latency is hardware-dependent. Pass the derived JSON to evaluate
the exact development-derived policy.
