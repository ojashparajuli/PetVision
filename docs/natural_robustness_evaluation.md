# Natural robustness implementation

This worktree evaluates saved predictions only. It never downloads images and
never invokes YOLO during the regression suite. Images remain in the original
PetVision tree; manifests contain explicit paths, hashes and source groups.

The frozen assets are `C:\Users\crisu\Desktop\PetVision\models\yolo11n.pt` and
`runs\adaptive_enhancement\selected_policy.json`. The detector configuration is
classes 15/16, 640px, confidence 0.25, NMS IoU 0.7, max 300, no augmentation.

Create a review manifest from a JSON list of roughly 80–120 natural photographs:

```powershell
python -m scripts.prepare_natural_robustness_manifest candidates.json held_out.json --hash
```

Each row requires `image_id`, `path`, `source_group`, `split`, `conditions`,
`annotations_frozen` for held-out rows, and `truths` containing `class_id` and
`bbox` values. Use `pilot` for the existing 100-image external COCO retrospective
set. Keep synthetic variants out of this manifest.

After a future inference runner writes paired predictions (same image keys,
`standard` and `adaptive`, each with `predictions` and `truths`), report metrics:

```powershell
python -m scripts.evaluate_natural_robustness held_out.json predictions.json runs/natural_robustness --bootstrap 1000
```

The evaluator reports mAP50, mAP50–95, fixed-confidence precision/recall/F1,
and paired bootstrap mAP50 deltas. Condition summaries, recovered/newly missed
detections, enhancement frequency and latency are fields reserved in the
prediction schema for the inference runner. The annotation UI is deliberately
lightweight and local:

```powershell
python -m scripts.annotate_natural_robustness held_out.json --port 8765
```

Annotation priorities are natural low lighting, motion blur, partial occlusion
and low contrast. Add unusual angles, small/distant pets, crowding and complex
backgrounds when there are sufficient independent examples. Do not report breed
accuracy. Keep unknown animals in the rejection experiment's separate cohort.
## Fresh annotation workflow

The UI saves separately from the candidate manifest and supports mouse box
drawing, species edits, deletion, conditions, severity, progress, and explicit
approval. Run:

```powershell
python -m scripts.annotate_natural_robustness artifacts/natural_robustness/fresh_candidates.json --output artifacts/natural_robustness/fresh_candidates.annotated.json --port 8765
```

Use **Save** while reviewing and **Save + approve** only after all 100 images
are complete. Approval freezes rows and sets `status` to `approved_fresh` in
the output file; it does not alter `fresh_candidates.json`.

The saved retrospective audit verifies standard mAP50 `0.669715`, adaptive
mAP50 `0.667989`, paired delta `-0.001616`, CI `[-0.005813, 0]` without
inference. These AP values are not directly comparable with Ultralytics
`model.val()` AP: the retrospective evaluator reconstructs AP from serialized
predictions with its own envelope interpolation, while Ultralytics uses
internal per-image stats, class-wise averaging, and its own 101-point AP.
Fixed-confidence counts agree; closing the AP gap needs a CPU replay against
captured Ultralytics stats or new inference, not an unqualified GPU rerun.

After approval, execute the prepared fresh benchmark commands:

```powershell
python -m scripts.run_natural_robustness_inference artifacts/natural_robustness/fresh_candidates.annotated.json runs/natural_robustness/fresh_approved --device 0
python -m scripts.evaluate_natural_robustness artifacts/natural_robustness/fresh_candidates.annotated.json runs/natural_robustness/fresh_approved/predictions.json runs/natural_robustness/fresh_approved/metrics --bootstrap 1000
```

## Final exploratory run

The completed 100-image run uses `artifacts/natural_robustness/fresh_candidates.visual_draft.json`.
The dataset contains AI-assisted annotations with partial human verification: nine
condition-bearing severity values were assigned by direct visual inspection and
are marked `severity_source=ai_visual_inspection`. Results must therefore be
treated as exploratory, not independently verified ground truth.

Reproduce the final run with the PetVision virtual environment:

```powershell
$py = 'C:\Users\crisu\Desktop\PetVision\.venv\Scripts\python.exe'
& $py -m scripts.run_natural_robustness_inference artifacts/natural_robustness/fresh_candidates.visual_draft.json runs/natural_robustness/fresh_ai_assisted --device 0
& $py -m scripts.evaluate_natural_robustness artifacts/natural_robustness/fresh_candidates.visual_draft.json runs/natural_robustness/fresh_ai_assisted/predictions.json runs/natural_robustness/fresh_ai_assisted/metrics --bootstrap 1000
& $py -m scripts.report_natural_robustness artifacts/natural_robustness/fresh_candidates.visual_draft.json runs/natural_robustness/fresh_ai_assisted/predictions.json runs/natural_robustness/fresh_ai_assisted/report
```

Final artifacts are under `runs/natural_robustness/fresh_ai_assisted/`:
`metrics/summary.csv`, `metrics/paired_delta.json`, `metrics/per_image.csv`,
`report/standard_vs_adaptive_metrics.png`, `report/enhancement_frequency.png`,
`report/failure_analysis.csv`, and `report/failure_analysis.md`.
