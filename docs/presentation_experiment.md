# PetVision presentation experiment

From the repository root, with the project virtual environment active:

```powershell
.\.venv\Scripts\python.exe -m scripts.presentation_experiment
```

The default run uses `data/samples/test.jpg`, `cat.png`, and `mixed_pets.png`.
It writes to `runs/presentation_demo/`. If that folder already contains files,
the script creates a timestamped subfolder instead. An explicitly supplied
nonempty `--output` folder is refused so earlier results are preserved.

To try unusual perspectives, stuffed animals, disguises, or occlusions, pass
one or more local photos. For example:

```powershell
.\.venv\Scripts\python.exe -m scripts.presentation_experiment `
  --image C:\photos\stuffed_dog.jpg `
  --image C:\photos\hidden_cat.jpg `
  --output runs/presentation_demo/unusual_pets
```

Requires the local YOLO, cat, and dog checkpoints listed in
[`petvision_pipeline.md`](petvision_pipeline.md). No download or training is
performed. The detector and breed models are loaded once per run. The sample
sweep uses 3 images × 4 degradations × 5 levels × 2 pipeline modes = 120
predictions. Noise is deterministic. The exact severity values and seed are in
`experiment_config.json` beside the results.

Each condition passes the **same degraded input** to standard YOLO (adaptive
mode off) and adaptive PetVision (mode on). The adaptive policy chooses the
YOLO input; breed classifiers receive crops from the degraded input before
adaptive enhancement. The script also saves the actual selected YOLO image.
It does not change any production threshold or checkpoint.

Outputs:

- `detections.csv`: one row per tracked original-image detection and mode,
  plus rows for extra detections. Missing tracked detections have `detected=0`
  and an empty confidence, box, and breed field. If an image has no detections,
  `no_detections` rows still record the quality measurements and enhancement
  action. `breed_predictions` and `bbox` are JSON inside CSV cells.
- `annotated/`: actual detected boxes, species, confidence, and stable anchor
  labels. `extra` marks a detection with no matching original-image anchor.
- `comparisons/`: five severity rows showing the original, degraded, and
  adaptive YOLO input images, including the selected action.
- `graphs/`: YOLO confidence against severity, with gaps for missing
  detections; a second panel shows detection presence.
- `cases/` and `findings.md`: selected confidence gains and losses, any
  detection recoveries or losses, breed/species shifts, and first missing
  severity levels.

Anchors are standard YOLO detections on each original image, matched to later
outputs one-to-one by bounding-box intersection-over-union of at least 0.30.
Species is intentionally ignored during matching so class flips are visible.
These anchors are **not ground truth**. Extra detections may be real or false
positives; this small sample cannot measure precision, recall, mAP, or breed
accuracy. Breed softmax scores are model confidence, not guaranteed correctness.
The original image is repeated in each family at level 0 for clear graph
baselines. Annotated JPEGs are resized for presentation only; model inference
always uses full input pixels.
