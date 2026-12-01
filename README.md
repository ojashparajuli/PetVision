# PetVision

PetVision detects cats and dogs with YOLO11n, then classifies original-image
crops with species-specific ResNet-18 breed models. Adaptive enhancement V1
and V2 are selectable pipeline modes.

## Run the app

```powershell
cd C:\Users\crisu\Desktop\PetVision
.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar supports Auto, CPU and CUDA inference. Auto prefers CUDA when it is
available. Override checkpoint locations with `PETVISION_DETECTOR_CHECKPOINT`,
`PETVISION_CAT_CHECKPOINT` and `PETVISION_DOG_CHECKPOINT`.

The sidebar selects the baseline cat classifier or the verified optimized A2
weighted-sampler classifier. The original dog and baseline cat checkpoints are
preserved. Frozen unknown-animal rejection is available only with the baseline
cat checkpoint, Standard mode, and its verified CUDA configuration; A2 is
disabled for that policy rather than silently reusing its thresholds.

Grad-CAM is optional in each detected-animal detail panel. It explains the
selected classifier, crop, and predicted class. It highlights influential
regions but does not prove that a prediction is correct.

## Use the pipeline

```python
from src.petvision_pipeline import PetVisionPipeline

pipeline = PetVisionPipeline()
result = pipeline.predict("data/samples/mixed_pets.png")
```

See [the pipeline guide](docs/petvision_pipeline.md) for configuration and
outputs. See [the evaluation guide](docs/end_to_end_evaluation.md) for
protocols and reproducible commands.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Research metrics are held-out results, not live-image confidence or production
guarantees. The A2 figures shown in Model Performance are classifier-only
oracle-species results; they are not optimized end-to-end pipeline results.

See [model setup](docs/model_setup.md) and [reproducibility notes](docs/reproducibility.md)
for checkpoint provenance, preprocessing, class ordering, and evaluation scope.
