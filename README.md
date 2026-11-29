# PetVision

PetVision detects cats and dogs with YOLO11n and routes original-image crops to
separate ResNet-18 breed classifiers. Its optional adaptive enhancement policy
acts on the image used for detection.

V1 remains the default. V2 is separately selectable with
`PetVisionPipeline(enhancement_policy="v2")`; see
[the V2 evaluation guide](docs/adaptive_enhancement_v2.md) for the
development-only derivation and comparison commands.

```python
from src.petvision_pipeline import PetVisionPipeline

pipeline = PetVisionPipeline()  # create once and reuse
result = pipeline.predict("data/samples/mixed_pets.png")
```

See [the pipeline guide](docs/petvision_pipeline.md) for model requirements,
application integration, output fields, and comparison mode. The
[adaptive evaluation](docs/adaptive_enhancement_evaluation.md) documents the
detector evidence and limits of the enhancement policy.

## Streamlit demonstration

The application is in `app.py` and uses the pipeline above with explicit local
checkpoint paths. It is pinned to CPU so launching the demo does not perform
GPU inference. Streamlit is already available in the project Python
environment; no new dependency installation is required for this checkout.

From `C:\Users\crisu\Desktop\PetVision-interface`, launch it with:

```powershell
python -m streamlit run app.py
```

Use the original PetVision environment and existing checkpoints directly:

```bash
cd /c/Users/crisu/Desktop/PetVision-interface
export PETVISION_DETECTOR_CHECKPOINT=/c/Users/crisu/Desktop/PetVision/models/yolo11n.pt
export PETVISION_CAT_CHECKPOINT=/c/Users/crisu/Desktop/PetVision/models/cats/best_model.pth
export PETVISION_DOG_CHECKPOINT=/c/Users/crisu/Desktop/PetVision/models/dogs/best_model.pth
/c/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

The app expects `models/yolo11n.pt`, `models/cats/best_model.pth`, and
`models/dogs/best_model.pth`. Override them without copying weights with
`PETVISION_DETECTOR_CHECKPOINT`, `PETVISION_CAT_CHECKPOINT`, and
`PETVISION_DOG_CHECKPOINT`. Run focused tests with:

```powershell
python -m pytest -q tests/test_app.py tests/test_petvision_pipeline.py
```
