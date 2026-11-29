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
