# Unified PetVision pipeline

`src.petvision_pipeline.PetVisionPipeline` joins the frozen adaptive image
enhancement policy, YOLO cat/dog detection, and Ojash's existing ResNet-18
breed inference functions. It has no frontend dependency. It returns ordinary
Python dictionaries that can be serialized as JSON.

## Setup and model files

From the repository root, install `requirements.txt` in the project virtual
environment. The following local checkpoints must be present:

| File | Purpose |
|---|---|
| `models/yolo11n.pt` | YOLO11n cat/dog detector |
| `models/cats/best_model.pth` | 42-class cat ResNet-18 |
| `models/dogs/best_model.pth` | 120-class dog ResNet-18 |

The cat and dog `class_names.json` and `model_config.json` files are included
in the repository. Keep their class order: output index maps directly to the
same position in `class_names.json`. Model weights are ignored by Git and must
be supplied locally. Generated training results are also ignored and are not
needed for inference. A missing YOLO checkpoint raises `ModelLoadError` when
the pipeline is constructed. A missing breed checkpoint is reported on each
affected detection as a `model_load_error`, allowing other pets in the image
to retain their predictions. No training or dataset download is needed for
inference.

YOLO and the breed modules select CUDA when available, otherwise CPU. The
pipeline constructs YOLO once. Each breed module loads on first use and is
reused across subsequent pets and calls. Initial calls include model loading
and warmup time in `processing_time_ms`.

## Calling from an application

Create one pipeline instance at application startup and reuse it for requests:

```python
import json

from src.petvision_pipeline import PetVisionPipeline

pipeline = PetVisionPipeline(detection_confidence=0.25)
result = pipeline.predict("data/samples/mixed_pets.png")
response_body = json.dumps(result, allow_nan=False)

# Comparison mode: assess quality but pass the original image to YOLO.
baseline = pipeline.predict("data/samples/mixed_pets.png",
                            adaptive_enhancement=False)
```

The sample paths above are relative to the repository root. In an application
started from another directory, pass an absolute path to the uploaded image,
or pass its PIL image or BGR NumPy array. The pipeline locates model files
relative to its own source file, independently of the current directory.

`predict` accepts a path, a PIL image, or a three-channel `uint8` NumPy array.
NumPy arrays use OpenCV **BGR** channel order; PIL images are converted from
RGB. Images must be at least 8 pixels on each side. The pipeline makes its own
copy of NumPy input and does not mutate the caller's image.

The default path measures whole-image quality with `AdaptiveEnhancer`, applies
its frozen action, and sends that selected image to `YOLODetector`. For each
detection, the returned box is applied to the **original** image. The BGR crop
is converted to a PIL RGB image and passed to Ojash's existing
`predict_breed` (cat) or `predict_dog_breed` (dog), each with `top_k=3`. The
legacy 37-class `src/classifier.py` is not used. `adaptive_enhancement=False`
still measures quality and returns `enhancement_action: "none"`.

## Output

```python
{
    "image_quality": {
        "brightness": 102.7,
        "contrast": 52.3,
        "laplacian_variance": 94.6,
        "noise_sigma": 0.5,
        "measured_width": 640,
        "measured_height": 428,
        "scale": 0.5,
    },
    "enhancement_action": "none",  # none, clahe, or sharpen
    "adaptive_enhancement_enabled": True,
    "detections": [
        {
            "species": "cat",
            "detection_confidence": 0.72,  # 0 to 1
            "bbox": [617, 139, 1039, 956],  # x1, y1, x2, y2; original pixels
            "breed_predictions": [
                {"breed": "American Shorthair", "confidence_percent": 78.8},
                {"breed": "Manx", "confidence_percent": 16.8},
                {"breed": "American Bobtail", "confidence_percent": 1.4},
            ],
        },
    ],
    "processing_time_ms": 325.6,
}
```

There is one entry per detected cat or dog, including multiple animals of the
same species. An image with no detections returns `detections: []`. Detection
confidence and breed confidence have different keys and units. Breed scores
are softmax percentages from the classifier; they are **not calibrated
probabilities of correctness**. The shown numbers are an illustrative shape,
not expected outputs for every run.

`InvalidImageError` indicates an absent, undecodable, unsupported, or too-small
image; a valid image with no pets returns `detections: []`. `ModelLoadError`
at construction indicates a missing or unusable YOLO checkpoint.
`DetectionError` indicates malformed detector output. If a breed checkpoint
is unavailable or a breed classifier fails, only that animal has
`breed_predictions: []`, a `classification_error` string, and a
`classification_error_type` of `model_load_error` or `inference_error`.
Other detections can still return predictions. The application can log the
error and display the partial result.

## Interpretation

The [adaptive evaluation](adaptive_enhancement_evaluation.md) measured YOLO
detection changes, not breed accuracy. Original-image crops are therefore the
default for breed inference. The policy's quality thresholds were calibrated
on whole images and have not been changed for this pipeline. Before enabling
enhanced crops for breed inference, compare original and enhanced crops on a
breed-labeled held-out set, including mixed scenes and degraded images.
