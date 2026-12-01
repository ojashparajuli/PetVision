# PetVision

PetVision is a university computer-vision project that detects cats and dogs,
then predicts their breeds. It combines YOLO11n detection, original-image
cropping, species-specific ResNet-18 classifiers, adaptive enhancement and
Grad-CAM explainability.

The key pipeline rule is that enhancement may change the image sent to YOLO,
but breed classification uses the corresponding crop from the original image.
This keeps classifier input faithful to the uploaded pixels.

## Features

- YOLO11n cat/dog detection using COCO class IDs 15 and 16.
- Original-image crops for breed inference.
- Separate ResNet-18 classifiers for 42 cat breeds and 120 dog breeds.
- Quality measurement for brightness, contrast, sharpness and noise.
- Standard, Adaptive V1 and Adaptive V2 pipeline modes.
- Frozen V2 policy in [configs/adaptive_enhancement_v2_policy.json](configs/adaptive_enhancement_v2_policy.json).
- Top-three breed predictions, audit-friendly JSON output and model caching.
- CPU inference and optional NVIDIA CUDA inference.
- Frozen unknown-animal rejection for its verified Standard + CUDA configuration.
- Standalone Grad-CAM visualizations for selected ResNet-18 predictions.
- Streamlit UI with an image-quality lab, pipeline walkthrough and performance view.
- Tests covering detection, preprocessing, classification, rejection, evaluation and the app.

## System architecture

~~~mermaid
flowchart TD
    A[Input image] --> B[Quality assessment]
    B --> C{Selected mode}
    C -->|Standard| D[Original image]
    C -->|Adaptive V1| E[Adaptive V1 enhancement]
    C -->|Adaptive V2| F[Adaptive V2 frozen policy]
    E --> G[Enhanced detector input]
    F --> G
    D --> H[YOLO11n detector]
    G --> H
    H --> I[Cat or dog detection boxes]
    I --> J[Crop boxes from original image]
    J --> K{Detected species}
    K -->|Cat| L[Cat ResNet-18: 42 breeds]
    K -->|Dog| M[Dog ResNet-18: 120 breeds]
    L --> N[Top-3 breed predictions]
    M --> N
    N --> O[Results, audit data and optional rejection]
    J --> P[Standalone Grad-CAM analysis]
~~~

## Installation

These instructions use repository-relative paths and assume the repository
directory is named PetVision.

### Clone

~~~bash
git clone <repository-url>
cd PetVision
~~~

Replace <repository-url> with the URL supplied by the project team. If using
an archive, unpack it and enter the directory containing app.py.

### Create and activate a virtual environment

Windows PowerShell:

~~~powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
~~~

Windows Git Bash:

~~~bash
python -m venv .venv
source .venv/Scripts/activate
~~~

Linux/macOS:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
~~~

If PowerShell blocks activation, use .venv\\Scripts\\python.exe directly or
adjust the current-user execution policy.

### Install dependencies

The repository has one dependency file, [requirements.txt](requirements.txt).

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

The file includes PyTorch, torchvision, Ultralytics, OpenCV, NumPy, Pillow,
Streamlit and the test dependencies.

## Python and PyTorch requirements

The code is intended for Python 3.10 or newer; Python 3.13 was used for the
latest local verification. Use a supported Python version for which PyTorch
provides wheels on your platform. Python 3.10–3.12 may be preferable if a
dependency has not yet published a wheel for your newest Python release.

The requirements file installs the default PyTorch build available to pip.
That is sufficient for CPU inference. For NVIDIA acceleration, install a
PyTorch build matching the CUDA runtime supported by the NVIDIA driver before
or instead of the torch and torchvision entries, using the official PyTorch
installation selector. Verify the installation with:

~~~bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
~~~

CPU inference is supported and is the portable fallback. CUDA is optional for
the main pipeline, but required by the frozen unknown-animal rejection setup.

## Model setup

Checkpoint files are not tracked in Git. Obtain the exact project checkpoints
from the project team or course handoff, then place them here:

| Path | Purpose |
|---|---|
| models/yolo11n.pt | YOLO11n cat/dog detector |
| models/cats/best_model.pth | 42-class cat ResNet-18 |
| models/dogs/best_model.pth | 120-class dog ResNet-18 |

The matching class_names.json and model_config.json files are tracked. Do not
rename or reorder the class lists.

The current repository does not provide public model download links. A
maintainer still needs to distribute the three inference checkpoints and
document their download location and license before a completely new clone can
run inference without a separate handoff. This is the main setup blocker.

Verify files and hashes after obtaining them:

~~~powershell
Get-FileHash .\\models\\yolo11n.pt -Algorithm SHA256
Get-FileHash .\\models\\cats\\best_model.pth -Algorithm SHA256
Get-FileHash .\\models\\dogs\\best_model.pth -Algorithm SHA256
~~~

~~~bash
sha256sum models/yolo11n.pt models/cats/best_model.pth models/dogs/best_model.pth
~~~

The tracked provenance records these classifier hashes:

| Artifact | SHA-256 |
|---|---|
| Original cat baseline checkpoint | 1992a87359181d6ed93adadfb19af8c9f52d865451e5edbba32e9293dd44431c |
| A2 / optimized cat checkpoint | e4a15daae21ffb6568726504a719785c061fee18c9f1f6729321b78280fecb4d |

The detector and dog-checkpoint distribution records are not included in this
checkout. Treat a hash mismatch as a provenance failure. Alternate checkpoint
locations are supported through PETVISION_DETECTOR_CHECKPOINT,
PETVISION_CAT_CHECKPOINT and PETVISION_DOG_CHECKPOINT.

## Run the application

From the repository root, with the virtual environment active:

~~~bash
python -m streamlit run app.py
~~~

Open the local URL printed by Streamlit. Auto selects CUDA when available and
otherwise uses CPU. The checked-in test_images examples are optional; data
assets and large evaluation datasets are not required for uploaded images.

## Use the Python pipeline

~~~python
from src.petvision_pipeline import PetVisionPipeline

pipeline = PetVisionPipeline()
result = pipeline.predict("data/samples/mixed_pets.png")
~~~

See the [pipeline guide](docs/petvision_pipeline.md) for configuration,
outputs and failure behavior.

## Modes, Grad-CAM and rejection

| Mode | Detector input | Classifier input |
|---|---|---|
| Standard | Original image | Original-image crop |
| Adaptive V1 | V1-selected enhanced image | Original-image crop |
| Adaptive V2 | Frozen V2-policy output | Original-image crop |

Adaptive V1 and V2 are enhancement policies, not separate classifiers.
Grad-CAM uses the final convolutional block of a ResNet-18 to produce a
heatmap and overlay. It is a qualitative aid, not a causal explanation or
correctness guarantee; see [the Grad-CAM guide](experiments/gradcam/README.md).
It is currently standalone and not integrated into the Streamlit UI.

Unknown-animal rejection is a frozen, route-specific abstention rule. The UI
disables it for incompatible modes or devices. It is compatible only with the
recorded Standard + CUDA configuration and is not a general OOD guarantee.

## Verified experimental results

### Classifier-only: baseline versus A2

These results supply the correct species to the cat classifier. They do not
include YOLO detection or end-to-end routing.

| Model | Top-1 | Top-3 | Macro F1 | Weighted F1 | Images |
|---|---:|---:|---:|---:|---:|
| Baseline | 52.43% | 76.06% | 24.47% | 47.91% | 5,260 |
| A2 weighted sampler | 53.31% | 76.25% | 30.94% | 51.79% | 5,260 |

Source: [cat optimization notes](experiments/cat_optimization/OPTIMIZATION_README.md)
and [A2 evaluation instructions](experiments/classifier_evaluation/README.md).

### End-to-end: baseline pipeline

These results include YOLO routing and original-image crop classification. Arm
A is an oracle-species classifier reference; Arm B is Standard end-to-end.
**A2 was not evaluated end-to-end and is not represented here.**

| Species | Arm | Top-1 | Top-3 | Images |
|---|---|---:|---:|---:|
| Dog | A: oracle species | 72.85% | 90.38% | 8,523 |
| Dog | B: Standard end-to-end | 61.19% | 75.92% | 8,523 |
| Cat | A: oracle species | 52.43% | 76.06% | 5,260 |
| Cat | B: Standard end-to-end | 48.04% | 70.32% | 5,260 |
| Combined | A: oracle species | 65.06% | 84.92% | 13,783 |
| Combined | B: Standard end-to-end | 56.17% | 73.79% | 13,783 |

Adaptive V1 results are in the [final evaluation summary](docs/final_evaluation_summary.md).
The complete protocol is in the [end-to-end evaluation guide](docs/end_to_end_evaluation.md).
These are held-out research results, not live-image confidence scores.

## Dataset, model and training references

- Dog evaluation: Stanford Dogs membership and split/provenance records in [docs/end_to_end_evaluation.md](docs/end_to_end_evaluation.md).
- Cat training/evaluation: the ma7555/cat-breeds-dataset reference and verified split manifests in [docs/end_to_end_evaluation.md](docs/end_to_end_evaluation.md).
- Detector robustness: COCO-based manifests and adaptive enhancement evaluation in [docs/adaptive_enhancement_evaluation.md](docs/adaptive_enhancement_evaluation.md).
- Training and optimization: [experiments/cat_optimization](experiments/cat_optimization), with checkpoint and split provenance described in [docs/end_to_end_evaluation.md](docs/end_to_end_evaluation.md).
- The original training notebook is not in this checkout; its recorded SHA-256 is preserved in the provenance metadata. The notebook and source dataset distribution must be supplied separately for full training reproduction.

## Project structure

~~~text
PetVision/
├── app.py                         # Streamlit application
├── requirements.txt               # Runtime and test dependencies
├── src/                           # Detector, classifiers, preprocessing, evaluation
├── models/                        # Metadata; checkpoints supplied separately
├── configs/                       # Frozen adaptive policies
├── docs/                          # Pipeline, evaluation and reproducibility guides
├── experiments/                   # Training, A2 evaluation and Grad-CAM
├── scripts/                       # Dataset and evaluation entry points
├── tests/                         # Automated tests
├── test_images/                   # Small application examples when distributed
└── artifacts/                     # Tracked research metadata and review artifacts
~~~

## Testing

From the repository root:

~~~bash
python -m pytest -q
~~~

Latest verified result: **455 passed, 4 warnings**. Warnings are non-fatal and
their text can vary with Python and dependency versions.

## Known limitations

- Checkpoints, large datasets, generated runs and the original training notebook are not distributed in Git.
- No public checkpoint download links or complete model license/distribution record is present yet.
- A2 improves the classifier-only cat experiment, but its end-to-end behavior has not been evaluated.
- Grad-CAM is standalone and qualitative.
- Unknown-animal rejection is small, route-specific and descriptive rather than a production OOD guarantee.
- Exact content-disjoint checks do not rule out near-duplicates or upstream pretraining overlap.
- Image-level breed labels do not prove that the selected box covers the labeled animal; confidence scores are not calibrated probabilities.
- Inference latency depends on hardware, input shape and warm-up.

Detailed methods and provenance: [pipeline guide](docs/petvision_pipeline.md),
[final evaluation summary](docs/final_evaluation_summary.md), [end-to-end guide](docs/end_to_end_evaluation.md),
[adaptive enhancement documentation](docs/adaptive_enhancement_v2_integration.md), and
[unknown-animal rejection benchmark](docs/unknown_rejection_benchmark_20261128.md).

## Project team

- Sudin Katuwal
- Ojash Parajuli
- Nojan Devkota
