# PetVision

**Detect every cat and dog in a photo, check and repair the image quality, and
predict each animal's breed.**

PetVision is a university computer-vision project. It combines a YOLO11n
detector, an image-quality check with adaptive enhancement, and two
species-specific ResNet-18 breed classifiers (42 cat breeds, 120 dog breeds),
wrapped in an interactive Streamlit app with Grad-CAM explanations.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-ee4c2c)
![YOLO](https://img.shields.io/badge/detector-YOLO11n-00a3e0)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Tests](https://img.shields.io/badge/tests-483%20passed-brightgreen)

---

## Contents

1. [Highlights](#highlights)
2. [How the pipeline works](#how-the-pipeline-works)
3. [Image quality check and adaptive enhancement](#image-quality-check-and-adaptive-enhancement)
4. [Quick start](#quick-start)
5. [Model setup](#model-setup)
6. [Using the app](#using-the-app)
7. [Using the Python pipeline](#using-the-python-pipeline)
8. [Results](#results)
9. [Testing](#testing)
10. [Project structure](#project-structure)
11. [Datasets and references](#datasets-and-references)
12. [Known limitations](#known-limitations)
13. [Further documentation](#further-documentation)
14. [Project team](#project-team)

---

## Highlights

| Area | What PetVision does |
|---|---|
| **Detection** | YOLO11n finds cats and dogs (COCO classes 15 and 16); every animal in the photo is kept. |
| **Quality check** | Measures brightness, contrast, sharpness and noise on every image. |
| **Adaptive enhancement** | Applies CLAHE or sharpening *only* when a single, clear quality problem is found (policies V1 and V2). |
| **Breed classification** | Separate ResNet-18 models: 42 cat breeds and 120 dog breeds, top-3 predictions each. |
| **Faithful crops** | Enhancement may change what the detector sees, but breeds are always predicted from the **original** pixels. |
| **Explainability** | Optional Grad-CAM heatmap for any prediction, generated from the exact model in use. |
| **Unknown-animal rejection** | Optional frozen abstention rule for its verified configuration (Standard mode on CUDA). |
| **Interactive app** | Analyze photos, degrade them in the Image Quality Lab, step through the pipeline and browse verified results. |
| **Runs anywhere** | CPU by default, NVIDIA CUDA when available. |

---

## How the pipeline works

```mermaid
flowchart TD
    A[Input image] --> B[Quality check<br/>brightness · contrast · sharpness · noise]
    B --> C{Mode}
    C -->|Standard| D[Original image]
    C -->|Adaptive V1| E[V1 policy: none / CLAHE / sharpen]
    C -->|Adaptive V2| F[V2 policy: stricter, lower strength]
    E --> G[Enhanced detector input]
    F --> G
    D --> H[YOLO11n detector]
    G --> H
    H --> I[Cat and dog boxes]
    I --> J[Crop each box from the ORIGINAL image]
    J --> K{Species}
    K -->|Cat| L[Cat ResNet-18 · 42 breeds]
    K -->|Dog| M[Dog ResNet-18 · 120 breeds]
    L --> N[Top-3 breeds per animal]
    M --> N
    N --> O[Result JSON · optional rejection · optional Grad-CAM]
```

**Key rule:** enhancement exists to help the *detector* find animals in poor
photos. The breed classifiers were trained on ordinary photos, so they always
receive the crop from the untouched original image.

---

## Image quality check and adaptive enhancement

### What is measured

Every image is converted to 8-bit grayscale and, if its longer side exceeds
640 px, downscaled to 640 px (the detector's input size). Smaller images are
never upscaled. Then four no-reference measurements are taken:

| Measurement | Definition | Signals |
|---|---|---|
| Brightness | Mean gray level (0–255) | Under-exposure |
| Contrast | Standard deviation of gray levels | Flat, washed-out images |
| Sharpness | Variance of the 3×3 Laplacian | Blur (normalized by contrast² before use) |
| Noise | Robust Immerkaer estimate: median of the noise-kernel response | Sensor noise (normalized by contrast before use) |

Implementation: [`src/preprocessing/image_quality.py`](src/preprocessing/image_quality.py).

### How the enhancement is chosen

Only the two enhancements that improved YOLO11n detection in our COCO
robustness experiment are used: **CLAHE** for low contrast (mAP50 0.798 → 0.858)
and **sharpening** for blur (mAP50 0.639 → 0.665). Gamma correction and
denoising did not help, so dark and noisy images are deliberately left alone.

| Rule (first match wins) | V1 action | V2 action |
|---|---|---|
| Nearly uniform image (contrast < 5) | none | none |
| Dark | none (brightness < 61.4) | none (brightness < 68) |
| Noisy relative to contrast | gate disabled | none (noise/contrast > 0.12) |
| Low contrast **and** blurry | none (ambiguous) | none (ambiguous) |
| Close to a threshold | — | none (within a 15% margin) |
| Low contrast only | CLAHE, clip 2.0 (contrast < 29.3) | CLAHE clip 1.5, 25% blend (contrast < 25) |
| Blurry only | 3×3 sharpen (sharpness < 0.0141) | unsharp mask, amount 0.25 (sharpness < 0.0100) |
| Otherwise | none | none |

All thresholds were derived from a development split only. V1 lives in
[`adaptive_enhancer.py`](src/preprocessing/adaptive_enhancer.py); the frozen V2
policy lives in [`adaptive_enhancer_v2.py`](src/preprocessing/adaptive_enhancer_v2.py)
and [`configs/adaptive_enhancement_v2_policy.json`](configs/adaptive_enhancement_v2_policy.json).

### Performance of the check-and-enhance path

The quality check and enhancement run on every analysis, so they were
optimized without changing a single output value:

- the noise median is read from an exact integer histogram instead of sorting
  a float64 copy of the image;
- brightness, contrast and sharpness are computed directly on the 8-bit image;
- CLAHE edits only the lightness channel in place instead of splitting and
  re-merging all three channels;
- the pipeline no longer makes redundant full-image copies, and the app reuses
  the enhanced image from `predict()` instead of enhancing a second time.

| Step (historical 21-image benchmark, CPU) | Before | After | Saved |
|---|---:|---:|---:|
| Quality check | 166 ms | 96 ms | 42% |
| Check + V1 enhancement | 311 ms | 211 ms | 32% |
| Check + V2 enhancement | 249 ms | 177 ms | 29% |
| App "Analyze" preprocessing, Standard | 211 ms | 140 ms | 34% |
| App "Analyze" preprocessing, Adaptive V1 | 955 ms | 384 ms | 60% |
| App "Analyze" preprocessing, Adaptive V2 | 703 ms | 275 ms | 61% |

These figures were reported with the optimization PR. The benchmark driver and
raw timing output are not tracked in this repository, so the exact table is not
independently reproducible from a fresh clone and should be treated as
historical evidence, not a submission acceptance criterion. The submission
review independently compared the old and optimized implementations on 28
real images plus 11 deterministic synthetic cases: quality values, V1/V2
decisions, and enhanced-image bytes matched exactly. Detector and classifier
time was not included in that comparison.

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/ojashparajuli/PetVision.git
cd PetVision
```

### 2. Create a virtual environment

<details open>
<summary>Linux / macOS</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary>Windows PowerShell</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run `.venv\Scripts\python.exe` directly or
adjust the current-user execution policy.
</details>

<details>
<summary>Windows Git Bash</summary>

```bash
python -m venv .venv
source .venv/Scripts/activate
```
</details>

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) installs PyTorch, torchvision,
Ultralytics, OpenCV, NumPy, Pillow, Streamlit and pytest. The default PyTorch
wheel is enough for CPU. For an NVIDIA GPU, install the PyTorch build matching
your CUDA driver from the official PyTorch selector, then check:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Python 3.10 or newer is required. Submission verification used Python 3.13.7,
PyTorch 2.11.0+cu128, Ultralytics 8.4.218, and Streamlit 1.67.0. Dependency
versions are not pinned in `requirements.txt`; use the recorded versions when
reproducing this verification, or expect platform-specific differences.

### 4. Add the model checkpoints

Checkpoints are not stored in Git; see [Model setup](#model-setup).

### 5. Run the app

```bash
python -m streamlit run app.py
```

Open the local URL Streamlit prints (usually http://localhost:8501).

---

## Model setup

The checkpoint files are not included in Git and this project does not publish
download URLs for them. Obtain the four project artifacts from the project
team or the course handoff, then place them at the paths below. Do not use
unverified public weights: the reported results depend on these exact files.
The matching `class_names.json` and `model_config.json` files are tracked;
never rename or reorder the class lists.

| Path | Model |
|---|---|
| `models/yolo11n.pt` | YOLO11n cat/dog detector |
| `models/cats/best_model.pth` | Baseline cat ResNet-18 (42 breeds) |
| `models/cats/optimized/best_model.pth` | Optimized A2 cat ResNet-18 (weighted sampler) |
| `models/dogs/best_model.pth` | Dog ResNet-18 (120 breeds) |

All breed models are ResNet-18 with 224×224 RGB input and ImageNet
normalization (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

Verify the files after copying them:

```bash
sha256sum models/yolo11n.pt models/cats/best_model.pth models/cats/optimized/best_model.pth models/dogs/best_model.pth
```

| Checkpoint | Recorded SHA-256 |
|---|---|
| Baseline cat | `1992a87359181d6ed93adadfb19af8c9f52d865451e5edbba32e9293dd44431c` |
| Optimized A2 cat | `e4a15daae21ffb6568726504a719785c061fee18c9f1f6729321b78280fecb4d` |

A mismatch means the checkpoint is not the one the reported results came from.

**Custom locations.** Point the app at other checkpoint files with
environment variables; the named file itself is loaded, and its
`class_names.json` / `model_config.json` must sit in the same folder:

```bash
export PETVISION_DETECTOR_CHECKPOINT=/path/to/yolo11n.pt
export PETVISION_CAT_CHECKPOINT=/path/to/cats/my_cat_model.pth
export PETVISION_DOG_CHECKPOINT=/path/to/dogs/my_dog_model.pth
```

---

## Using the app

| Page | What it does |
|---|---|
| **Home / Analyze** | Upload a photo (JPG, PNG, WEBP) or pick a demo, choose a mode and analyze. Shows every detected animal, its top-3 breeds, the original vs. enhanced input, quality measurements and a JSON download. |
| **Image Quality Lab** | Degrade the last analyzed photo with brightness, contrast, blur and noise sliders, watch the measurements change, then run the real pipeline on the modified image. |
| **How It Works** | Steps through each pipeline stage using your latest result. |
| **Model Performance** | Verified held-out results for the classifiers and the end-to-end pipeline. |
| **About PetVision** | Project background and team. |

**Sidebar options**

- **Inference device:** Auto (CUDA if available), CPU, or GPU.
- **Cat classifier:** Baseline or Optimized A2.
- **Night mode:** dark theme for presentations.

**Modes**

| Mode | Detector input | Classifier input |
|---|---|---|
| Standard | Original image | Original-image crop |
| Adaptive V1 | V1-enhanced image | Original-image crop |
| Adaptive V2 | V2-enhanced image | Original-image crop |

**Grad-CAM:** open *Optional Grad-CAM explanation* under a prediction and
press *Generate heatmap*. It highlights the regions that influenced the top
breed. It is a qualitative aid, not proof that the prediction is correct.

**Unknown-animal rejection:** the checkbox is enabled only when the runtime
matches the frozen benchmark: Standard mode, the baseline cat model and
`cuda:0`. It is disabled on CPU.

Uploaded photos are rotated upright using their EXIF orientation, so portrait
phone pictures are analyzed the right way up.

---

## Using the Python pipeline

```python
from src.petvision_pipeline import PetVisionPipeline

pipeline = PetVisionPipeline(adaptive_enhancement=True, enhancement_policy="v1")
result = pipeline.predict("test_images/guess.jpeg")

for animal in result["detections"]:
    best = animal["breed_predictions"][0]
    print(animal["species"], animal["bbox"], best["breed"], f"{best['confidence_percent']:.1f}%")
```

`predict()` accepts a file path, a PIL image or a BGR NumPy array and returns
the quality measurements, the enhancement applied, every detection with its
top-3 breeds, and the processing time. Useful options:

| Option | Effect |
|---|---|
| `adaptive_enhancement=False` | Standard mode for this call |
| `enhancement_policy="v2"` | Use the V2 policy for this call |
| `measure_quality=False` | Skip diagnostic measurement in Standard mode |
| `return_enhanced_image=True` | Also return the exact image the detector saw (`result["enhanced_image"]`) |

At construction, `classifier_model_paths={"cat": ...}` accepts either a model
folder (loads `best_model.pth`) or a specific `.pth` file. See the
[pipeline guide](docs/petvision_pipeline.md) for every option and failure mode.

---

## Results

All results are held-out evaluations from the completed runs; they are not
live confidence scores.

### Breed classifier only (correct species supplied)

| Cat model | Top-1 | Top-3 | Macro F1 | Weighted F1 | Images |
|---|---:|---:|---:|---:|---:|
| Baseline | 52.43% | 76.06% | 24.47% | 47.91% | 5,260 |
| Optimized A2 (weighted sampler) | **53.31%** | **76.25%** | **30.94%** | **51.79%** | 5,260 |

### End to end (detection → crop → breed)

Arm A gives the classifier the correct species (an upper reference); arms B
and C run the full pipeline. Optimized A2 has not been evaluated end to end.

| Species | Arm | Top-1 | Top-3 | Species accuracy | Missed detections | Images |
|---|---|---:|---:|---:|---:|---:|
| Dog | A · oracle species | 72.85% | 90.38% | — | — | 8,523 |
| Dog | B · Standard | 61.19% | 75.92% | 84.44% | 12.87% | 8,523 |
| Dog | C · Adaptive V1 | 61.07% | 75.83% | 84.32% | 12.96% | 8,523 |
| Cat | A · oracle species | 52.43% | 76.06% | — | — | 5,260 |
| Cat | B · Standard | 48.04% | 70.32% | 91.83% | 3.08% | 5,260 |
| Cat | C · Adaptive V1 | 47.49% | 69.54% | 90.87% | 4.13% | 5,260 |
| Combined | A · oracle species | 65.06% | 84.92% | — | — | 13,783 |
| Combined | B · Standard | 56.17% | 73.79% | 87.26% | 9.13% | 13,783 |
| Combined | C · Adaptive V1 | 55.89% | 73.43% | 86.82% | 9.59% | 13,783 |

**Takeaways**

- Most end-to-end accuracy loss comes from detection: missed animals and
  wrong-species routing.
- On these mostly good-quality datasets, Adaptive V1 rarely triggers
  (about 2% of images) and does not improve breed accuracy. Its benefit is on
  degraded images, as the COCO robustness experiment showed.

Full tables, confidence intervals and latency:
[final evaluation summary](docs/final_evaluation_summary.md).

---

## Testing

```bash
python -m pytest -q
```

Latest result: **483 passed, 5 warnings**. Four warnings are Pillow
deprecations; the fifth is pytest's cache warning caused by this machine's
`.pytest_cache` permissions. None indicates a test failure. Tests use small
synthetic models and fakes, so no checkpoints are required. They cover:

- quality measurement and enhancement decisions;
- the pipeline;
- the classifiers and rejection;
- the evaluation code;
- the app helpers.

---

## Project structure

```text
PetVision/
├── app.py                  # Streamlit application
├── requirements.txt        # Runtime and test dependencies
├── src/
│   ├── petvision_pipeline.py   # Detection → crop → breed pipeline
│   ├── breed_classifier.py     # ResNet-18 breed inference
│   ├── gradcam.py              # Grad-CAM for the live classifier
│   ├── rejection.py            # Unknown-animal abstention rule
│   ├── detection/              # YOLO11n wrapper
│   ├── preprocessing/          # Quality check, V1/V2 enhancement, degradations
│   └── evaluation/             # Metrics, protocols, end-to-end evaluation
├── models/                 # Class lists and configs (checkpoints supplied separately)
├── configs/                # Frozen adaptive enhancement policy
├── docs/                   # Pipeline, evaluation and reproducibility guides
├── experiments/            # Cat optimization, A2 evaluation, Grad-CAM
├── scripts/                # Dataset preparation and evaluation entry points
├── tests/                  # Automated tests
├── test_images/            # Demo photos used by the app
└── artifacts/              # Tracked research metadata and review artifacts
```

---

## Datasets and references

- **Dogs:** Stanford Dogs. Split and provenance records are in [docs/end_to_end_evaluation.md](docs/end_to_end_evaluation.md).
- **Cats:** ma7555/cat-breeds-dataset, with verified content-disjoint split manifests in the same guide.
- **Detector robustness:** COCO-based manifests; see [docs/adaptive_enhancement_evaluation.md](docs/adaptive_enhancement_evaluation.md).
- **Training and optimization:** [experiments/cat_optimization](experiments/cat_optimization).
  The original training notebook is not in this repository; its SHA-256 is preserved in the provenance metadata.

---

## Known limitations

- Checkpoints, large datasets and the training notebook are distributed separately, not through Git. No public download link or model license record exists yet.
- The "Multiple pets", "No pets" and "Poor quality" demo images live under the git-ignored `data/` folder. Without it, those demo cards show no preview and can't be analyzed.
- Optimized A2 improves the classifier alone but has not been evaluated end to end.
- Unknown-animal rejection is small, route-specific and tied to one configuration; it is not a general out-of-distribution guarantee.
- Confidence scores are not calibrated probabilities, and Grad-CAM is qualitative.
- Content-disjoint checks catch exact duplicates only, not near-duplicates or pretraining overlap.
- Streamlit 1.67.0 may warn that `st.components.v1.html`, used for the before/after slider, is deprecated; a future Streamlit release may require replacing it with `st.iframe`.
- Latency depends on hardware, image size and warm-up.

---

## Further documentation

| Guide | Topic |
|---|---|
| [Pipeline guide](docs/petvision_pipeline.md) | Pipeline options, outputs and failure behavior |
| [Model setup](docs/model_setup.md) | Checkpoint bundles and caching |
| [Adaptive enhancement evaluation](docs/adaptive_enhancement_evaluation.md) | V1 derivation and COCO robustness results |
| [Adaptive enhancement V2](docs/adaptive_enhancement_v2_integration.md) | V2 policy, selection and comparison |
| [End-to-end evaluation](docs/end_to_end_evaluation.md) | Protocol, datasets and provenance |
| [Final evaluation summary](docs/final_evaluation_summary.md) | Complete results and bootstrap intervals |
| [Unknown-animal rejection](docs/unknown_rejection_benchmark_20261128.md) | Rejection benchmark and policy |
| [Reproducibility](docs/reproducibility.md) | A2 evaluation provenance and Grad-CAM assets |
| [Grad-CAM](experiments/gradcam/README.md) | Standalone Grad-CAM experiments |

---

## Project team

- Sudin Katuwal
- Ojash Parajuli
- Nojan Devkota
