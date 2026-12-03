# Model setup

Keep model weights outside ordinary Git tracking. The application expects:

| Bundle | Files |
|---|---|
| Detector | `models/yolo11n.pt` |
| Baseline cat | `models/cats/best_model.pth`, `class_names.json`, `model_config.json` |
| Optimized A2 cat | `models/cats/optimized/best_model.pth`, `class_names.json`, `model_config.json` |
| Dog | `models/dogs/best_model.pth`, `class_names.json`, `model_config.json` |

All breed bundles are ResNet-18 models with 224×224 RGB input, ImageNet mean
`[0.485, 0.456, 0.406]`, and standard deviation `[0.229, 0.224, 0.225]`.
The ordered `class_names.json` file is authoritative for output indices and
must not be reordered.

The verified baseline cat checkpoint SHA-256 is
`1992a87359181d6ed93adadfb19af8c9f52d865451e5edbba32e9293dd44431c`.
The verified A2 checkpoint SHA-256 is
`e4a15daae21ffb6568726504a719785c061fee18c9f1f6729321b78280fecb4d`.

The checkpoint files are distributed separately through the project team or
course handoff; this repository does not provide public download URLs. The
Streamlit cache key includes detector and breed checkpoint paths, mode,
rejection setting, and device. Switching baseline/A2 or CPU/CUDA therefore
constructs a compatible pipeline instead of reusing a stale model.
