# Optimized Cat Classifier Evaluation

This experiment evaluates the selected A2 checkpoint
using the classifier-only Arm A protocol.

## Required artifacts

Place the privately shared baseline, checkpoints,
and manifests folders beside the evaluation script.

The evaluation uses 5,260 content-disjoint test images.

## Results

- Top-1 accuracy: 53.31%
- Top-3 accuracy: 76.25%
- Macro F1: 30.94%
- Weighted F1: 51.79%

## Reproduction

Run from the repository root with PYTHONPATH set to ".".
The dataset paths in the manifest must match the local
environment. Regenerate the manifest when relocating it.

Move the existing A2_final_evaluation output directory
before rerunning the evaluation.

Model weights and individual predictions are shared
privately.

These results measure classifier-only performance,
not the complete end-to-end pipeline.
