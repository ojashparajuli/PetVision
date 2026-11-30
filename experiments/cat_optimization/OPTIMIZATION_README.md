# PetVision — Classifier Optimization and Explainability

## Objective
Improve cat breed classification under class imbalance
while preserving the original classifier architecture.

## Models
- Architecture: ResNet18
- Cat breeds: 42
- Dog breeds: 120
- Input size: 224 x 224
- Original dog classifier remains unchanged.

## Experiments
- A0: Control fine-tuning
- A1: Weighted cross-entropy loss
- A2: Weighted random sampling
- A4: Weight decay and learning-rate scheduling

A2 was selected using validation macro F1.
A1 and A2 achieved nearly identical validation macro F1.

## Final Cat Test Results

Metric              Baseline    Optimized
Top-1 Accuracy      52.43%      53.31%
Top-3 Accuracy      76.06%      76.25%
Macro F1            24.47%      30.94%
Weighted F1         47.91%      51.79%

Test images: 5260
Macro F1 improvement: 6.47 percentage points.

The test set was not used for optimization or model selection.

## Selected Checkpoint
checkpoints/cat_optimized_best.pth

SHA-256:
e4a15daae21ffb6568726504a719785c061fee18c9f1f6729321b78280fecb4d

Use the original cat class_names.json and model_config.json.

## Grad-CAM
Implemented using the final ResNet18 residual block.

Generated 18 visualizations:
- 6 optimized cat examples
- 6 baseline cat examples
- 6 baseline dog examples

Each visualization includes the original image,
heatmap, overlay, true breed and predicted breed.

## Results
- results/experiment_summary.csv
- results/A2_final_evaluation/
- results/gradcam/
- results/gradcam_baseline_cats/
- results/gradcam_dogs/

## Reproduction
Training scripts:
- train_control.py
- train_optimized.py
- train_sampler.py
- train_regularization.py

Evaluation:
- prepare_optimized_provenance.py
- evaluate_optimized.py

Explainability:
- gradcam.py
- generate_gradcam.py
- generate_baseline_gradcam.py
- generate_dog_gradcam.py

Use feature/final-integration as the integration base.
Dataset paths must be adjusted for the local environment.
Preserve the original split membership and class ordering.

## Limitations
- Experiments used a single random seed.
- Additional augmentation experiments were deferred.
- Statistical significance has not been established.
- Confidence scores are not calibrated probabilities.
- Grad-CAM provides qualitative explanations.
- Grad-CAM is not yet integrated into the website.
- Optimized end-to-end pipeline performance is not evaluated.
- Updated checkpoint provenance requires integration review.

## Integration
Preserve the original baseline checkpoints.
Share model weights separately from GitHub.
Verify checkpoint hashes before deployment.

## Reproducing the Training Experiments

Place the privately shared baseline and manifests folders
inside experiments/cat_optimization/.

The baseline folder must contain the original checkpoint,
class_names.json, and model_config.json.

Use the original train, validation, and test split CSV files
from the handoff package.

Download version 2 of the Kaggle cat breeds dataset and
adjust DATA_DIR in the training scripts if necessary.

Model checkpoints are shared separately and are not
committed to GitHub.
