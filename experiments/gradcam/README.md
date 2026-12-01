# Grad-CAM Explainability

Grad-CAM visualizations for the PetVision ResNet-18
breed classifiers using the final convolutional block.

## Results

- 6 optimized cat classifier examples
- 6 baseline cat classifier examples
- 6 baseline dog classifier examples

Each group includes three correct and three incorrect
predictions.

Each visualization contains the original image,
heatmap, overlay, true breed, predicted breed,
and prediction confidence.

Grad-CAM highlights influential image regions but
does not establish causal explanations.

## Reproduction

The generation scripts require the original datasets,
checkpoints, manifests, and evaluation predictions.

These artifacts are shared privately. Local paths
must be adjusted for the target environment.

The live Streamlit app also exposes optional Grad-CAM from each detected
animal's detail panel. It uses the selected baseline/A2 cat or baseline dog
classifier, the selected animal crop, and the top predicted class. The
standalone images are preserved under `docs/gradcam_assets/`.
