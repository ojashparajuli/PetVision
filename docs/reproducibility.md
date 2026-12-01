# Reproducibility and evaluation provenance

The saved A2 evaluation was verified from the handoff artifacts; it was not
reproduced by retraining. The selected content-disjoint cat evaluation contains
5,260 images and has fingerprint
`7c63f5cafa8a4c742b3e02caf7fa70b35968d21f9f3bad410b8a8e76e70b74fd`.
`cat_0023517` is excluded. The original train and validation membership files
were preserved unchanged.

The A2 classifier-only, oracle-species results are:

| Metric | Result |
|---|---:|
| Top-1 | 53.31% |
| Top-3 | 76.25% |
| Macro F1 | 30.94% |
| Weighted F1 | 51.79% |

A2 model selection used validation macro F1, selected epoch 3, and did not use
the held-out test set for optimization. These results describe the cat
classifier receiving the correct cat image; they do not measure detector
routing, missed detections, crop localization, or an optimized end-to-end
pipeline.

The handoff split metadata records 5,261 rows in the original test CSV and a
5,260-image content-disjoint selected evaluation. The latter is the authoritative
reported evaluation population; this distinction is retained rather than
silently rewriting the source manifest.

The documentation set includes 18 standalone Grad-CAM images: six optimized
cat, six baseline cat, and six baseline dog examples. Grad-CAM uses the final
ResNet convolutional block and the actual selected class. It is explanatory
visualization, not proof of correctness.
