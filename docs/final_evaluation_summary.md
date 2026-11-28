# Final dog and cat end-to-end evaluation

This report is generated from the completed run artifacts; it does not rerun inference or alter datasets.

## Completion audit

| Run | Images | Prediction rows | Rows/image | Execution errors | Status |
|---|---:|---:|---:|---:|---|
| Dog | 8,523 | 25,569 | 3 | 0 | `complete` |
| Cat | 5,260 | 15,780 | 3 | 0 | `complete` |

## Accuracy, species detection, F1, and latency

Percentages are image-level; latency is warmed batch-one milliseconds. A has oracle species, so species and missed-detection fields are not applicable.

### Dog

| Arm | Top-1 | Top-3 | Macro F1 | Weighted F1 | Species acc. | Missed detections | Conditional Top-1 | Conditional Top-3 | Mean / median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 72.85% | 90.38% | 71.92% | 72.87% | — | — | — | — | 5.83 / 5.55 / 8.06 |
| B | 61.19% | 75.92% | 64.97% | 66.02% | 84.44% | 12.87% | 72.46% | 89.91% | 21.13 / 20.62 / 28.83 |
| C | 61.07% | 75.83% | 64.88% | 65.93% | 84.32% | 12.96% | 72.42% | 89.93% | 26.17 / 25.88 / 35.24 |
### Cat

| Arm | Top-1 | Top-3 | Macro F1 | Weighted F1 | Species acc. | Missed detections | Conditional Top-1 | Conditional Top-3 | Mean / median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 52.43% | 76.06% | 24.47% | 47.91% | — | — | — | — | 7.29 / 6.69 / 10.05 |
| B | 48.04% | 70.32% | 22.95% | 45.97% | 91.83% | 3.08% | 52.32% | 76.58% | 27.80 / 26.71 / 37.06 |
| C | 47.49% | 69.54% | 22.71% | 45.67% | 90.87% | 4.13% | 52.26% | 76.53% | 30.34 / 29.24 / 40.12 |

### Pooled dog + cat

| Arm | Top-1 | Top-3 | Macro F1 | Weighted F1 | Species acc. | Missed detections | Conditional Top-1 | Conditional Top-3 | Mean / median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 65.06% | 84.92% | 59.61% | 63.35% | — | — | — | — | 6.38 / 5.99 / 9.15 |
| B | 56.17% | 73.79% | 53.19% | 57.36% | 87.26% | 9.13% | 64.37% | 84.56% | 23.68 / 23.11 / 33.36 |
| C | 55.89% | 73.43% | 53.07% | 57.19% | 86.82% | 9.59% | 64.37% | 84.57% | 27.76 / 27.18 / 37.54 |

## Paired bootstrap confidence intervals

Fixed seed 42, 2,000 stratified image-level resamples; delta is other arm minus base arm. The table below is pooled across dog and cat; per-species intervals remain in each run's `paired_comparisons.csv`.

| Comparison | Metric | Delta | 95% CI |
|---|---|---:|---:|
| B−A | Top-1 | -8.89 pp | [-9.69, -8.14] pp |
| B−A | Top-3 | -11.13 pp | [-11.83, -10.46] pp |
| C−A | Top-1 | -9.17 pp | [-9.95, -8.43] pp |
| C−A | Top-3 | -11.49 pp | [-12.21, -10.78] pp |
| C−B | Top-1 | -0.28 pp | [-0.39, -0.18] pp |
| C−B | Top-3 | -0.36 pp | [-0.48, -0.25] pp |

## Failure breakdown and adaptive enhancement

### Dog

- B: classified 7,197; wrong species 229; no detection 1,097; execution-error rows 0.
- C: classified 7,187; wrong species 231; no detection 1,105; execution-error rows 0.
- Adaptive actions: {'none': 8402, 'clahe': 108, 'sharpen': 13}.
- B→C status transitions: {('classified', 'classified'): 7184, ('no_detection', 'classified'): 3, ('no_detection', 'no_detection'): 1093, ('wrong_species', 'wrong_species'): 228, ('classified', 'no_detection'): 11, ('classified', 'wrong_species'): 2, ('no_detection', 'wrong_species'): 1, ('wrong_species', 'no_detection'): 1}.
- Adaptive top-1 change: -0.12 pp; top-3 change: -0.09 pp.
- Paired B→C outcomes: Top-1 4 gains / 14 losses / 8505 ties; Top-3 5 gains / 13 losses / 8505 ties.
### Cat

- B: classified 4,830; wrong species 268; no detection 162; execution-error rows 0.
- C: classified 4,780; wrong species 263; no detection 217; execution-error rows 0.
- Adaptive actions: {'none': 5111, 'clahe': 45, 'sharpen': 104}.
- B→C status transitions: {('classified', 'classified'): 4778, ('wrong_species', 'wrong_species'): 261, ('no_detection', 'no_detection'): 161, ('classified', 'no_detection'): 50, ('wrong_species', 'no_detection'): 6, ('classified', 'wrong_species'): 2, ('wrong_species', 'classified'): 1, ('no_detection', 'classified'): 1}.
- Adaptive top-1 change: -0.55 pp; top-3 change: -0.78 pp.
- Paired B→C outcomes: Top-1 3 gains / 32 losses / 5225 ties; Top-3 2 gains / 43 losses / 5215 ties.

## Comparison graphs

- [Pooled accuracy/F1/latency comparison](final_evaluation/pooled_comparison.png)
- [Pooled paired accuracy deltas](final_evaluation/pooled_bootstrap.png)
- The source runs also contain per-species graphs: `comparison_dog.png`, `comparison_cat.png`, and `paired_accuracy_deltas.png`.

## Key findings

- Oracle species is the strongest reference arm; standard YOLO introduces species-routing and missed-detection errors.
- Adaptive enhancement does not improve final breed accuracy on either completed run and adds latency; the pooled paired intervals quantify this result.
- The cat run has a higher species accuracy but lower conditional breed accuracy than the dog run, so its primary weakness is breed discrimination rather than routing.

## Warnings and limitations

- No JPEG warning text or warning records are persisted in either completed run artifact; all prediction rows have empty execution-error fields. Therefore no warning count can be independently reconstructed from the run files. Any nonfatal decoder message seen only in a console/log outside these artifacts should be treated as observational, not a scored execution failure.
- The cat audit records one historical 1×1 training image as `historical_quality`; it is outside the 5,260 evaluated test images. One test image is excluded by the cat content-disjoint protocol, leaving 5,260 eligible images.
- Content-disjoint checks exclude exact file/pixel overlap only; they do not prove independence from near-duplicates or upstream pretraining. Model authority and checkpoint training coverage are owner attestations.
- Single-image breed labels do not score extra detections as detection false positives, and closed-set softmax scores are uncalibrated. These results are held-out benchmark results, not unknown-animal rejection performance.
