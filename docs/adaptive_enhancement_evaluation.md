# Adaptive Image Enhancement: YOLO Detection Evaluation

**Question:** does the rule-based `AdaptiveEnhancer` (no enhancement / CLAHE /
sharpening) improve YOLO11n cat and dog detection compared with no enhancement,
and how does it compare with applying the known degradation-specific
enhancement?

**Short answer:** it helps where contrast is low, gives a smaller
mAP50 gain for mild blur and haze, and is otherwise neutral. Its main
practical advantage is that it avoids the large losses caused by enhancing
noisy or low-light images. On clean original images it changed 2 of 158
images, with a small mAP cost. It adds about 7–10 ms of CPU time per image.

---

## 1. Methodology

### 1.1 Policy (frozen)

Thresholds were derived on the development split
(`scripts/derive_enhancement_policy.py`) and **not changed** for this
evaluation. `scripts/evaluate_adaptive_enhancement.py` refuses to run if
`EnhancementThresholds()` differs from
`runs/adaptive_enhancement/selected_policy.json`.

| Threshold | Value |
|---|---|
| `dark_brightness` | 61.4 |
| `low_contrast` | 29.3 |
| `blur_sharpness` (Laplacian variance / contrast²) | 0.0141 |
| `max_relative_noise` | disabled (`None`) |
| `min_contrast` (safety floor) | 5.0 |

### 1.2 Evaluation sets (reported separately, never pooled)

| Set | Images | Cat / dog boxes | Independence |
|---|---|---|---|
| **Internal validation** | 58 COCO val2017 images (validation part of the stratified 70/30 policy split, seed 42) | 63 boxes in total | **Not independent.** This data was explored while designing the quality measurements and thresholds. |
| **External** | 100 COCO val2017 images: 40 cat-only, 40 dog-only, 20 negative | 46 / 58 | Independent of policy development: no image ID overlaps with the 192 development images (checked in code and in tests). **Not independent of the model:** COCO val2017 is the benchmark the pretrained YOLO11n was evaluated on, though not trained on. |

No mixed cat-and-dog images remained in val2017 (all 12 were already in the
development set), and train2017 was excluded because YOLO11n was trained on it.

### 1.3 Conditions

Parameters were fixed before any evaluation was run.

| Group | Condition | Degradation(s), in order | Sets |
|---|---|---|---|
| — | original | none | both |
| strong | dark | brightness × 0.25 | both |
| strong | low_contrast | α 0.4, β 60 | both |
| strong | noisy | Gaussian σ 25 | both |
| strong | blurred | Gaussian 21×21 | both |
| mild | mild_dark | brightness × 0.5 | external |
| mild | mild_low_contrast | α 0.7, β 35 | external |
| mild | mild_noisy | σ 10 | external |
| mild | mild_blurred | 7×7 | external |
| combined | low_light | brightness × 0.4, then σ 10 | external |
| combined | hazy | α 0.6, β 45, then 9×9 blur | external |
| combined | motion_noise | 9×9 blur, then σ 10 | external |

The strong conditions use the robustness experiment's parameters. On the
internal set, all 232 degraded images are pixel-identical to
`data/coco_variants`. Noise uses a fixed per-image seed.

### 1.4 Arms

* **none:** the degraded image as-is.
* **adaptive:** `AdaptiveEnhancer().process(image)` with the frozen thresholds.
* **reference:** the known enhancement for the applied degradation: dark →
  gamma 2.5, low contrast → CLAHE, noise → denoise, blur → sharpen. Combined
  conditions apply them in reverse order of degradation; for example, hazy is
  sharpened, then CLAHE is applied. For `original`, the reference is no
  enhancement.

### 1.5 Metrics

* YOLO settings are identical to `scripts/evaluate_coco_robustness.py`:
  `models/yolo11n.pt`, classes [15, 16], imgsz 640, batch 16, conf 0.001, NMS IoU
  0.7, workers 0, GPU (RTX 4060). The only difference is `plots=False`, which
  does not affect metrics.
* Precision, recall and F1 are taken at Ultralytics' F1-optimal confidence.
  mAP50 and mAP50-95 come from Ultralytics.
* **95% confidence intervals:** paired bootstrap, 1,000 resamples of images
  with replacement, using the same resample for both arms. mAP is recomputed
  from Ultralytics' own per-image matching statistics, which reproduce
  Ultralytics' mAP exactly for all 49 YOLO validations (the script checks
  this). `results.csv` has 51 arm rows because the two `original` reference
  rows reuse the corresponding no-enhancement results.
  Precision, recall and F1 differences are point estimates without intervals.
* **Per-image effects:** for every image the adaptive policy changed, detection
  was run with `YOLODetector` at its deployment confidence (0.25), and matches
  were counted with greedy matching, IoU ≥ 0.5 and the same class. An image is
  *improved* or *harmed* if false positives plus false negatives went down or up.
* **Timing:**
  * Adaptive time is measured per image on the CPU around
    `AdaptiveEnhancer.process()`, including measuring, deciding, enhancing and
    copying.
  * YOLO time is Ultralytics' preprocess + inference + postprocess, measured on
    the GPU and averaged over batches of 16.
  * Neither includes image decoding or file input/output.

---

## 2. Results

In the tables, Δ means "arm minus none". A change is reliable only when its
95% interval excludes 0. "Enhanced" is the number of images the adaptive
policy changed.

### 2.1 Internal validation (58 images, not independent)

| Condition | none mAP50-95 | adaptive | reference | Enhanced | Adaptive Δ mAP50 [95% CI] | Adaptive Δ mAP50-95 [95% CI] | Reference Δ mAP50-95 [95% CI] |
|---|---|---|---|---|---|---|---|
| original | 0.640 | 0.638 | 0.640 | 1/58 | −0.000 [−0.001, +0.000] | −0.001 [−0.005, +0.000] | 0 |
| dark | 0.625 | 0.625 | 0.598 | 0/58 | 0 | 0 | −0.027 [−0.061, +0.016] |
| low_contrast | 0.589 | 0.621 | 0.629 | 48/58 | **+0.046 [+0.016, +0.081]** | +0.032 [−0.008, +0.067] | +0.040 [−0.004, +0.075] |
| noisy | 0.508 | 0.508 | 0.451 | 0/58 | 0 | 0 | −0.057 [−0.130, +0.029] |
| blurred | 0.453 | 0.460 | 0.462 | 54/58 | +0.010 [−0.010, +0.031] | +0.007 [−0.012, +0.034] | +0.009 [−0.012, +0.037] |

| Condition | none P / R / F1 | adaptive P / R / F1 | reference P / R / F1 |
|---|---|---|---|
| original | 0.871 / 0.703 / 0.775 | 0.871 / 0.703 / 0.775 | 0.871 / 0.703 / 0.775 |
| dark | 0.795 / 0.728 / 0.759 | 0.795 / 0.728 / 0.759 | 0.802 / 0.713 / 0.754 |
| low_contrast | 0.823 / 0.654 / 0.728 | 0.845 / 0.703 / 0.766 | 0.837 / 0.686 / 0.753 |
| noisy | 0.848 / 0.555 / 0.669 | 0.848 / 0.555 / 0.669 | 0.848 / 0.523 / 0.646 |
| blurred | 0.628 / 0.619 / 0.623 | 0.598 / 0.624 / 0.611 | 0.598 / 0.624 / 0.611 |

### 2.2 External subset (100 images, independent of policy development)

| Condition | none mAP50-95 | adaptive | reference | Enhanced | Adaptive Δ mAP50 [95% CI] | Adaptive Δ mAP50-95 [95% CI] | Reference Δ mAP50-95 [95% CI] |
|---|---|---|---|---|---|---|---|
| original | 0.665 | 0.663 | 0.665 | 1/100 | −0.002 [−0.007, +0.000] | −0.002 [−0.009, +0.000] | 0 |
| dark | 0.605 | 0.605 | 0.607 | 0/100 | 0 | 0 | +0.002 [−0.039, +0.049] |
| low_contrast | 0.592 | 0.630 | 0.641 | 82/100 | **+0.034 [+0.006, +0.066]** | **+0.038 [+0.001, +0.077]** | **+0.049 [+0.009, +0.090]** |
| noisy | 0.464 | 0.464 | 0.423 | 0/100 | 0 | 0 | −0.041 [−0.092, +0.014] |
| blurred | 0.457 | 0.465 | 0.469 | 91/100 | +0.001 [−0.011, +0.013] | +0.009 [−0.002, +0.022] | **+0.013 [+0.001, +0.027]** |
| mild_dark | 0.654 | 0.663 | 0.621 | 13/100 | **+0.011 [+0.001, +0.027]** | +0.009 [−0.003, +0.022] | −0.033 [−0.069, +0.001] |
| mild_low_contrast | 0.650 | 0.645 | 0.671 | 7/100 | −0.003 [−0.009, +0.003] | −0.005 [−0.014, +0.001] | +0.021 [−0.018, +0.059] |
| mild_noisy | 0.588 | 0.588 | 0.554 | 1/100 | −0.001 [−0.004, +0.003] | −0.001 [−0.005, +0.001] | −0.034 [−0.082, +0.013] |
| mild_blurred | 0.643 | 0.650 | 0.660 | 85/100 | **+0.028 [+0.011, +0.045]** | +0.007 [−0.017, +0.031] | +0.016 [−0.010, +0.042] |
| low_light | 0.489 | 0.485 | 0.361 | 4/100 | −0.001 [−0.002, −0.000] | −0.004 [−0.013, +0.000] | **−0.128 [−0.184, −0.065]** |
| hazy | 0.593 | 0.602 | 0.665 | 82/100 | **+0.021 [+0.007, +0.035]** | +0.009 [−0.007, +0.024] | **+0.072 [+0.029, +0.108]** |
| motion_noise | 0.478 | 0.478 | 0.389 | 2/100 | +0.003 [−0.000, +0.007] | −0.000 [−0.005, +0.004] | **−0.089 [−0.150, −0.028]** |

| Condition | none P / R / F1 | adaptive P / R / F1 | reference P / R / F1 |
|---|---|---|---|
| original | 0.809 / 0.789 / 0.794 | 0.806 / 0.778 / 0.788 | 0.809 / 0.789 / 0.794 |
| dark | 0.868 / 0.648 / 0.737 | 0.868 / 0.648 / 0.737 | 0.890 / 0.675 / 0.763 |
| low_contrast | 0.814 / 0.707 / 0.752 | 0.795 / 0.795 / 0.789 | 0.786 / 0.786 / 0.780 |
| noisy | 0.808 / 0.509 / 0.615 | 0.808 / 0.509 / 0.615 | 0.570 / 0.548 / 0.557 |
| blurred | 0.752 / 0.504 / 0.603 | 0.767 / 0.496 / 0.601 | 0.791 / 0.496 / 0.609 |
| mild_dark | 0.878 / 0.716 / 0.784 | 0.824 / 0.774 / 0.797 | 0.844 / 0.700 / 0.762 |
| mild_low_contrast | 0.823 / 0.769 / 0.786 | 0.823 / 0.767 / 0.789 | 0.868 / 0.775 / 0.813 |
| mild_noisy | 0.731 / 0.694 / 0.705 | 0.731 / 0.694 / 0.705 | 0.706 / 0.628 / 0.650 |
| mild_blurred | 0.887 / 0.671 / 0.756 | 0.899 / 0.655 / 0.752 | 0.909 / 0.665 / 0.762 |
| low_light | 0.639 / 0.626 / 0.623 | 0.634 / 0.626 / 0.620 | 0.668 / 0.444 / 0.534 |
| hazy | 0.882 / 0.643 / 0.736 | 0.885 / 0.656 / 0.744 | 0.893 / 0.643 / 0.743 |
| motion_noise | 0.723 / 0.562 / 0.628 | 0.715 / 0.565 / 0.626 | 0.613 / 0.447 / 0.517 |

### 2.3 Per-image effects at deployment confidence (0.25)

These cover only images the adaptive policy changed: 471 in total (164 CLAHE,
307 sharpening).

| Set | Condition | Action | Improved | Harmed | Unchanged |
|---|---|---|---|---|---|
| internal | original | CLAHE | 0 | 0 | 1 |
| internal | low_contrast | CLAHE | 6 | 1 | 41 |
| internal | blurred | sharpen | 3 | 2 | 49 |
| external | original | CLAHE | 0 | 0 | 1 |
| external | low_contrast | CLAHE | 7 | 3 | 72 |
| external | blurred | sharpen | **1** | **5** | 85 |
| external | mild_dark | CLAHE | 1 | 0 | 12 |
| external | mild_low_contrast | CLAHE | 1 | 0 | 6 |
| external | mild_noisy | CLAHE | 0 | 1 | 0 |
| external | mild_blurred | sharpen / CLAHE | 5 / 0 | 2 / 0 | 77 / 1 |
| external | low_light | CLAHE | 0 | 0 | 4 |
| external | hazy | sharpen / CLAHE | 7 / 0 | 1 / 0 | 70 / 4 |
| external | motion_noise | CLAHE | 0 | 0 | 2 |
| **Total** | | | **31** | **15** | **425** |

---

## 3. Improvements

* **CLAHE on low contrast is the clearest gain.** On the external set it gives
  +0.034 mAP50 and +0.038 mAP50-95, both reliable, and about 75–78% of the
  reference CLAHE gain. Recall rises from 0.707 to 0.795. On the internal set,
  mAP50 rises by +0.046, also reliable.
* **Mild blur and haze improve mAP50 reliably** (+0.028 and +0.021), but their
  mAP50-95 changes are not reliable.
* **Leaving dark and noisy images alone was right.** The reference enhancements
  on these conditions were never reliably positive. They were often harmful:
  reliably so for low light (−0.128 mAP50-95) and motion noise (−0.089), and
  for mild noise at mAP50 (−0.054). The adaptive policy stayed within 0.004
  mAP50-95 of no enhancement on all of these.
* **CLAHE also fired on 13 mildly dark images** (brightness above the dark
  gate, contrast below the threshold) and gave +0.011 mAP50. This pairing was
  never evaluated during development, so treat it as an observation, not a
  validated rule.

## 4. Failures and harms

* **Original images:** the policy changed 1 of 58 internal and 1 of 100
  external originals (CLAHE in both cases). mAP50-95 fell by 0.001 and 0.002;
  the interval's upper bound is 0 because only one image differs. At confidence
  0.25 both images gave identical detections (0 harmed), so the loss is in
  low-confidence ranking or box tightness.
* **Sharpening strongly blurred external images:** mAP50-95 +0.009 (not
  reliable), but at deployment confidence 5 images were harmed and 1 improved.
  Precision rose and recall fell slightly.
* **Missed opportunities:**
  * Mild low contrast: only 7% got CLAHE (contrast mostly above 29.3), while the
    reference gained +0.021 (not reliable).
  * Haze: the policy picks a single enhancement (sharpening on 78 images),
    giving +0.009 mAP50-95 against the reference's +0.072 from sharpening plus
    CLAHE.
* **Low light:** CLAHE on 4 images produced a very small mAP50 loss (−0.001).
  Its interval's upper endpoint was saved as negative zero after rounding to
  four decimals, so the saved CSV cannot establish that the interval strictly
  excludes zero.
* **Mild noise:** the one CLAHE'd image was harmed at confidence 0.25.

## 5. Processing overhead

| Step | Median per image | 95th percentile |
|---|---|---|
| Adaptive, no enhancement (measure + decide + copy) | 7.3 ms | 12.3 ms |
| Adaptive, sharpen | 7.3 ms | 11.9 ms |
| Adaptive, CLAHE | 10.1 ms | 14.1 ms |
| YOLO preprocess + inference + postprocess (GPU, averaged over batch 16) | 5.5 ms (range 3.7–9.9 across runs) | — |
| Reference with denoising (noise conditions) | 716–791 ms | — |

The adaptive step runs on the CPU, one image at a time. Quality measurement
dominates its cost. Its 7–10 ms median is greater than the 5.5 ms median of
the measured batched YOLO stages, but it is about 100 times cheaper than
denoising.

## 6. Limitations

* **Small samples:** 58 and 100 images give wide intervals. With 34
  comparisons, one or two "reliable" results may be chance.
* **The internal set is not independent.**
* **The external set comes from COCO val2017.** It is independent of policy
  development but part of the model's standard benchmark, and it contains no
  mixed cat-and-dog images.
* **Synthetic degradations.** I chose the mild and combined parameters; real
  lighting, motion and sensor degradations differ.
* **The combined reference is an assumption.** Chaining the known enhancements
  in reverse order may not be the best possible reference.
* **Per-image counts are a different view from mAP.** They use one confidence
  threshold and greedy matching.
* **Timing is hardware-specific** (CPU for the adaptive step, GPU batched for
  YOLO). Image decoding is excluded.
* **Uncertainty is missing for some measures.** Precision, recall and F1
  differences have no confidence intervals.

## 7. Generated images and the paths in `decisions.csv`

To limit disk use (about 2.3 GB was free), the script builds one condition at
a time under `data/adaptive_evaluation/<set>/<condition>/<arm>/`, evaluates it,
and then **deletes those images**. As a result, the `none_image` and
`adaptive_image` columns in `runs/adaptive_evaluation/decisions.csv` **point to
files that no longer exist** after a normal run. `summary.json` records
`"images_kept": false`.

Every image is deterministic (fixed seeds, frozen thresholds, unchanged source
images), so the same files can be regenerated at the same paths with
`--keep-images` (about 2 GB).

In every arm, each image has the same dimensions and label file as its source,
so bounding boxes and crops line up between original/degraded and enhanced
images. This was checked for all 1,490 image sets during the run.

## 8. Reproducing

From the repository root, with the virtual environment active:

```bash
# 1. Development data and earlier steps (only if not already present)
python -m scripts.prepare_coco_dataset
python -m scripts.download_coco_images
python -m scripts.convert_coco_labels
python -m scripts.configure_coco_dataset
python -m scripts.generate_coco_variants
python -m scripts.analyze_image_quality
python -m scripts.derive_enhancement_policy   # writes the frozen thresholds

# 2. External subset (network access to the Hugging Face Hub)
python -m scripts.prepare_external_coco_subset

# 3. Evaluation (about 45 minutes on an RTX 4060, mostly CPU denoising)
python -m scripts.evaluate_adaptive_enhancement

# 4. Tests
python -m pytest
```

Run the evaluation command once. Use `--keep-images` on that command if the
temporary images are needed (about 2 GB of additional disk space). Skip steps
1 and 2 when their datasets and policy records already exist;
`generate_coco_variants` refuses to replace an existing output directory
without `--overwrite`. The evaluation aborts if the thresholds no longer
match `selected_policy.json`.

**Outputs:**
* `runs/adaptive_evaluation/` contains `results.csv`, `comparison.csv`,
  `decisions.csv`, `action_distribution.csv`, `image_effects.csv`,
  `summary.json`, `map_by_condition.png`, `delta_map.png` and `actions.png`.
* `data/coco_external/` contains the external subset.

Both are ignored by Git.
