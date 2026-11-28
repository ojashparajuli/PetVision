# PetVision end-to-end evaluation

This framework compares the existing models without retraining or changing the
adaptive policy. A completed held-out evaluation requires authoritative split
membership and image content verification. There is no random-split fallback.

## Protocol

| Arm | Input and routing | Species information |
|---|---|---|
| A: oracle-species baseline | Full RGB image to its species classifier | Ground-truth species is supplied |
| B: standard YOLO | Original image to YOLO, original-image crops to predicted-species classifiers | Predicted by YOLO |
| C: adaptive YOLO | Frozen enhancement to YOLO, original-image crops to predicted-species classifiers | Predicted by YOLO |

A has access to information B and C do not. It is a classification baseline,
not a complete detection pipeline. All arms use identical test IDs and the same
decoded image pixels. No true species/breed is used to select detections in B/C.

The primary image prediction is the valid pet detection with greatest detector
confidence. Ties use greatest box area, then lexicographically smallest xyxy
coordinates, then species. Exact duplicates with these same fields are equivalent
for deterministic inference. All detections and their breed predictions remain
in the audit. Top-three guesses from different detections are never pooled.
The existing pipeline classifies every detection; measured latency includes that
work even though only one detection is used for image-level scoring.

**Image-level breed labels do not establish whether the selected box covers the
labeled animal.** A same-species distractor can be selected. This protocol does
not claim object-localization recall, precision, or mAP. Ground-truth boxes and
an independently defined matching protocol would be needed for that analysis.

The policy is frozen at brightness 61.4, contrast 29.3, normalized sharpness
0.0141, contrast floor 5.0, relative-noise gate disabled. Evaluation refuses a
different default policy. C performs quality measurement and enhancement inside
the timed pipeline. B skips the unnecessary quality measurement; normal
application calls keep their previous behavior.

Default YOLO settings: COCO classes 15/16, confidence 0.25, image size 640,
NMS IoU 0.7, max detections 300, FP32, no test-time augmentation, class-aware
NMS. Thresholds must be chosen before test evaluation, never optimized on test
results. All three models load locally; the runner refuses a missing YOLO file
instead of allowing an automatic download.

## Metrics and failure semantics

Each verified test image contributes exactly once to each arm. Scores are saved
as fractions; classifier confidence is a softmax percentage, not a calibrated
probability of correctness.

- **Overall top-1 / top-3:** correct species and true breed among the first
  one/three labels, divided by all test images. Misses, wrong species, and
  classification failures have zero correctness.
- **Species accuracy:** selected predicted species equals true species,
  divided by all images. A miss is incorrect. A receives JSON `null` / blank CSV
  because species is supplied.
- **No-detection rate:** no valid pet detection, divided by all images. This
  does not detect a box covering the wrong object. A receives `null` / blank CSV.
- **Precision, recall, F1:** top-1 breed predictions, reported as macro and
  support-weighted averages. Macro averages use all configured classes of the
  evaluated species, including zero-support classes (zero division gives 0).
  Combined metrics include only species represented in the test manifest.
- **Conditional top-1 / top-3:** correct breed among images whose selected
  detection has the correct species. The denominator is saved explicitly;
  classification failures stay in that denominator. Empty denominators and A's
  detection-conditional values are `null`. These are secondary diagnostics,
  never replacements for overall accuracy.
- **Per-breed:** support, precision, recall, F1, top-1, top-3, no-detection and
  classification-failure counts. Accuracy for zero-support breeds is `null`.
- **Confusion counts:** sparse `(true_label, predicted_label, count)` rows;
  labels are always `species::breed`. Failure columns are `__no_detection__`
  and `__classification_failure__`. They contribute false negatives to the true
  breeds but are not extra breeds in macro averages.
- **Latency:** mean, median, and p95 milliseconds using NumPy's percentile
  calculation. See timing below.

Dog and cat metrics group by **true species**. The combined report uses qualified
labels, so identical spelling across species can never count as a correct breed.
If only one species dataset is supplied, the other species summary has `n=0`
and unavailable aggregate metrics; the combined summary covers the supplied set.

Ordinary prediction failures (no detection, wrong species, wrong breed) do not
abort a run. Exceptions, malformed outputs, missing model files, and classifier
inference errors are **execution errors**. Their prediction rows have failed
breed correctness and remain in `predictions.jsonl`; any such error, including
one on a nonselected detection, makes the experiment invalid. The runner stops
after recording the current image's arms, exits nonzero, and does not publish
successful aggregate metrics. It never drops failed images and reports accuracy
on the survivors.

`status.json` is the authoritative completion marker. Consumers must require
`status == "complete"` before using full-run results. Pilots use
`status == "pilot_complete"` and must never be presented as full benchmarks. Interrupted runs can remain
`running`; failed preflight/inference/reporting runs are `failed`. Partial
artifacts from a failed reporting stage must not be treated as a completed run.

## Timing and reproducibility

Models are eagerly loaded once for the run; application classifiers still load
as before outside this evaluator. Model loading and warmup have separate times.
Warmup uses deterministic synthetic pixels and explicitly exercises both breed
models, even if YOLO detects nothing. Default: three warmup iterations.
Additionally, every image receives one unmeasured pass through each arm before
any measured pass. This warms the actual input shape, crop processing and
enhancement path, avoiding square-only warmup giving B a cold-start penalty.
The sum of these passes is recorded as `image_warmup_total_ms` on each measured
row (count it once per image). This adds roughly another inference pass to run
cost; it is excluded from primary latency. Warmup execution errors invalidate
the run and are recorded with `phase: "image_warmup"`.

Primary latency starts with a decoded BGR image in memory and ends with its
audited prediction. It includes conversion, preprocessing, detection, selection,
cropping, classification of all detections, and C's quality/enhancement work.
It excludes image file reads/decoding, model loading, warmup, CSV/JSON writing,
bootstrap, and plotting. CUDA is synchronized at both timing boundaries. Batch
size is one. Arms rotate ABC / BCA / CAB over sorted IDs to reduce order bias.
Hardware load and variable input shapes can still affect latency; this is a
warmed application measurement, not a GPU kernel benchmark.

The run records model/config/class-list SHA-256 hashes, ordered class mappings,
effective transforms, manifest hash, source evidence hashes, Git revision,
working-tree status, Python source file hashes, software versions, CPU/CUDA
device, GPU name, CUDA/cuDNN versions, detector settings, policy, and seeds.
cuDNN benchmarking is disabled and deterministic mode enabled. Identical seeds
do not guarantee bitwise equivalence across hardware or software versions.

Paired comparisons cover B−A, C−A, and C−B for both top-1 and top-3, separately
for dogs, cats, and combined. A fixed seed (42 by default) drives 2,000 paired
bootstrap resamples. Resampling uses image IDs with replacement, stratified by
true species; each draw is identical for both arms and top-k metrics. The saved
statistics include point difference, percentile 95% interval, wins/losses/ties,
sample count, seed, and resample count. Missing, duplicate, or inconsistent IDs
are rejected. Intervals are not corrected for multiple comparisons. Correlated
near-duplicate photos can make image-bootstrap intervals overconfident.

## Configurable classifier adapter

`src.breed_classifier.ResNetBreedClassifier(checkpoint_path, class_names_path,
config_path, device="auto")` is callable as `classifier(PIL_image, top_k=3)` and
returns the existing `breed` / `confidence` contract. It can be injected into
`PetVisionPipeline(classifiers={"cat": cat, "dog": dog})`. There is no global
model loading in the adapter and separate instances can use different weights.

Current model JSON files work unchanged:

```json
{
  "architecture": "resnet18",
  "num_classes": 42,
  "image_size": [224, 224],
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225]
}
```

Supported optional fields: `color_mode: "RGB"`, `resize_mode: "stretch"`,
`interpolation: "bilinear" | "bicubic" | "nearest"`, `antialias: true`, and
`class_names_sha256`. Defaults preserve the current RGB/stretch/bilinear
preprocessing. Unsupported transforms, keys, and architectures fail explicitly.

Class names must be an ordered JSON list with unique labels, at least three
classes, and no `::` separator. The final layer must be `[class_count, 512]`.
State loading is strict and uses `weights_only=True`. Both plain state dicts
and `{ "state_dict": ..., "class_names": [...] }` checkpoint bundles are
supported; an embedded mapping must match exactly. Stable score ties follow
class index. A legacy tensor-only checkpoint cannot prove its semantic label
order; its paired exported class list remains authoritative. Do not alphabetize
or replace it. For future handoffs, embedding the ordered mapping or its hash
provides an additional consistency check.

Use trusted local model artifacts. The ResNet adapter uses restricted
`weights_only=True` loading, but the existing Ultralytics detector loader is not
a security sandbox for arbitrary third-party checkpoints. Manifest/source files
are owner-supplied local evidence, not authenticated signatures.

## Required datasets and provenance

No dataset is downloaded by either evaluation command. Both preparation and
evaluation validate **every supplied train/validation/test image**: existence,
root containment, label/species, SHA-256, decodability, minimum dimensions,
unique IDs/paths, duplicate byte content and identical decoded pixels. Duplicate
images are rejected within and across splits by the default `strict` protocol.
The explicitly named Stanford protocols below apply audited rules instead;
they never rewrite original membership or images. The named cat protocol below
separates historical dimension quality from test eligibility. Optional globally unique `group_id` values reject
known source groups spanning splits. Near-duplicates require an additional
source/human audit; their absence cannot be established by exact hashes.

Dataset metadata binds the split to a list of classifier checkpoint SHA-256s.
Only owner-confirmed compatible checkpoints should be listed. A new checkpoint
must not have trained or selected hyperparameters on these test images. The
validator verifies the provided evidence and disjointness; it cannot prove that
an owner's historical training attestation is true. Upstream ImageNet/YOLO
pretraining independence is also outside this check.

### Dogs

Supply:

1. Original Stanford Dogs `Images/` directory, with its original synset/breed
   subdirectories and all 20,580 images.
2. Official `train_list.mat` and `test_list.mat`, each with `file_list` and
   `labels`, for 12,000 and 8,580 entries respectively.
3. `dog_provenance.json` identifying the source/version and confirming which
   checkpoints trained/validated exclusively within the official training list.
4. Matching ordered classifier class list (the current repository one is used
   by default).

The imported non-test split is called `trainval`: it is the union of the original
9,600 training and 2,400 validation images. This is sufficient to exclude both
from testing without regenerating the training/validation partition. Official
test membership and labels are preserved. Labels are checked against folder
names and the ordered classifier mapping.

Dog provenance example (replace the description/version with verified evidence):

```json
{
  "dataset_id": "Stanford Dogs",
  "dataset_version": "<exact original release/archive identifier>",
  "membership_authority": "<training-owner confirmation and original run reference>",
  "checkpoint_sha256": ["7e9045530e5750184d568513b6b80086640200071a80b0e05125b26f5ffc17a9"]
}
```

### Cats

The original notebook is
[PetVision_Cat_Traning](https://colab.research.google.com/drive/1t1LnbbOB40jHlGrLm0n9XpzkjLPx_LKF).
The inspected notebook uses `ma7555/cat-breeds-dataset`, excludes coat-pattern
and overlapping labels, skips undecodable images, removes duplicate file hashes,
then removes breeds with fewer than 30 usable images. Its resulting 35,069
images / 42 breeds are split using two stratified `train_test_split` calls:
70/30 followed by 50/50 of the remainder, both seed 42. Recorded counts are
24,548 training, 5,260 validation, and 5,261 test.

This recipe is **not sufficient proof of original membership** without the
original snapshot, sample ordering, filtering decisions and environment. The
notebook's export saves models/reports, not exact split manifests. Downloading
today's dataset and replaying seed 42 is not an accepted substitute.

Supply the original image snapshot and owner-exported authoritative CSVs:
`cat_train.csv`, `cat_validation.csv`, `cat_test.csv`. Each must contain:

```csv
image_id,path,species,breed,sha256,group_id
cat:original-id,American Shorthair/original_filename.jpg,cat,American Shorthair,<original-file-sha256>,
```

Paths are relative to the specified cat image root, use `/`, and preserve exact
filenames. `group_id` is optional. Hashes should come from the authoritative
training snapshot. IDs must be globally unique across both species. Export from
the original `dataset.samples` and `train_indices`, `val_indices`, `test_indices`
if that training state still exists. Otherwise Ojash must recover and verify the
original snapshot/memberships; the tool does not create replacements.

Cat provenance example:

```json
{
  "dataset_id": "ma7555/cat-breeds-dataset",
  "dataset_version": "<original Kaggle version or verified snapshot identifier>",
  "membership_authority": "<owner and original training-run reference confirming these exact CSVs>",
  "checkpoint_sha256": ["1992a87359181d6ed93adadfb19af8c9f52d865451e5edbba32e9293dd44431c"],
  "expected_counts": {"train": 24548, "validation": 5260, "test": 5261}
}
```

Preparation records hashes of these provenance files, CSVs and `.mat` files.
Revalidation also reconciles every prepared membership with those sources,
including CSV content hashes/group IDs and Stanford filename/label pairs.
Checkpoint allowlists and provenance descriptions must match the original
owner metadata, including optional confirmation quotes and historical metrics.
Editing only the prepared JSON cannot authorize a new model
or swap test and training memberships. These are consistency checks against
owner-supplied evidence, not authentication of the owner or proof of training
history. Older prepared manifests lacking source roles must be regenerated.
Keep those source artifacts available at their recorded paths for revalidation.
It stores absolute dataset roots; prepare a new manifest when relocating data.
Different machines should compare image IDs and content hashes as well as the
manifest hash (the latter also includes local root paths).

## Stanford Dogs evaluation protocols

`--protocol` is a preparation option stored in the manifest, not a runner flag
that bypasses validation. Omitting it retains `strict`, including rejection of
all duplicate content. Unknown protocols fail. Named Stanford protocols require
a dog-only manifest backed by the original MAT files; they cannot relax cat
validation or be applied to mixed datasets. Cats can use strict validation or
the separately declared cat protocol below; combining species protocols is not implemented.

| Protocol | Eligible test images | Interpretation |
|---|---|---|
| `stanford-official-v1` | Every official test image | Official benchmark with known content overlap; **NOT leakage-free** |
| `stanford-content-disjoint-v1` | Deterministically derived eligible images | Primary rigorous protocol for exact-content independence from the training/validation pool |

Every run revalidates **all original training and test files**, hashes, labels,
counts and authoritative source memberships before deriving eligibility.
Identity/path collisions and missing/corrupted images remain errors in both
protocols. Owner/checkpoint provenance is still required. The exception is
limited to content duplication under the declared Stanford protocol; there is
no generic `ignore-leakage` option.

Images are grouped into connected components when either their file SHA-256 or
decoded-pixel SHA-256 matches. Components may contain more than two images.
For the content-disjoint protocol:

1. Exclude every test image in a component containing any training/validation image.
2. Exclude every test image in a component with conflicting **test** breed labels.
3. Otherwise retain the lexicographically smallest test `image_id` in each component.
4. Never change labels, training files, original MAT membership, or original audits.

An image can have multiple exclusion reasons. `excluded_unique_images` counts
unique excluded records, **not pairs or summed reason counts**. The audit records
every test decision, image ID/path, label, file/pixel hashes, content group ID,
representative and reasons. Duplicate-group members include training evidence.
Official mode reports the same known issues while retaining all test records.
Original rows remain in both manifests; exclusions are derived and rechecked.

The local official archive audit produced **8,523 eligible images across all 120
breeds**, excluding **57 unique test images**: 37 overlapping the training pool,
16 in eight conflicting-label test groups, and four redundant copies from four
same-label groups. These reason counts happen to be disjoint for this archive;
the implementation also handles overlapping reasons and larger groups. Official
mode retains 8,580 images. These are dataset counts, not model performance.

Preparation writes `.audit.json`, `.exclusions.csv` (all test decisions, including
retained rows), and `.per_breed.csv` alongside each manifest. The run provenance
audit includes the same protocol audit. Output tables, prediction rows, config,
metrics and plots identify the protocol; official reports state NOT leakage-free.

`--draft` permits data inspection with an empty owner-confirmation field and
marks the manifest `approval_state: draft`. It does **not** bypass content rules
or source validation. Drafts are rejected by the evaluator before model loading.
To approve later, create a separate owner-confirmed provenance file and prepare
a new manifest without `--draft`; do not edit the original audit or draft files.

## Cat content-disjoint protocol

`cat-content-disjoint-v1` is restricted to cat-only manifests backed by all three
authoritative CSV splits. It reuses the Stanford content components, deterministic
representatives, audit records, fingerprints and pilot selection. It cannot be
applied to dog or mixed manifests. Strict remains the default; Stanford behavior
and its minimum image dimensions remain unchanged.

Every original row is retained and every decodable image is hashed, including
historical training/validation images smaller than 8 pixels on either dimension.
Their dimensions are recorded in `dimension_violations` as `historical_quality`.
Missing files, undecodable images, hash mismatches, invalid labels and changed
source memberships still fail validation. Undersized test images are explicitly
excluded as `test_dimension_violation`; the minimum test dimension remains 8.
No images are resized, relabeled or removed from the source dataset.

Test content appearing in training **or validation** is excluded. Conflicting-label
test groups are excluded, and remaining same-label test duplicates retain the
lexicographically smallest eligible image ID. Historical duplicates remain in the
audit and source dataset. Exclusion counts refer to unique images, not pairs.

The verified original cat CSVs have 35,069 rows (24,548 train, 5,260 validation,
5,261 test). One historical training image is 1x1. Two pixel-duplicate groups
exist: a training-only American Shorthair pair and a train/test Pixiebob pair.
Content relationships exclude one test image, yielding **5,260 eligible images
across 42 breeds**; Pixiebob support changes from 16 to 15. These observed counts
are dataset checks, not hardcoded exclusions or model performance.

The importer also accepts original runtime CSV columns
`image_id,filename,label,breed,sha256`. It validates the numeric class index and
breed directory against the ordered classifier mapping, derives `path` and
`species=cat` in memory, and binds the manifest directly to the original CSVs.
No intermediate CSV copies or reconstructed random splits are necessary.

Git Bash preparation command (draft only until checkpoint provenance is complete):

```bash
./.venv/Scripts/python.exe -m scripts.prepare_breed_evaluation_manifest \
  --cat-root data/cat_breeds_v2/raw/images \
  --cat-train /c/Users/crisu/Downloads/cat_train_split.csv \
  --cat-validation /c/Users/crisu/Downloads/cat_val_split.csv \
  --cat-test /c/Users/crisu/Downloads/cat_test_split.csv \
  --cat-provenance data/cat_breeds_v2/protocol_v1/cat_provenance.draft.json \
  --protocol cat-content-disjoint-v1 --draft \
  --output data/cat_breeds_v2/protocol_v1/cats_content_disjoint.draft.json
```

Existing output paths are refused. Draft validation may produce an audit-only
pilot selection of 84 images (two per breed, seed 42); this does not authorize
inference. The evaluator rejects draft manifests before loading models.
Ojash's confirmation that the three CSVs were exported directly from the original
Colab runtime establishes their origin. Checkpoint-specific training/test isolation
and checkpoint-selection evidence must still be established; do not infer these
from a validation-history maximum or the filename `best_model.pth`.

### Reproducible pilots and checkpoint comparisons

`--pilot --pilot-seed 42` first validates the complete approved manifest, then
selects up to two eligible images per species/breed by a seeded SHA-256 ranking
of image IDs. This is a subset of existing test membership, never a new split.
It is independent of input ordering, checkpoint weights and Python RNG versions.
All three arms share the resulting selected records. Breeds with one eligible
image contribute one; breeds with no eligible images contribute none.

`selection.json` records the protocol, full eligible count/fingerprint, selected
IDs, selected fingerprint, seed and method. The fingerprint binds sorted IDs,
species-qualified labels and both content hashes, excluding machine paths and
checkpoint identity. For future models, use the same protocol/seed and pass
`--expected-selection-fingerprint` from the baseline run to reject changes before
loading models. Also pass `--expected-eligible-fingerprint` using the baseline's
`eligible_fingerprint`: a pilot's selected fingerprint alone cannot detect
changes to unselected eligible images. Keep the same declared protocol. New
checkpoints still need owner-confirmed split provenance.

Pilot predictions, CSV rows, metrics, plots, status and config are marked as
pilots. The full input-manifest snapshot remains unchanged for audit purposes.
Pilots test execution and timing; small per-breed samples and their bootstrap
intervals are not full-benchmark performance. Do not use pilot test labels to tune
models, detector thresholds or the adaptive policy.

Content-disjoint means exact byte/pixel independence within supplied files.
It does not prove absence of near-duplicates, pretraining overlap or historical
test-driven model selection. Training duplicates stay documented. Official
duplicate images also violate simple image-bootstrap independence assumptions;
its intervals should be interpreted with that limitation.

## Commands

Run from the repository root in Git Bash on Windows. Paths below describe the required
handoff layout; these dataset files are not currently provided by the repository.
Do not execute until the authoritative files are present.

```bash
./.venv/Scripts/python.exe -m scripts.prepare_breed_evaluation_manifest \
  --dog-root data/stanford_dogs/Images \
  --dog-train-list data/stanford_dogs/train_list.mat \
  --dog-test-list data/stanford_dogs/test_list.mat \
  --dog-provenance data/breed_provenance/dog_provenance.json \
  --cat-root data/cat_breeds/images \
  --cat-train data/breed_provenance/cat_train.csv \
  --cat-validation data/breed_provenance/cat_validation.csv \
  --cat-test data/breed_provenance/cat_test.csv \
  --cat-provenance data/breed_provenance/cat_provenance.json \
  --output data/breed_provenance/verified_manifest.json

./.venv/Scripts/python.exe -m scripts.evaluate_end_to_end \
  --manifest data/breed_provenance/verified_manifest.json \
  --run-id baseline-heldout-v1 --device cuda:0 \
  --warmup 3 --bootstrap-resamples 2000 --seed 42
```

Dog-only preparation is supported by omitting all cat arguments; cat-only is
supported similarly. Both model bundles are still loaded, because a wrong-species
detection must route to the predicted-species classifier.

### Dog-only commands (no cat images or manifests needed)

First supply all 20,580 original dog images, both official MAT lists, and the
completed owner-confirmed `dog_provenance.approved.json` described above. The
original `dog_provenance.json` remains an unconfirmed draft. From Git Bash:

```bash
./.venv/Scripts/python.exe -m scripts.prepare_breed_evaluation_manifest \
  --dog-root data/stanford_dogs/Images \
  --dog-train-list data/stanford_dogs/train_list.mat \
  --dog-test-list data/stanford_dogs/test_list.mat \
  --dog-provenance data/breed_provenance/dog_provenance.approved.json \
  --protocol stanford-content-disjoint-v1 \
  --output data/breed_provenance/dogs_content_disjoint.approved.json

./.venv/Scripts/python.exe -m scripts.evaluate_end_to_end \
  --manifest data/breed_provenance/dogs_content_disjoint.approved.json \
  --pilot --pilot-seed 42 \
  --run-id dogs-content-disjoint-pilot-v1 --device cuda:0 \
  --warmup 3 --bootstrap-resamples 2000 --seed 42
```

Preparation verifies all 12,000 training/validation and 8,580 test images.
The pilot scores up to two eligible images per breed. Cat summaries are empty; combined
metrics cover dogs only. Both current classifier bundles and YOLO must remain
available. Choose a new output manifest/run ID if either already exists.

To prepare the **official benchmark**, repeat the preparation command with
`--protocol stanford-official-v1` and a distinct output such as
`data/breed_provenance/dogs_official.approved.json`. Exact preparation and pilot commands:

```bash
./.venv/Scripts/python.exe -m scripts.prepare_breed_evaluation_manifest \
  --dog-root data/stanford_dogs/Images \
  --dog-train-list data/stanford_dogs/train_list.mat \
  --dog-test-list data/stanford_dogs/test_list.mat \
  --dog-provenance data/breed_provenance/dog_provenance.approved.json \
  --protocol stanford-official-v1 \
  --output data/breed_provenance/dogs_official.approved.json

./.venv/Scripts/python.exe -m scripts.evaluate_end_to_end \
  --manifest data/breed_provenance/dogs_official.approved.json \
  --pilot --pilot-seed 42 \
  --run-id dogs-official-pilot-v1 --device cuda:0 \
  --warmup 3 --bootstrap-resamples 2000 --seed 42
```

For a draft data-only derivation before owner confirmation:

```bash
./.venv/Scripts/python.exe -m scripts.prepare_breed_evaluation_manifest \
  --dog-root data/stanford_dogs/Images \
  --dog-train-list data/stanford_dogs/train_list.mat \
  --dog-test-list data/stanford_dogs/test_list.mat \
  --dog-provenance data/breed_provenance/dog_provenance.json \
  --protocol stanford-content-disjoint-v1 --draft \
  --output data/breed_provenance/dogs_content_disjoint.draft.json
```

Only after approving the pilot and protocol should a full run omit `--pilot`
and use a fresh run ID. For future checkpoint comparisons, append
`--expected-selection-fingerprint '<selected_fingerprint from baseline selection.json>'`
to the matching pilot/full command along with the new model paths and approved
manifest. Keep the same pilot seed and protocol.

For future checkpoints, obtain new provenance confirming unchanged held-out
membership, add their hashes to the provenance attestation, and prepare a new
manifest preserving the same test IDs/content. Then use a new run ID and paths:

```bash
./.venv/Scripts/python.exe -m scripts.evaluate_end_to_end \
  --manifest data/breed_provenance/verified_manifest_v2.json \
  --run-id improved-heldout-v1 --device cuda:0 \
  --dog-checkpoint models/dogs/best_model.pth \
  --dog-classes models/dogs/class_names.json \
  --dog-config models/dogs/model_config.json \
  --cat-checkpoint models/cats_improved/best_model.pth \
  --cat-classes models/cats_improved/class_names.json \
  --cat-config models/cats_improved/model_config.json
```

Within-run paired statistics compare A/B/C. Comparing separate model-version
runs additionally requires verifying identical test IDs and image hashes; do not
interpret differences caused by changing datasets as model improvements.

Use CPU with `--device cpu`. Existing output directories are refused, including
failed runs. There is no overwrite/resume flag. Use a new run ID for retries.

## Outputs

Default directory: `runs/end_to_end_evaluation/<run_id>/` (ignored by Git).
Detailed detections are streamed to JSONL. Only compact per-image scoring
records remain in memory; decoded images/crops are released between images.
Memory grows with image count for manifest/metrics, not with the total number
of detection audits. Bootstrap allocates one resample's image indices at a time.
Keep datasets under `data/`, model weights under `models/`, and generated runs
under `runs/`; custom output locations are not automatically ignored by Git.

| Artifact | Contents |
|---|---|
| `status.json` | Authoritative running/failed/complete/pilot_complete/smoke_complete state |
| `selection.json` | Protocol, eligible/selected fingerprints, selected IDs, pilot seed and method |
| `predictions.jsonl` | One row per image/arm, all detections, selected index, scores, failures, timings, input hashes |
| `metrics.json` | All aggregate/per-breed/confusion metrics and paired comparisons |
| `summary.csv` | A/B/C × dog/cat/combined metrics |
| `per_breed.csv` | All configured breeds and their support/performance |
| `confusion_counts.csv` | Sparse true/predicted counts, including failure outcomes |
| `paired_comparisons.csv` | Fixed-seed paired top-1/top-3 bootstrap results |
| `run_config.json` | Model/environment/code/settings provenance and loading/warmup times |
| `dataset_provenance_audit.json` | Full preflight counts, source metadata/hashes and limitations |
| `dataset_manifest.json` | Exact verified manifest snapshot for this run |
| `comparison_<scope>.png` | Accuracy, F1 and latency comparisons for each populated scope |
| `paired_accuracy_deltas.png` | Paired accuracy difference confidence intervals |

## Tests and unscored smoke check

```bash
./.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider

./.venv/Scripts/python.exe -m scripts.evaluate_end_to_end \
  --smoke --run-id real-model-smoke-v1 --device cuda:0
```

Unit tests use fake models and temporary synthetic checkpoints/images, including
the result-export lifecycle. Their numerical scores are arithmetic fixtures,
not real model performance. The existing regression suite is included.

The smoke mode runs the actual models on `test.jpg`, `cat.png`, `mixed_pets.png`,
and `no_pets.jpg` in `data/samples`. It exercises A/B/C but has no breed ground
truth or verified held-out status. Species supplied to A merely exercises the
chosen route (dog, cat, dog, cat respectively). It writes `smoke_summary.json`
and audit predictions with **no truth labels, correctness flags or accuracy
metrics**. It cannot be mistaken for the held-out experiment by checking its
`smoke_complete` status. It is a compatibility check, not evidence of accuracy.

## Remaining limitations

- Full breed evaluation remains blocked until the original images and verified
  membership/provenance files are available. Framework tests do not remove this
  data requirement.
- Repeatedly tuning against this test set would invalidate its held-out role.
  Future model selection must use validation data only.
- Exact hashes do not detect all near-duplicates or establish upstream pretraining
  independence. The dog notebook uses ImageNet initialization.
- Single image labels cannot resolve multi-pet target identity; extra detections
  are audited but not scored as detection false positives in this protocol.
- Softmax scores are uncalibrated closed-set scores. Unknown-animal rejection,
  Grad-CAM, UI changes and adaptive-policy tuning are outside this implementation.
