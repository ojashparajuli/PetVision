# Optional unknown-animal rejection benchmark

Rejection is disabled by default (`rejection_policy=None`); legacy output keys,
confidence percentages, original-image crops, species routing and errors remain
unchanged. No checkpoint is retrained. This feature is an abstention mechanism,
not a guarantee of animal identity or physical liveness.

## Scores and policy

`ResNetBreedClassifier.predict_evidence()` returns top-three predictions and all
raw logits from one forward pass. Its existing callable returns the same list as
before. `src/rejection.py` calculates detector confidence, maximum softmax
probability, top-two probability margin, natural-log entropy divided by log(class
count), and energy `-logsumexp(logits)` at T=1. Stable shifting avoids exponential
overflow. All thresholds use probability units [0,1], not percentages; energy is
unbounded. Cat and dog thresholds are separate. Equality passes a threshold.

Policy version 1 requires `species.cat` and `species.dog`, each with at least one
of `min_detector`, `min_msp`, `min_margin`, `max_entropy`, `max_energy`. Multiple
rules are ANDed; failures become reason codes bearing the rule name. No fitted
policy or suggested numerical operating threshold is shipped.

With rejection enabled each detection has `state`, `rejection_reasons` and
`evidence` (logits and scores). Candidate predictions remain in
`candidate_breed_predictions` for audit. Rejected detections have an empty
`breed_predictions`; consumers must display only that public accepted list.
Species remains a candidate detector route, not a verified identity. The image
state is execution_error if any detection fails; otherwise accepted if any is
accepted, rejected if all candidates are rejected, or no_detection. Successful
detections remain available alongside an error. Detector failures are explicit
execution_error results when enabled. Invalid input/configuration still raises.

Use `model_root` to reference the original project's models directory. Opt-in
mode lazily uses the instance-owned ResNet classifier; default legacy imports
remain unchanged. Policies produced by development bind detector/classifier
hashes, preprocessing and enhancement settings; runtime mismatches fail rather
than applying stale thresholds. Evidence-capable injected classifiers must
implement `predict_evidence`; incompatible ones produce an execution_error.

## Data contract and partition protection

Author one version-1 JSON manifest with a `samples` array. Each entry requires:

```json
{
  "id": "unique-original-id",
  "path": "C:/absolute/path/to/existing/image.jpg",
  "sha256": "<64 lowercase hex characters>",
  "pixel_sha256": "<64 lowercase hex characters>",
  "group_id": "original-subject-or-source-group",
  "partition": "development",
  "known": true,
  "species": "cat",
  "breed": "verified class name",
  "category": "known_cat",
  "source": "original-validation-membership",
  "single_target": true
}
```

Unknown samples have `known=false`, `species=null`, `breed=null`, and a category
such as fox, wolf, stuffed_animal or printed_animal. Freeze the domestic-pet
support definition first: the dog mapping includes Dingo, Dhole and African
Hunting Dog. They are trained classes, not automatically unseen OOD categories.

Canonical pixel SHA256 hashes `str(PIL_RGB.size).encode('ascii') + RGB.tobytes()`.
This is intentionally a documented convention, different from the existing
OpenCV audit digest. Assign group IDs before scores are inspected; group all
views, crops and degradations of one source/animal together. File, pixel, path or
group overlap across development/heldout is rejected. The manifest hash locks
both partitions before threshold development. Selected image content is
reverified during collection. Hashes cannot establish absence of near-duplicates;
group curation remains necessary. This module does not replace breed provenance
approval or infer original validation membership.

The first version supports single-target images only. Known entries require
verified species and breed labels. COCO species-only positives are therefore not
eligible for breed-accuracy metrics without additional labels. Existing 12
presentation challenges are qualitative/development only; heldout records from
`challenge_samples` or source `presentation_challenge` are refused. Re-encoded or
renamed copies must retain their provenance/group assignment. Do not use the
already inspected four hard negatives as independent heldout evidence.

## Commands (future authorized execution only)

Run from the rejection worktree using the ORIGINAL virtual environment. All
outputs below belong to this worktree, never the original project's runs/data.

```powershell
$python = 'C:/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe'
& $python -B -m scripts.rejection_benchmark validate --manifest data/rejection/manifest.json
& $python -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition development --model-root C:/Users/crisu/Desktop/PetVision/models --device cuda:0 --adaptive --output runs/rejection/development.json
& $python -B -m scripts.rejection_benchmark develop --manifest data/rejection/manifest.json --scores runs/rejection/development.json --rule min_msp --max-known-rejection 0.05 --output runs/rejection/policy.json
& $python -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition heldout --model-root C:/Users/crisu/Desktop/PetVision/models --device cuda:0 --adaptive --output runs/rejection/heldout.json
& $python -B -m scripts.rejection_benchmark evaluate --manifest data/rejection/manifest.json --scores runs/rejection/heldout.json --policy runs/rejection/policy.json --output runs/rejection/report.json
```

The 5% example is an operating objective, not a selected score threshold. Declare
the score family/objective before development. Development chooses the threshold
maximizing unknown rejection subject to known false rejection, then prefers known
retention and the less strict threshold. `--detector-floor` adds a predeclared
detector AND rule; it is not automatically searched. Separate ablations can use
each of the five rule names. Choose the winning family only on development.
Both routed species need known AND unknown development candidates; missing
coverage causes an error, never silent pooling or a fabricated fallback.

Development rejects heldout caches before examining numerical evidence. Evaluation
requires a heldout cache and matching manifest/model/settings lineage and does
not select thresholds. Failed collection records are retained; reports with
execution errors have `valid=false`. Such runs must not support conclusions.
Existing files are never overwritten. No downloads or dataset copies occur.
Writes reserve 2 GiB; CLI operations require an additional 128 MiB allowance.
Recheck storage against concurrent sessions before real collection. Collect
compact logits, not crops or duplicate images; new outputs are ignored by Git.

## Metrics and scope

The collector stores all detections sorted by detector confidence descending,
area descending, box coordinates and species. Image-level candidate metrics use
the first detection, matching the existing evaluator's fixed selection rule.
No true species is used to route an unknown input. Image labels alone cannot
establish localization correctness; mixed-scene evaluation needs a later boxed
dataset and matching policy.

- Unknown rejection rate: rejected selected unknown candidates / scored unknowns.
- Known false rejection: rejected selected known candidates / scored knowns,
  including misclassified knowns. Errors/no detections are not rejection successes.
- Coverage: accepted selected predictions / all images; scored coverage and
  known/unknown coverage are separate.
- Accepted accuracy: correct species AND breed / accepted known predictions.
  Accepted mixture accuracy also includes accepted unknowns as errors; it depends
  on benchmark prevalence. Empty accepted sets return null, not perfect accuracy.
- Unknown scene false acceptance: unknown images with ANY accepted detection /
  successfully processed unknown images, including images with no detections.
  Execution errors are counted separately and invalidate a run.
- AUROC uses unknown as positive and is conditional on scored candidates, per
  routed species. Low detector/MSP/margin or high entropy/energy indicate unknown.
  Combined AUROC uses negative minimum signed rule slack, not a probability.
  Raw cat/dog energy or slack values are never pooled into one AUROC.
- Risk-coverage curves use scored knowns per routed species; equal-score groups
  enter together. Risk is 1-accuracy; at zero coverage accuracy/risk are null.
  Coverage is relative to that route's scored knowns, not all scene inputs.

Counts, missing detections, errors and category breakdowns accompany the rates.
Curves from heldout evaluation are descriptive only, never instructions to
retune. Confidence intervals, object-level matching, learned fusion, retraining
and formal risk guarantees are deferred. A confidently wrong fox/toy can pass
every score rule; post-hoc rejection does not prove liveness or eliminate OOD.

## Reuse and next steps

Use verified original validation memberships for known development; use approved
content-disjoint test memberships only for fixed-policy evaluation. Coordinate
with the cat evaluation owner after its manifest is finalized, then reference
it without modifying it. Previously evaluated dog/COCO sets must be disclosed as
reused benchmarks. A separately labeled heldout unknown collection is still
needed; no such dataset is fabricated by this implementation. Small curated local
collections are sufficient for an exploratory benchmark, not production claims.

Automated tests use synthetic logits, tiny temporary images and fake models.
Running tests is not a real-data inference or threshold-selection experiment.
The existing virtual environment is reused without installation.
