# Unknown-animal rejection benchmark — 2026-11-28

## Status

Completed successfully with zero execution errors. Thresholds were selected on development data only and frozen before held-out collection. The benchmark reused the approved dog and cat memberships and the previously selected wildlife images; no datasets were expanded and no thresholds were tuned on held-out results.

## Composition

| Partition | Known dogs | Known cats | Foxes | Wolves | Total |
|---|---:|---:|---:|---:|---:|
| Development | 200 | 200 | 5 | 5 | 410 |
| Held-out | 200 | 200 | 5 | 5 | 410 |

Known dog development rows came from the verified seed-42 validation sample. Known cat development rows came from the original validation membership after the approved content checks. Held-out dogs came from the approved 8,523-image content-disjoint membership; held-out cats came from the approved 5,260-image membership.

## Frozen policy

Rule: `min_msp`, with a maximum scored known false-rejection target of 5%.

- Cat threshold: `0.124495968324`
- Dog threshold: `0.156590352713`
- Adaptive enhancement: enabled
- Detector confidence: 0.25
- Device: CUDA 0

## Results

Rates below include raw counts. “Scored known false rejection” excludes no-detection records, as defined by the existing benchmark implementation. “Known nonacceptance” is the conservative all-known rate counting no-detection and rejection together.

| Partition | Known nonacceptance | Scored known FR | Unknown false acceptance | Coverage | Accepted breed accuracy |
|---|---:|---:|---:|---:|---:|
| Development | 36 / 400 (9.0%) | 0 / 364 (0.0%) | 5 / 10 (50.0%) | 369 / 410 (90.0%) | 166 / 364 (45.6%) |
| Held-out | 54 / 400 (13.5%) | 11 / 357 (3.1%) | 4 / 10 (40.0%) | 350 / 410 (85.4%) | 150 / 346 (43.4%) |

Held-out no-detection count was 49 / 410; there were zero execution errors.

Held-out AUROC is route-conditional. The cat route has no unknown scored examples in held-out, so its AUROC is not applicable. Dog-route AUROC was detector `0.801`, MSP `0.487`, margin `0.484`, entropy `0.500`, energy `0.480`.

## Limitations

The unknown set contains only five foxes and five wolves per partition. These rates are descriptive and have wide uncertainty; they are not production guarantees. Image-level labels do not establish whether the selected detection covers the labeled animal. The known-pet data are reused from the approved breed-classifier evaluation memberships.

## Artifacts

- `benchmark_manifest.json` — frozen composition and provenance fingerprints
- `development.json` — development evidence cache
- `policy.json` — frozen thresholds
- `heldout.json` — held-out evidence cache
- `report.json` — held-out metrics and AUROC
- `metrics_summary.csv/json` — compact raw-count tables
- `rejection_rates.png`, `heldout_risk_coverage.png`, `heldout_auroc.png` — final plots
