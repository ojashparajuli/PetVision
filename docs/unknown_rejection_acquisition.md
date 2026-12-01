# Unknown rejection benchmark acquisition

`scripts/acquire_commons.py` performs a bounded Wikimedia Commons acquisition.
It uses the Commons API with a one-second delay between requests, downloads only
the requested category batch, and writes under ignored `data/rejection/commons`.
It never invokes the detector or classifier.

```powershell
$py = 'C:/Users/crisu/Desktop/PetVision/.venv/Scripts/python.exe'
& $py -B scripts/acquire_commons.py `
  --root data/rejection/commons `
  --per-category 25 --delay 1
```

The smoke batch is intentionally separate from the final manifest:
`data/rejection/commons_smoke`. It contains one candidate for each category and
is review-pending. The acquisition records the Commons file page, canonical
download URL, author, license metadata, source SHA-1, downloaded SHA-256,
decoded-pixel SHA-256, an average-hash duplicate signal, dimensions, byte size,
and source group. Exact bytes, decoded pixels and perceptual hashes are screened
across the batch. Related images must still be grouped and reviewed manually;
hashes do not prove semantic independence.

`review.html` is a lightweight contact sheet. A reviewer must inspect each
file page before promotion: confirm that the image is actually a fox, wolf,
stuffed object or printed/depicted animal, confirm it is single-target, record
the attribution, and change both `semantic_review` and `license_review` from
`pending`. The automated license status is only a triage signal; it does not
replace file-page verification. Files without a recognizable public-domain,
CC0 or Creative Commons license remain manual-review candidates.

The final manifest must assign 25 development and 25 held-out images per
category using a deterministic seed of 42, with source groups and all duplicate
signals kept within one partition. Previously evaluated presentation images are
qualitative/development evidence only. Known-pet rows must be sampled from the
verified cat and dog memberships and held-out rows must be frozen jointly with
the end-to-end evaluator. Reused images must be marked as reused; they are not
an untouched independent benchmark.

## Resumption and interruption safety

The manifest is loaded before discovery and written atomically through a
temporary file and replace. It is committed after every successful download,
and the contact sheet is regenerated after every commit and on early
rate-limit termination. Image bytes are written to a per-file temporary path
and renamed only after decoding and hash calculation. Existing source titles,
hashes and manually rejected rows are skipped when a category is resumed.
Category-specific runs can use `--categories fox` (or another single
category) against the same manifest.

HTTP 429 responses honor numeric or HTTP-date `Retry-After` values. Persistent
rate limiting changes the manifest status to `rate_limited`, preserves all
completed rows, regenerates the review sheet and exits without fabricating
metadata. The five unmanifested files from the earlier non-transactional run
were quarantined under `data/rejection/quarantine/` because their Commons
source records could not be reconstructed locally.

Known-pet sampling uses `scripts/prepare_known_rejection_sample.py` with seed
42 and round-robin selection across breed groups. For the approved dog
content-disjoint protocol, the sampler fails closed unless the companion
`dogs_content_disjoint.approved.exclusions.csv` is present and marks a row
`eligible=True`; this prevents selecting any of the 57 excluded records while
the original 8,580-row manifest remains intact. The current dog held-out draft
therefore contains 200 rows drawn from the 8,523 eligible records.

The downloaded dog notebook documents `ImageFolder`, official `train_list.mat`,
`train_test_split(test_size=0.2, random_state=42, stratify=labels[indices])`,
and the 9,600/2,400 counts. It does not export the resulting validation IDs.
Reproducing the procedure locally gives 2,400 rows, but exact identity still
requires Ojash's exported validation membership or its ordered-ID/hash digest.

## Manual source intake

Automated discovery is stopped. Copy `docs/manual_source_urls.csv`, add one
manually reviewed iNaturalist observation URL or Wikimedia Commons file URL per
row, and run:

```powershell
python scripts/import_manual_sources.py `
  --source-file docs/manual_source_urls.csv `
  --root data/rejection/inaturalist
```

The importer performs no search. It resolves only supplied URLs, records source
license and attribution metadata, downloads the selected image, computes exact,
decoded-pixel and perceptual hashes, skips duplicates, and updates the manifest
and contact sheet after each successful record. Imported rows remain pending for
semantic and license review until a human approves them.
