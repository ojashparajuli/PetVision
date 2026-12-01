# Unknown-animal rejection benchmark

This draft uses the fixed 820-row manifest and matched v2 score caches. Thresholds were fit on development only with `min_msp` and a maximum 5% known-pet rejection constraint, then frozen for held-out evaluation. The standard baseline accepts every scored candidate; no-detection remains uncovered.

Commands:

```text
python -B -m scripts.rejection_benchmark validate --manifest data/rejection/manifest.json
python -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition development --model-root <original PetVision>/models --device cuda:0 --output runs/rejection/development_v2.json
python -B -m scripts.rejection_benchmark collect --manifest data/rejection/manifest.json --partition heldout --model-root <original PetVision>/models --device cuda:0 --output runs/rejection/heldout_v2.json
python -B -m scripts.rejection_benchmark develop --manifest data/rejection/manifest.json --scores runs/rejection/development_v2.json --rule min_msp --max-known-rejection 0.05 --output runs/rejection/policy_v2.json
python -B -m scripts.rejection_benchmark evaluate --manifest data/rejection/manifest.json --scores runs/rejection/heldout_v2.json --policy runs/rejection/policy_v2.json --output runs/rejection/report_v2.json
python -B scripts/summarize_rejection_results.py
```

The wildlife evaluation contains only 5 foxes and 5 wolves in each partition. It is an exploratory rejection check, not a claim of general open-set recognition. Stuffed and printed animals were not quantitatively evaluated. Reused presentation images remain qualitative evidence only.
