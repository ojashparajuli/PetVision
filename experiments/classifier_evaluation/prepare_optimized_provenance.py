import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"

# Read original approved provenance
with open(MANIFESTS / "dataset_manifest.json") as f:
    manifest = json.load(f)

metadata = manifest["datasets"]["cat"].copy()

# Remove generated machine-specific fields
for key in [
    "root",
    "source_artifacts",
    "source_roles",
    "source_format"
]:
    metadata.pop(key, None)

# Record optimized checkpoint
checkpoint = ROOT / "checkpoints/A2_sampler_best.pth"
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

assert digest == (
    "e4a15daae21ffb6568726504a719785c061fee18c9f1f6729321b78280fecb4d"
)

metadata["checkpoint_sha256"].append(digest)

metadata["optimization_evidence"] = {
    "experiment": "A2_weighted_sampler",
    "training_images": 24548,
    "validation_images": 5260,
    "selection_metric": "validation_macro_f1",
    "best_epoch": 3,
    "validation_macro_f1_percent": 30.215714461170073,
    "test_used_for_optimization": False,
    "checkpoint_sha256": digest,
    "evidence_basis": "Recorded optimization workflow"
}

# Save separately to preserve original evidence
output = MANIFESTS / "cat_provenance.optimized.json"

with open(output, "x", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("Optimized provenance created!")
print("Checkpoint:", digest)
print("Saved to:", output)