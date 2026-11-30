import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.breed_classifier import (
    ResNetBreedClassifier,
    read_class_names,
    file_sha256
)
from src.evaluation.dataset_manifest import validate_manifest
from src.evaluation.end_to_end import predict_arm
from src.evaluation.metrics import summarize
from src.evaluation.protocols import fingerprint

ROOT = Path(__file__).resolve().parent

CHECKPOINT = ROOT / "checkpoints/A2_sampler_best.pth"
CLASSES = ROOT / "baseline/class_names.json"
CONFIG = ROOT / "baseline/model_config.json"
MANIFEST = ROOT / "manifests/cat_optimized_manifest.json"

EXPECTED = "7c63f5cafa8a4c742b3e02caf7fa70b35968d21f9f3bad410b8a8e76e70b74fd"

device = torch.device("cuda")
assert torch.cuda.is_available()

torch.manual_seed(42)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

names = {"cat": read_class_names(CLASSES)}
hashes = {"cat": file_sha256(CHECKPOINT)}

# Validate the held-out evaluation dataset
records, audit = validate_manifest(
    MANIFEST, names, hashes
)

assert len(records) == 5260
assert fingerprint(records) == EXPECTED

# Load the optimized model
classifier = ResNetBreedClassifier(
    CHECKPOINT,
    CLASSES,
    CONFIG,
    str(device)
)

assert classifier.class_names == names["cat"]
assert classifier.metadata["sha256"]["checkpoint"] == hashes["cat"]

classifiers = {"cat": classifier}

# Prepare separate output directory
output = ROOT / "results/A2_final_evaluation"
output.mkdir(parents=True, exist_ok=False)

# Synthetic warmup
image = np.random.default_rng(2026).integers(
    0, 256, (640, 640, 3), dtype=np.uint8
)

truth = {
    "image_id": "warmup",
    "species": "cat",
    "breed": names["cat"][0]
}

for _ in range(3):
    row = predict_arm(
        "A", image, truth, None,
        classifiers, names, device
    )
    assert not row["execution_errors"], row

# Evaluate all approved test images
rows = []

with open(output / "predictions.jsonl", "x") as stream:
    for record in tqdm(records, desc="Evaluating A2"):

        data = Path(record["resolved_path"]).read_bytes()

        assert hashlib.sha256(data).hexdigest() == record["sha256"]

        image = cv2.imdecode(
            np.frombuffer(data, np.uint8),
            cv2.IMREAD_COLOR
        )

        assert image is not None
        assert min(image.shape[:2]) >= 8

        # Unmeasured image warmup
        warm = predict_arm(
            "A", image, record, None,
            classifiers, names, device
        )
        assert not warm["execution_errors"], warm

        # Measured prediction
        row = predict_arm(
            "A", image, record, None,
            classifiers, names, device
        )

        assert not row["execution_errors"], row

        rows.append(row)
        stream.write(json.dumps(row) + "\n")

assert len(rows) == 5260
assert len({r["image_id"] for r in rows}) == 5260

# Reuse Sudin's metric calculations
metrics = summarize(rows, names)

for key, values in metrics.items():
    df = pd.DataFrame(values)
    df = df[
        (df["arm"] == "A") &
        (df["scope"] == "cat")
    ]
    df.to_csv(output / f"{key}.csv", index=False)

summary = next(
    r for r in metrics["summary"]
    if r["arm"] == "A" and r["scope"] == "cat"
)

zero_recall = sum(
    r["recall"] == 0
    for r in metrics["per_breed"]
    if r["arm"] == "A" and r["scope"] == "cat"
)

summary["zero_recall_classes"] = zero_recall
summary["checkpoint_sha256"] = hashes["cat"]
summary["selection_fingerprint"] = EXPECTED
summary["device"] = str(device)
summary["gpu"] = torch.cuda.get_device_name(device)
summary["status"] = "complete"

with open(output / "final_metrics.json", "x") as f:
    json.dump(summary, f, indent=4)

print("\nFINAL TEST RESULTS")
print("Images:", len(rows))

for key in [
    "top1_accuracy",
    "top3_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
]:
    print(f"{key}: {summary[key] * 100:.4f}%")

print("Zero recall classes:", zero_recall)
print("Mean latency:", summary["latency_mean_ms"], "ms")
print("Results saved to:", output)