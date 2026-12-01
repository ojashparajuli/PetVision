
import json
import random
import hashlib
from pathlib import Path

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from gradcam import GradCAM, overlay_heatmap
from src.breed_classifier import ResNetBreedClassifier

ROOT = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]
MODEL = PROJECT / "models/dogs"

PREDICTIONS = (
    PROJECT / "runs/end_to_end_evaluation"
    / "dogs-content-disjoint-full-v1/predictions.jsonl"
)

OUTPUT = ROOT / "results/gradcam_dogs"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load the original dog classifier
classifier = ResNetBreedClassifier(
    MODEL / "best_model.pth",
    MODEL / "class_names.json",
    MODEL / "model_config.json",
    device="cuda"
)

cam = GradCAM(classifier.model)

# Load existing Arm A predictions
with PREDICTIONS.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

rows = [
    r for r in rows
    if r["arm"] == "A"
    and r["true_species"] == "dog"
    and r["status"] == "classified"
    and not r["execution_errors"]
]

correct = [r for r in rows if r["top1_correct"]]
incorrect = [r for r in rows if not r["top1_correct"]]

print("Eligible predictions:", len(rows))
print("Correct predictions:", len(correct))
print("Incorrect predictions:", len(incorrect))

assert len(rows) == 8523
assert len({r["image_id"] for r in rows}) == 8523

# Reproducible sample selection
rng = random.Random(42)

selected = (
    rng.sample(correct, 3)
    + rng.sample(incorrect, 3)
)

for i, row in enumerate(selected, start=1):

    path = Path(row["input_path"])

    # Verify image integrity
    raw = path.read_bytes()

    assert hashlib.sha256(raw).hexdigest() == row["input_sha256"]

    image = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    assert image is not None

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = classifier.transform(
        Image.fromarray(rgb)
    ).unsqueeze(0).to(classifier.device)

    true_breed = row["true_breed"]
    predicted_breed = row["breed_predictions"][0]["breed"]

    target = classifier.class_names.index(predicted_breed)

    # Verify that the current model reproduces the prediction
    with torch.no_grad():
        current_target = classifier.model(tensor).argmax(1).item()

    assert current_target == target

    heatmap, class_idx, confidence = cam.generate(
        tensor, target
    )

    assert heatmap.shape == (7, 7)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0
    assert heatmap.max() <= 1
    assert class_idx == target

    overlay = overlay_heatmap(rgb, heatmap)

    status = "Correct" if row["top1_correct"] else "Incorrect"

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("Original image")

    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Dog Baseline | {status}\n"
        f"True: {true_breed} | Predicted: {predicted_breed}\n"
        f"Confidence: {confidence * 100:.2f}%"
    )

    plt.tight_layout()

    output_path = OUTPUT / f"{i}_{status}_{path.stem}.png"

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output_path)

print("Dog Grad-CAM generation complete.")
