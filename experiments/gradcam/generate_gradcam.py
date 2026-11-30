import json
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from gradcam import GradCAM, overlay_heatmap
from src.breed_classifier import ResNetBreedClassifier

ROOT = Path(__file__).resolve().parent

# Load optimized classifier
classifier = ResNetBreedClassifier(
    ROOT / "checkpoints/A2_sampler_best.pth",
    ROOT / "baseline/class_names.json",
    ROOT / "baseline/model_config.json",
    device="cuda"
)

cam = GradCAM(classifier.model)

# Load evaluation predictions
with open(ROOT / "results/A2_final_evaluation/predictions.jsonl") as f:
    predictions = [json.loads(line) for line in f]

# Load image locations
with open(ROOT / "manifests/cat_optimized_manifest.json") as f:
    manifest = json.load(f)

data_root = Path(manifest["datasets"]["cat"]["root"])

records = {
    r["image_id"]: r
    for r in manifest["images"]
}

# Select reproducible correct and incorrect examples
rng = random.Random(42)

correct = [r for r in predictions if r["top1_correct"]]
incorrect = [r for r in predictions if not r["top1_correct"]]

samples = rng.sample(correct, 3) + rng.sample(incorrect, 3)

output = ROOT / "results/gradcam"
output.mkdir(parents=True, exist_ok=True)

for i, row in enumerate(samples, 1):

    record = records[row["image_id"]]
    path = data_root / record["path"]

    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Use the exact classifier preprocessing
    tensor = classifier.transform(
        Image.fromarray(rgb)
    ).unsqueeze(0).to(classifier.device)

    predicted = row["breed_predictions"][0]["breed"]
    true_breed = row["true_breed"]

    target = classifier.class_names.index(predicted)

    heatmap, idx, confidence = cam.generate(
        tensor, class_idx=target
    )

    # Verify heatmap validity
    assert heatmap.shape == (7, 7)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0
    assert heatmap.max() <= 1
    assert idx == target

    overlay = overlay_heatmap(rgb, heatmap)

    assert overlay.shape == rgb.shape

    status = "Correct" if row["top1_correct"] else "Incorrect"

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("Original image")

    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Heatmap overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"A2 Optimized | {status}\n"
        f"True: {true_breed} | Predicted: {predicted}\n"
        f"Target: predicted breed | Score: {confidence * 100:.2f}%"
    )

    plt.tight_layout()

    filename = f"{i}_{status}_{row['image_id']}.png"

    plt.savefig(output / filename, dpi=150)
    plt.close(fig)

    print(f"Saved: {filename}")

print("\nGrad-CAM generation complete!")
print("Results:", output)