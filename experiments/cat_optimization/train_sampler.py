from pathlib import Path
import json
import hashlib
import pandas as pd
import torch

# Project paths
ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baseline"
MANIFESTS = ROOT / "manifests"

DATA_DIR = (
    Path.home()
    / ".cache/kagglehub/datasets/ma7555/cat-breeds-dataset/versions/2/images"
)

# Verify GPU
device = torch.device("cuda")
assert torch.cuda.is_available(), "GPU unavailable"

# Load original class mapping
with open(BASELINE / "class_names.json") as f:
    class_names = json.load(f)

# Load original dataset splits
train_df = pd.read_csv(MANIFESTS / "cat_train_split.csv")
val_df = pd.read_csv(MANIFESTS / "cat_val_split.csv")
test_df = pd.read_csv(MANIFESTS / "cat_test_split.csv")

# Verify dataset sizes
assert len(train_df) == 24548
assert len(val_df) == 5260
assert len(test_df) == 5261
assert len(class_names) == 42

# Combine manifests
full_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

assert full_df["image_id"].is_unique
assert full_df["sha256"].is_unique

# Verify image paths and class mapping
for row in full_df.itertuples():
    assert (DATA_DIR / row.filename).is_file(), row.filename
    assert class_names[int(row.label)] == row.breed

# Verify original checkpoint
checkpoint = BASELINE / "best_model.pth"
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

assert digest == (
    "1992a87359181d6ed93adadfb19af8c9f52d865451e5edbba32e9293dd44431c"
), "Incorrect baseline checkpoint"

print("GPU:", torch.cuda.get_device_name(0))
print("Classes:", len(class_names))
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Original test images:", len(test_df))
print("Total images:", len(full_df))
print("Baseline checkpoint verified!")
print("Setup successful!")

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import numpy as np

# Restore original preprocessing
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Dataset using original manifests
class CatDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        with Image.open(DATA_DIR / row.filename) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        return image, int(row.label)


# Restore datasets
train_dataset = CatDataset(train_df, train_transform)
val_dataset = CatDataset(val_df, val_transform)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# Restore original ResNet18 architecture
num_classes = len(class_names)

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

# Load original trained weights
model.load_state_dict(
    torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )
)

model = model.to(device)

# Verify model and DataLoader
images, labels = next(iter(train_loader))

model.eval()

with torch.inference_mode():
    outputs = model(images.to(device))

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Output shape:", outputs.shape)
print("Model device:", next(model.parameters()).device)
print("Baseline model restored successfully!")


from sklearn.metrics import accuracy_score, f1_score, recall_score
from tqdm import tqdm

# Create output folders
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

RESULTS.mkdir(exist_ok=True)
CHECKPOINTS.mkdir(exist_ok=True)


# Evaluation function
def evaluate_model(model, loader):
    model.eval()

    actual = []
    predicted = []

    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(predictions.cpu().tolist())

    recalls = recall_score(
        actual,
        predicted,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0
    )

    return {
        "accuracy": float(
            accuracy_score(actual, predicted) * 100
        ),
        "macro_f1": float(
            f1_score(actual, predicted,
                     labels=list(range(num_classes)),
                     average="macro", zero_division=0) * 100
        ),
        "weighted_f1": float(
            f1_score(actual, predicted,
                     average="weighted", zero_division=0) * 100
        ),
        "zero_recall_classes": int(np.sum(recalls == 0))
    }


# Evaluate original model
with open(RESULTS / "baseline_validation.json") as f:
    baseline_metrics = json.load(f)

print("\nBaseline validation results:")

for key, value in baseline_metrics.items():
    print(f"{key}: {value:.4f}")

# Save baseline results
with open(RESULTS / "baseline_validation.json", "w") as f:
    json.dump(baseline_metrics, f, indent=4)

print("Baseline evaluation saved successfully!\n\n\n\n\n")


import copy
import random
import time
from torch import optim

# Reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# Calculate class weights using training data only
class_counts = np.bincount(
    train_df["label"].astype(int),
    minlength=num_classes
)

assert np.all(class_counts > 0)

weights = 1.0 / np.sqrt(class_counts)
weights = weights / weights.mean()

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)

# Save class distribution
pd.DataFrame({
    "breed": class_names,
    "count": class_counts,
    "weight": weights
}).to_csv(
    RESULTS / "A2_sampler_class_distribution.csv",
    index=False
)

# Preserve the original model
weighted_model = copy.deepcopy(model).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    weighted_model.parameters(),
    lr=0.00001
)
from torch.utils.data import WeightedRandomSampler

sample_weights = weights[
    train_df["label"].to_numpy(dtype=int)
]

sampler = WeightedRandomSampler(
    weights=torch.tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_dataset),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    sampler=sampler,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

NUM_EPOCHS = 3
best_f1 = -1
history = []

# Mixed precision for faster GPU training
scaler = torch.amp.GradScaler("cuda")

print("\nStarting Experiment A2")

for epoch in range(NUM_EPOCHS):

    start_time = time.time()

    weighted_model.train()

    running_loss = 0
    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            outputs = weighted_model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    # Validation
    metrics = evaluate_model(
        weighted_model,
        val_loader
    )

    record = {
        "epoch": epoch + 1,
        "train_loss": running_loss / len(train_loader),
        "train_accuracy": 100 * correct / total,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_weighted_f1": metrics["weighted_f1"],
        "zero_recall_classes": metrics["zero_recall_classes"],
        "runtime_seconds": time.time() - start_time
    }

    history.append(record)

    print("\nEpoch results:")
    print(json.dumps(record, indent=4))

    # Save best checkpoint
    if metrics["macro_f1"] > best_f1:

        best_f1 = metrics["macro_f1"]

        torch.save(
            weighted_model.state_dict(),
            CHECKPOINTS / "A2_sampler_best.pth"
        )

        print("Best checkpoint saved!")

    # Save results after every epoch
    pd.DataFrame(history).to_csv(
        RESULTS / "A2_sampler_history.csv",
        index=False
    )

print("\nExperiment A2 completed!")
print("Baseline macro F1:", baseline_metrics["macro_f1"])
print("Optimized macro F1:", best_f1)
print("Difference:", best_f1 - baseline_metrics["macro_f1"])
