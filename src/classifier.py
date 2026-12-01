import torch
import torch.nn as nn
from torchvision import models, transforms
import json
from pathlib import Path
from PIL import Image

# Locate model files
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load breed names
with open(MODEL_DIR / "class_names.json", "r") as file:
    class_names = json.load(file)

# Load configuration
with open(MODEL_DIR / "model_config.json", "r") as file:
    config = json.load(file)

# Recreate model architecture
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    config["num_classes"]
)

# Load trained weights
model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

print("Model loaded successfully!")
print("Device:", device)
print("Number of breeds:", len(class_names))

# Image preprocessing for inference
inference_transform = transforms.Compose([
    transforms.Resize(tuple(config["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=config["mean"],
        std=config["std"]
    )
])

def predict_breed(image_path, top_k=3):

    # Open the image
    image = Image.open(image_path).convert("RGB")

    # Preprocess the image
    image_tensor = inference_transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    # Move image to device
    image_tensor = image_tensor.to(device)

    # Perform inference
    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        scores, indices = torch.topk(
            probabilities, top_k, dim=1
        )

    predictions = []

    for score, index in zip(scores[0], indices[0]):

        predictions.append({
            "breed": class_names[index.item()],
            "confidence": score.item() * 100
        })

    return predictions

if __name__ == "__main__":

    image_path = BASE_DIR / "test_images" / "guess1S.jpeg"

    predictions = predict_breed(image_path)

    print("\nTop 3 Predictions:")

    for prediction in predictions:
        print(
            f"{prediction['breed']}: "
            f"{prediction['confidence']:.2f}%"
        )

