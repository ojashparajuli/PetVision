import torch
import torch.nn as nn
from torchvision import models, transforms
import json
from pathlib import Path
from PIL import Image, ImageOps

# Define project and cat model directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "cats"

# Select GPU or CPU
device = torch.device(
    "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
)

# Load cat breed names
with open(MODEL_DIR / "class_names.json", "r") as file:
    class_names = json.load(file)

# Load model configuration
with open(MODEL_DIR / "model_config.json", "r") as file:
    config = json.load(file)

# Initialize ResNet-18
model = models.resnet18(weights=None)

# Replace the final classification layer
model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

# Load trained cat model weights
model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=device,
        weights_only=True
    )
)

# Move model to device
model = model.to(device)

# Set model to evaluation mode
model.eval()

print("Cat model loaded successfully!")
print("Device:", device)
print("Number of breeds:", len(class_names))

# Define image preprocessing
inference_transform = transforms.Compose([
    transforms.Resize(tuple(config["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=config["mean"],
        std=config["std"]
    )
])


def predict_breed(image_path, top_k=3):

    # Open image and convert to RGB
    if isinstance(image_path, Image.Image):
      image = image_path.convert("RGB")
    else:
      image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    # Preprocess the image
    image_tensor = inference_transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Perform prediction
    with torch.inference_mode():

        outputs = model(image_tensor)

        # Convert logits into probabilities
        probabilities = torch.softmax(outputs, dim=1)

        # Get top 3 predictions
        scores, indices = torch.topk(
            probabilities, top_k, dim=1
        )

    # Store predictions
    predictions = []

    for score, index in zip(scores[0], indices[0]):

        predictions.append({
            "breed": class_names[index.item()],
            "confidence": score.item() * 100
        })

    return predictions


# Test the cat classifier
if __name__ == "__main__":

    image_path = BASE_DIR / "test_images" / "guess_cat1.jpg"

    predictions = predict_breed(image_path)

    print("\nTop 3 Cat Breed Predictions:")

    for prediction in predictions:
        print(
            f"{prediction['breed']}: "
            f"{prediction['confidence']:.2f}%"
        )