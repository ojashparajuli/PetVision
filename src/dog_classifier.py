import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
from PIL import Image, ImageOps
import json
import sys

# Define the model directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "dogs"

# Select GPU if available
device = torch.device(
    "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
)

# Load dog breed names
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

# Load our trained model weights
model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=device,
        weights_only=True
    )
)

# Move model to the selected device
model = model.to(device)

# Set model to evaluation mode
model.eval()

# Apply the same preprocessing used during training
inference_transform = transforms.Compose([
    transforms.Resize(tuple(config["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=config["mean"],
        std=config["std"]
    )
])

# Function to predict dog breeds
def predict_dog_breed(image_path, top_k=3):

    # Open image and convert to RGB
    if isinstance(image_path, Image.Image):
        image = image_path.convert("RGB")
    else:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    # Preprocess the image
    image_tensor = inference_transform(image)

    # Add batch dimension and move to device
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Make predictions without calculating gradients
    with torch.inference_mode():
        outputs = model(image_tensor)

        # Convert logits into probabilities
        probabilities = torch.softmax(outputs, dim=1)

        # Get the top predictions
        scores, indices = torch.topk(
            probabilities, top_k, dim=1
        )

    predictions = []

    # Store breed names and confidence scores
    for score, index in zip(scores[0], indices[0]):
        predictions.append({
            "breed": class_names[index.item()],
            "confidence": score.item() * 100
        })

    return predictions


# Test the classifier
if __name__ == "__main__":

    print("Dog model loaded successfully!")
    print("Device:", device)
    print("Number of breeds:", len(class_names))

    image_path = sys.argv[1]

    predictions = predict_dog_breed(image_path)

    print("\nTop 3 Predictions:")

    for prediction in predictions:
        print(
            f"{prediction['breed']}: "
            f"{prediction['confidence']:.2f}%"
        )