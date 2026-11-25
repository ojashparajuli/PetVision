from ultralytics import YOLO
import cv2
from pathlib import Path

# Load pretrained YOLO model
model = YOLO("models/yolo11n.pt")

# Create directory for cropped animals
crop_dir = Path("runs/crops")
crop_dir.mkdir(parents=True, exist_ok=True)

# Detect cats and dogs
results = model.predict(
    source="data/samples/test.jpg",
    device=0,
    classes=[15, 16],
    conf=0.25,
    save=True
)

# Extract detection information and crop animals
for result in results:
    image = result.orig_img

    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        confidence = box.conf.item()
        class_name = model.names[class_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        print(f"Animal: {class_name}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Bounding box: {[x1, y1, x2, y2]}")

        # Crop the detected animal
        cropped_image = image[y1:y2, x1:x2]

        # Save cropped image
        crop_path = crop_dir / f"{class_name}_{i}.jpg"

        if cv2.imwrite(str(crop_path), cropped_image):
            print(f"Crop saved to: {crop_path}")
        else:
            print("Failed to save cropped image")
