from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


class YOLODetector:

    def __init__(self, model_path="models/yolo11n.pt", confidence=0.25):
        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.device = 0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"

    def detect(self, image):
        results = self.model.predict(
            source=image,
            device=self.device,
            classes=[15, 16],
            conf=self.confidence,
            verbose=False
        )

        detections = []

        for result in results:
            original_image = result.orig_img
            height, width = original_image.shape[:2]

            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = self.model.names[class_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Keep coordinates within image boundaries
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                # Skip invalid bounding boxes
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = original_image[y1:y2, x1:x2].copy()

                detections.append({
                    "species": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                    "crop": crop
                })

        return detections


if __name__ == "__main__":
    detector = YOLODetector()

    detections = detector.detect("data/samples/test.jpg")

    crop_dir = Path("runs/crops")
    crop_dir.mkdir(parents=True, exist_ok=True)

    print(f"Total animals detected: {len(detections)}")

    for i, detection in enumerate(detections):
        print(f"Animal: {detection['species']}")
        print(f"Confidence: {detection['confidence']:.2%}")
        print(f"Bounding box: {detection['bbox']}")

        crop_path = crop_dir / f"{detection['species']}_{i}.jpg"
        if cv2.imwrite(str(crop_path), detection["crop"]):
            print(f"Crop saved to: {crop_path}")
        else:
            print(f"Failed to save: {crop_path}")