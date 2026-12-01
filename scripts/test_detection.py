import sys
from pathlib import Path

import cv2

from src.detection.yolo_detector import YOLODetector


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.test_detection <image_path>")
        return

    image_path = sys.argv[1]

    detector = YOLODetector()
    detections = detector.detect(image_path)

    output_dir = Path("runs/test_detection") / Path(image_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Total animals detected: {len(detections)}")

    for i, detection in enumerate(detections):
        species = detection["species"]
        confidence = detection["confidence"]
        bbox = detection["bbox"]

        print(f"\nAnimal {i + 1}: {species}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Bounding box: {bbox}")

        crop_path = output_dir / f"{species}_{i}.jpg"

        if cv2.imwrite(str(crop_path), detection["crop"]):
            print(f"Crop saved to: {crop_path}")
        else:
            print(f"Failed to save: {crop_path}")


if __name__ == "__main__":
    main()