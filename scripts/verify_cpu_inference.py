"""Run a small, real CPU-only smoke test against existing PetVision artifacts."""

import json
from pathlib import Path

from src.petvision_pipeline import PetVisionPipeline


def main():
    root = Path(r"C:\Users\crisu\Desktop\PetVision")
    pipeline = PetVisionPipeline(
        detector_model_path=root / "models/yolo11n.pt",
        detector_device="cpu",
        classifier_device="cpu",
        classifier_model_paths={"cat": root / "models/cats", "dog": root / "models/dogs"},
    )
    cases = [
        ("single_dog", root / "test_images/guess.jpeg", False),
        ("single_cat", root / "test_images/guess_cat.jpg", False),
        ("multiple_pets", root / "data/samples/multiple_pets.png", False),
        ("no_pets", root / "data/coco_external/images/000000232088.jpg", False),
        ("poor_quality", root / "data/degraded/cat_low_contrast.png", True),
    ]
    report = {}
    for name, path, adaptive in cases:
        result = pipeline.predict(path, adaptive_enhancement=adaptive)
        report[name] = {
            "detections": [
                {
                    "species": item["species"],
                    "bbox": item["bbox"],
                    "detection_confidence": item["detection_confidence"],
                    "breed_predictions": item["breed_predictions"],
                    "classification_error": item.get("classification_error"),
                }
                for item in result["detections"]
            ],
            "enhancement_action": result["enhancement_action"],
            "quality": result["image_quality"],
            "processing_time_ms": result["processing_time_ms"],
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
