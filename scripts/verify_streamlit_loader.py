"""Smoke-test the Streamlit loader and its device-keyed pipeline resource."""

import json
import os
from pathlib import Path

os.environ["PETVISION_DETECTOR_CHECKPOINT"] = r"C:\Users\crisu\Desktop\PetVision\models\yolo11n.pt"
os.environ["PETVISION_CAT_CHECKPOINT"] = r"C:\Users\crisu\Desktop\PetVision\models\cats\best_model.pth"
os.environ["PETVISION_DOG_CHECKPOINT"] = r"C:\Users\crisu\Desktop\PetVision\models\dogs\best_model.pth"

import app


def main():
    paths = app.model_paths()
    device = app.resolve_device("Auto")
    args = (0.25, str(paths["detector"]), str(paths["cat"]), str(paths["dog"]), "Standard", False, device)
    first = app.load_pipeline(*args)
    second = app.load_pipeline(*args)
    result = first.predict(Path(r"C:\Users\crisu\Desktop\PetVision\test_images\guess_cat.jpg"),
                           adaptive_enhancement=False)
    print(json.dumps({
        "same_cached_object": first is second,
        "detector_device": str(first.detector.device),
        "classifier_device": first.classifier_device,
        "inference_device": app.device_description(device),
        "detector_checkpoint": str(app.model_paths()["detector"]),
        "detections": len(result["detections"]),
        "has_three_breed_predictions": all(
            len(item["breed_predictions"]) == 3 for item in result["detections"]),
        "processing_time_ms": result["processing_time_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
