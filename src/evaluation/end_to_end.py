"""Three paired approaches on decoded images; all detections remain auditable."""

import math
import time

import cv2
from PIL import Image
import torch

from src.petvision_pipeline import _detection_fields


ARMS = {"A": "oracle_species_full_image", "B": "standard_yolo_original_crop",
        "C": "adaptive_yolo_original_crop"}


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_detection(detections, width, height):
    """Confidence descending, area descending, coordinates then species ascending.

    Invalid output is an execution error, not something to quietly filter out.
    No truth label or breed prediction participates in selection.
    """
    def key(index):
        item = detections[index]
        species, confidence, box = _detection_fields({
            "species": item["species"], "confidence": item["detection_confidence"],
            "bbox": item["bbox"]}, width, height)
        area = (box[2] - box[0]) * (box[3] - box[1])
        return -confidence, -area, tuple(box), species
    return min(range(len(detections)), key=key) if detections else None


def validate_predictions(predictions, names):
    if not isinstance(predictions, list) or len(predictions) != 3:
        raise ValueError("Expected exactly three breed predictions")
    labels, scores = [], []
    for item in predictions:
        label, score = item["breed"], float(item["confidence_percent"])
        if label not in names or not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError("Invalid breed label or confidence")
        labels.append(label)
        scores.append(score)
    if len(set(labels)) != 3 or scores != sorted(scores, reverse=True) or sum(scores) > 100.0001:
        raise ValueError("Top-three labels/scores are duplicate, unsorted or invalid")


def predict_arm(arm, image, truth, pipeline, classifiers, class_names, device):
    """Never discard an image. Errors are serialized and invalidate a real run."""
    row = {"image_id": truth["image_id"], "arm": arm, "approach": ARMS[arm],
           "true_species": truth["species"], "true_breed": truth["breed"],
           "predicted_species": None, "breed_predictions": [], "detections": [],
           "selected_detection_index": None, "status": "execution_error",
           "execution_errors": [], "enhancement_action": None, "image_quality": None,
           "detection_completed": False, "latency_ms": None}
    synchronize(device)
    start = time.perf_counter()
    try:
        if arm == "A":
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            raw = classifiers[truth["species"]](rgb, top_k=3)
            row["predicted_species"] = truth["species"]
            row["breed_predictions"] = [{"breed": p["breed"], "confidence_percent": p["confidence"]}
                                        for p in raw]
            validate_predictions(row["breed_predictions"], class_names[truth["species"]])
            row["status"] = "classified"
        else:
            result = pipeline.predict(image, adaptive_enhancement=arm == "C", measure_quality=False)
            row.update(detections=result["detections"], detection_completed=True,
                       enhancement_action=result["enhancement_action"], image_quality=result["image_quality"])
            selected = select_detection(row["detections"], image.shape[1], image.shape[0])
            row["selected_detection_index"] = selected
            for index, detection in enumerate(row["detections"]):
                if detection.get("classification_error"):
                    row["execution_errors"].append({"detection_index": index,
                        "type": detection.get("classification_error_type", "inference_error"),
                        "message": detection["classification_error"]})
                else:
                    validate_predictions(detection["breed_predictions"], class_names[detection["species"]])
            if selected is None:
                row["status"] = "no_detection"
            else:
                chosen = row["detections"][selected]
                row["predicted_species"] = chosen["species"]
                row["breed_predictions"] = chosen["breed_predictions"]
                row["status"] = ("classification_failure" if chosen.get("classification_error")
                                 else "classified" if chosen["species"] == truth["species"]
                                 else "wrong_species")
    except Exception as exc:
        row["status"] = "execution_error"
        row["breed_predictions"] = []
        row["execution_errors"].append({"type": type(exc).__name__, "message": str(exc)})
    finally:
        synchronize(device)
        row["latency_ms"] = (time.perf_counter() - start) * 1000
    species_correct = row["predicted_species"] == truth["species"]
    predictions = [p["breed"] for p in row["breed_predictions"]]
    row["top1_correct"] = species_correct and truth["breed"] in predictions[:1]
    row["top3_correct"] = species_correct and truth["breed"] in predictions[:3]
    row["species_correct"] = species_correct if arm != "A" else None
    return row


def warmup(pipeline, classifiers, class_names, device, iterations=3):
    """Use synthetic pixels, exercise BOTH classifiers even if YOLO finds no pets."""
    import numpy as np
    if type(iterations) is not int or iterations < 1:
        raise ValueError("At least one warmup iteration is required")
    image = np.random.default_rng(2026).integers(0, 256, (640, 640, 3), dtype=np.uint8)
    for _ in range(iterations):
        for species in ("dog", "cat"):
            truth = {"image_id": "warmup", "species": species, "breed": class_names[species][0]}
            row = predict_arm("A", image, truth, pipeline, classifiers, class_names, device)
            if row["execution_errors"]:
                raise RuntimeError(f"Classifier warmup failed: {row['execution_errors']}")
        for arm in ("B", "C"):
            row = predict_arm(arm, image, truth, pipeline, classifiers, class_names, device)
            if row["execution_errors"]:
                raise RuntimeError(f"Pipeline warmup failed: {row['execution_errors']}")
    synchronize(device)
