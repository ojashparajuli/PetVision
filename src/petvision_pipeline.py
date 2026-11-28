"""Framework-independent detection and breed-classification pipeline.

NumPy inputs are OpenCV BGR uint8 images; PIL inputs are RGB-converted. Breed
predictions always use original-image crops, regardless of the YOLO input.
"""

from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import math
import time

import cv2
import numpy as np
from PIL import Image

from src.detection.yolo_detector import YOLODetector
from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer, Enhancement


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_MODULES = {
    "cat": ("src.cat_classifier", "predict_breed", "cats"),
    "dog": ("src.dog_classifier", "predict_dog_breed", "dogs"),
}


class InvalidImageError(ValueError):
    """The input cannot be used as a color image."""


class ModelLoadError(RuntimeError):
    """A required detector or breed model is missing or cannot be loaded."""


class DetectionError(RuntimeError):
    """The detector returned an unusable detection."""


def _bgr_image(image):
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise InvalidImageError(f"Image file does not exist: {path}")
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None:
            raise InvalidImageError(f"Could not decode image: {path}")
    elif isinstance(image, Image.Image):
        pixels = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    elif isinstance(image, np.ndarray):
        pixels = image.copy()
    else:
        raise InvalidImageError("Expected an image path, PIL image, or BGR NumPy array")

    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise InvalidImageError("Expected a uint8 image with three BGR color channels")
    if min(pixels.shape[:2]) < 8:
        raise InvalidImageError("Image must be at least 8 pixels on each side")
    return pixels


def _detection_fields(detection, width, height):
    try:
        species = detection["species"]
        confidence = float(detection["confidence"])
        bbox = detection["bbox"]
        if species not in CLASSIFIER_MODULES or not math.isfinite(confidence) \
                or not 0 <= confidence <= 1 or len(bbox) != 4 \
                or any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
                       for v in bbox):
            raise ValueError("invalid species, confidence, or box")
        x1, y1, x2, y2 = map(int, bbox)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("box is outside the image or empty")
    except (KeyError, TypeError, ValueError) as exc:
        raise DetectionError(f"Invalid detector output: {detection!r}") from exc
    return species, confidence, [x1, y1, x2, y2]


class PetVisionPipeline:
    """Load the detector once, then reuse breed models across predictions.

    Breed models load lazily when their species is first detected. Supplying
    ``detector`` and ``classifiers`` supports testing or application injection.
    """

    def __init__(self, *, detector=None, enhancer=None, classifiers=None,
                 detector_model_path=None, detection_confidence=0.25,
                 adaptive_enhancement=True, detector_device=None,
                 classifier_device=None, classifier_model_paths=None):
        if not isinstance(adaptive_enhancement, bool):
            raise ValueError("adaptive_enhancement must be a bool")
        if not isinstance(detection_confidence, (int, float)) or \
                isinstance(detection_confidence, bool) or \
                not math.isfinite(detection_confidence) or \
                not 0 < detection_confidence < 1:
            raise ValueError("detection_confidence must be between 0 and 1")

        model_path = Path(detector_model_path or PROJECT_ROOT / "models/yolo11n.pt")
        if detector is None:
            if not model_path.is_file():
                raise ModelLoadError(f"YOLO checkpoint is missing: {model_path}")
            try:
                detector_kwargs = {"confidence": detection_confidence}
                if detector_device is not None:
                    detector_kwargs["device"] = detector_device
                detector = YOLODetector(model_path, **detector_kwargs)
            except Exception as exc:
                raise ModelLoadError(f"Could not load YOLO checkpoint: {model_path}") from exc

        self.detector = detector
        self.enhancer = enhancer if enhancer is not None else AdaptiveEnhancer()
        self.adaptive_enhancement = adaptive_enhancement
        self.classifier_device = classifier_device
        self.classifier_model_paths = dict(classifier_model_paths or {})
        self._classifiers = dict(classifiers) if classifiers is not None else {}

    def _classifier_for(self, species):
        if species not in self._classifiers:
            model_dir = Path(self.classifier_model_paths.get(
                species, PROJECT_ROOT / "models" / CLASSIFIER_MODULES[species][2]))
            if self.classifier_device is not None:
                try:
                    from src.breed_classifier import ResNetBreedClassifier
                    self._classifiers[species] = ResNetBreedClassifier(
                        model_dir / "best_model.pth",
                        model_dir / "class_names.json",
                        model_dir / "model_config.json",
                        device=self.classifier_device,
                    )
                    return self._classifiers[species]
                except Exception as exc:
                    raise ModelLoadError(
                        f"Could not load {species} classifier from {model_dir}") from exc
            module_name, function_name, folder = CLASSIFIER_MODULES[species]
            for name in ("best_model.pth", "class_names.json", "model_config.json"):
                path = model_dir / name
                if not path.is_file():
                    raise ModelLoadError(f"{species} classifier file is missing: {path}")
            try:
                self._classifiers[species] = getattr(
                    import_module(module_name), function_name)
            except Exception as exc:
                raise ModelLoadError(
                    f"Could not load {species} classifier from {model_dir}") from exc
        return self._classifiers[species]

    def predict(self, image, *, adaptive_enhancement=None, measure_quality=True):
        """Return image quality, enhancement, timing, and every pet prediction.

        A missing detector model raises ``ModelLoadError`` at construction.
        A breed-model or inference failure is recorded on its detection and
        does not discard other animals.

        ``measure_quality=False`` skips diagnostic measurement when enhancement
        is disabled and returns ``image_quality=None``. Adaptive mode always
        measures quality because the frozen policy needs it.
        """
        start = time.perf_counter()
        enabled = self.adaptive_enhancement if adaptive_enhancement is None \
            else adaptive_enhancement
        if not isinstance(enabled, bool):
            raise ValueError("adaptive_enhancement must be a bool")
        if not isinstance(measure_quality, bool):
            raise ValueError("measure_quality must be a bool")
        original = _bgr_image(image)

        try:
            if enabled:
                enhanced = self.enhancer.process(original)
                selected = enhanced.image
                quality = enhanced.measurements
                action = enhanced.action.value
            else:
                selected = original
                quality = self.enhancer.analyzer.measure(original) if measure_quality else None
                action = Enhancement.NONE.value
        except (TypeError, ValueError) as exc:
            raise InvalidImageError(f"Could not assess image quality: {exc}") from exc

        detections = []
        height, width = original.shape[:2]
        # Some detector implementations may modify their input array. Keep
        # the working original intact for aligned breed crops in both modes.
        for raw in self.detector.detect(selected.copy()):
            species, detection_confidence, bbox = _detection_fields(raw, width, height)
            x1, y1, x2, y2 = bbox
            crop = original[y1:y2, x1:x2]
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

            item = {"species": species,
                    "detection_confidence": detection_confidence,
                    "bbox": bbox,
                    "breed_predictions": []}
            try:
                classifier = self._classifier_for(species)
                predictions = classifier(pil_crop, top_k=3)
                if len(predictions) != 3:
                    raise ValueError("classifier did not return three breeds")
                for prediction in predictions:
                    score = float(prediction["confidence"])
                    if not math.isfinite(score) or not 0 <= score <= 100:
                        raise ValueError("classifier confidence is invalid")
                    item["breed_predictions"].append({
                        "breed": str(prediction["breed"]),
                        "confidence_percent": score,
                    })
            except ModelLoadError as exc:
                item["breed_predictions"] = []
                item["classification_error"] = str(exc)
                item["classification_error_type"] = "model_load_error"
            except Exception as exc:
                item["breed_predictions"] = []
                item["classification_error"] = str(exc)
                item["classification_error_type"] = "inference_error"
            detections.append(item)

        return {"image_quality": asdict(quality) if quality is not None else None,
                "enhancement_action": action,
                "adaptive_enhancement_enabled": enabled,
                "detections": detections,
                "processing_time_ms": (time.perf_counter() - start) * 1000}
