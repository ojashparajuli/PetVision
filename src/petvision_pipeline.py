"""Framework-independent detection and breed-classification pipeline.

NumPy inputs are OpenCV BGR uint8 images; PIL inputs are RGB-converted. Breed
predictions always use original-image crops, regardless of the YOLO input.
"""

from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import math
import time
import copy

import cv2
import numpy as np
from PIL import Image

from src.detection.yolo_detector import YOLODetector
from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer, Enhancement
from src.preprocessing.adaptive_enhancer_v2 import AdaptiveEnhancerV2, EnhancementV2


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
        # The pipeline never writes to this array (the enhancer and the
        # detector each receive their own copy), so avoid a full-image copy.
        pixels = image if image.flags.c_contiguous else np.ascontiguousarray(image)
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
                 adaptive_enhancement=True, rejection_policy=None, model_root=None,
                 enhancement_policy="v1", detector_device=None,
                 classifier_device=None, classifier_model_paths=None):
        self.rejection_policy = copy.deepcopy(rejection_policy)
        self.model_root = Path(model_root) if model_root is not None else PROJECT_ROOT / "models"
        self.classifier_device = classifier_device
        self.classifier_model_paths = {
            species: Path(path) for species, path in (classifier_model_paths or {}).items()
        }
        if rejection_policy is not None:
            from src.rejection import validate_policy
            validate_policy(rejection_policy)
        if not isinstance(adaptive_enhancement, bool):
            raise ValueError("adaptive_enhancement must be a bool")
        if not isinstance(detection_confidence, (int, float)) or \
                isinstance(detection_confidence, bool) or \
                not math.isfinite(detection_confidence) or \
                not 0 < detection_confidence < 1:
            raise ValueError("detection_confidence must be between 0 and 1")
        if enhancement_policy not in ("v1", "v2"):
            raise ValueError("enhancement_policy must be 'v1' or 'v2'")

        model_path = Path(detector_model_path or self.model_root / "yolo11n.pt")
        context = (self.rejection_policy or {}).get("context")
        if context:
            from src.breed_classifier import file_sha256
            if context.get("detector_sha256") != file_sha256(model_path):
                raise ValueError("Rejection policy detector checkpoint mismatch")
            if context.get("detector_confidence") != detection_confidence:
                raise ValueError("Rejection policy detector confidence mismatch")
            if context.get("adaptive") != adaptive_enhancement:
                raise ValueError("Rejection policy enhancement mode mismatch")
            if detector_device is not None and detector_device != context.get("device"):
                raise ValueError("Rejection policy detector device mismatch")
        if detector is None:
            if not model_path.is_file():
                raise ModelLoadError(f"YOLO checkpoint is missing: {model_path}")
            try:
                detector_kwargs = {"confidence": detection_confidence}
                selected_device = context.get("device") if context else detector_device
                if selected_device is not None:
                    detector_kwargs["device"] = selected_device
                detector = YOLODetector(model_path, **detector_kwargs)
            except Exception as exc:
                raise ModelLoadError(f"Could not load YOLO checkpoint: {model_path}") from exc

        self.detector = detector
        if enhancer is not None:
            self.enhancer = enhancer
        elif enhancement_policy == "v2":
            self.enhancer = AdaptiveEnhancerV2()
        else:
            self.enhancer = AdaptiveEnhancer()
        self.adaptive_enhancement = adaptive_enhancement
        self.enhancement_policy = enhancement_policy
        self._classifiers = dict(classifiers) if classifiers is not None else {}
        if context:
            if getattr(detector, "settings", None) != context.get("detector_settings"):
                raise ValueError("Rejection policy detector settings mismatch")
            if context.get("enhancement_policy", enhancement_policy) != enhancement_policy:
                raise ValueError("Rejection policy enhancement policy mismatch")
            if asdict(self.enhancer.thresholds) != context.get("enhancement_thresholds"):
                raise ValueError("Rejection policy enhancement thresholds mismatch")

    def _classifier_for(self, species):
        if species not in self._classifiers:
            module_name, function_name, folder = CLASSIFIER_MODULES[species]
            configured = Path(self.classifier_model_paths.get(
                species, self.model_root / folder))
            # Accept either a model folder (uses best_model.pth) or a specific
            # checkpoint file whose class_names/model_config sit beside it.
            if configured.suffix == ".pth":
                checkpoint, model_dir = configured, configured.parent
            else:
                checkpoint, model_dir = configured / "best_model.pth", configured
            for path in (checkpoint, model_dir / "class_names.json",
                         model_dir / "model_config.json"):
                if not path.is_file():
                    raise ModelLoadError(f"{species} classifier file is missing: {path}")
            try:
                if (self.rejection_policy is not None or
                        self.classifier_device is not None or
                        species in self.classifier_model_paths or
                        self.model_root != PROJECT_ROOT / "models"):
                    from src.breed_classifier import ResNetBreedClassifier
                    self._classifiers[species] = ResNetBreedClassifier(
                        checkpoint, model_dir / "class_names.json",
                        model_dir / "model_config.json",
                        device=self.classifier_device or
                        (self.rejection_policy or {}).get("context", {}).get("device", "auto"))
                else:
                    self._classifiers[species] = getattr(
                        import_module(module_name), function_name)
            except Exception as exc:
                raise ModelLoadError(
                    f"Could not load {species} classifier from {model_dir}") from exc
        classifier = self._classifiers[species]
        context = (self.rejection_policy or {}).get("context")
        if context:
            metadata = getattr(classifier, "metadata", {})
            expected_hashes = context.get("models", {}).get(species, {})
            actual_hashes = metadata.get("sha256", {})
            if isinstance(expected_hashes, dict):
                hashes_match = all(actual_hashes.get(name) == value
                                   for name, value in expected_hashes.items())
            else:
                hashes_match = actual_hashes == expected_hashes
            if not hashes_match or \
                    metadata.get("class_names") != context.get("class_names", {}).get(species) or \
                    metadata.get("effective_config") != context.get("preprocessing", {}).get(species):
                raise ModelLoadError("Rejection policy classifier provenance mismatch")
        return classifier

    def predict(self, image, *, adaptive_enhancement=None, measure_quality=True,
                enhancement_policy=None, return_enhanced_image=False):
        """Return image quality, enhancement, timing, and every pet prediction.

        A missing detector model raises ``ModelLoadError`` at construction.
        A breed-model or inference failure is recorded on its detection and
        does not discard other animals.

        ``measure_quality=False`` skips diagnostic measurement when enhancement
        is disabled and returns ``image_quality=None``. Adaptive mode always
        measures quality because the frozen policy needs it.

        ``return_enhanced_image=True`` adds ``enhanced_image`` (the BGR array
        the detector saw) to the result, so callers that display it do not
        have to run the enhancement a second time. It is not JSON-serializable;
        pop it before serializing the result.
        """
        start = time.perf_counter()
        if not isinstance(return_enhanced_image, bool):
            raise ValueError("return_enhanced_image must be a bool")
        enabled = self.adaptive_enhancement if adaptive_enhancement is None \
            else adaptive_enhancement
        if not isinstance(enabled, bool):
            raise ValueError("adaptive_enhancement must be a bool")
        context = (self.rejection_policy or {}).get("context")
        if context and enabled != context.get("adaptive"):
            raise ValueError("Per-call enhancement differs from rejection policy")
        if not isinstance(measure_quality, bool):
            raise ValueError("measure_quality must be a bool")
        policy = self.enhancement_policy if enhancement_policy is None \
            else enhancement_policy
        if policy not in ("v1", "v2"):
            raise ValueError("enhancement_policy must be 'v1' or 'v2'")
        if context and context.get("enhancement_policy", self.enhancement_policy) != policy:
            raise ValueError("Per-call enhancement policy differs from rejection policy")
        if enhancement_policy is not None and enhancement_policy != self.enhancement_policy:
            if self.enhancer.__class__ not in (AdaptiveEnhancer, AdaptiveEnhancerV2):
                # Silently running the custom enhancer would report a policy
                # that was never applied.
                raise ValueError("enhancement_policy cannot be changed per call "
                                 "when a custom enhancer is injected")
            enhancer = AdaptiveEnhancerV2() if policy == "v2" else AdaptiveEnhancer()
        else:
            enhancer = self.enhancer
        original = _bgr_image(image)

        try:
            if enabled:
                enhanced = enhancer.process(original)
                selected = enhanced.image
                quality = enhanced.measurements
                action = enhanced.action.value
            else:
                selected = original
                quality = enhancer.analyzer.measure(original) if measure_quality else None
                action = Enhancement.NONE.value
        except (TypeError, ValueError) as exc:
            raise InvalidImageError(f"Could not assess image quality: {exc}") from exc

        detections = []
        height, width = original.shape[:2]
        # Some detector implementations may modify their input array. Keep
        # the working original intact for aligned breed crops in both modes,
        # and keep a returned enhanced image intact for the caller. A fresh
        # array produced by the enhancer is private and needs no extra copy.
        if return_enhanced_image or np.may_share_memory(selected, original):
            detector_input = selected.copy()
        else:
            detector_input = selected
        try:
            raw_detections = list(self.detector.detect(detector_input))
            checked = [(raw, _detection_fields(raw, width, height)) for raw in raw_detections]
        except Exception as exc:
            if self.rejection_policy is None:
                raise
            failed = {"state": "execution_error", "detections": [],
                      "execution_error": str(exc), "enhancement_action": action,
                      "adaptive_enhancement_enabled": enabled,
                      "image_quality": asdict(quality) if quality is not None else None,
                      "processing_time_ms": (time.perf_counter() - start) * 1000}
            if return_enhanced_image:
                failed["enhanced_image"] = selected
            return failed
        for raw, (species, detection_confidence, bbox) in checked:
            x1, y1, x2, y2 = bbox
            crop = original[y1:y2, x1:x2]
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

            item = {"species": species,
                    "detection_confidence": detection_confidence,
                    "bbox": bbox,
                    "breed_predictions": []}
            try:
                classifier = self._classifier_for(species)
                if self.rejection_policy is None:
                    predictions = classifier(pil_crop, top_k=3)
                else:
                    from src.rejection import evidence_scores, decide
                    evidence = classifier.predict_evidence(pil_crop, top_k=3)
                    predictions = evidence["predictions"]
                    item["evidence"] = {"logits": evidence["logits"],
                                        "scores": evidence_scores(evidence["logits"], detection_confidence)}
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
                if self.rejection_policy is not None:
                    item.update(decide(item["evidence"]["scores"], species, self.rejection_policy))
                    item["candidate_breed_predictions"] = item["breed_predictions"]
                    if item["state"] == "rejected":
                        item["breed_predictions"] = []
            except ModelLoadError as exc:
                item["breed_predictions"] = []
                item["classification_error"] = str(exc)
                item["classification_error_type"] = "model_load_error"
            except Exception as exc:
                item["breed_predictions"] = []
                item["classification_error"] = str(exc)
                item["classification_error_type"] = "inference_error"
            if self.rejection_policy is not None and "classification_error" in item:
                item.update(state="execution_error", rejection_reasons=[])
            detections.append(item)

        result = {"image_quality": asdict(quality) if quality is not None else None,
                "enhancement_action": action,
                "adaptive_enhancement_enabled": enabled,
                "enhancement_policy": policy,
                "detections": detections,
                "processing_time_ms": (time.perf_counter() - start) * 1000}
        if self.rejection_policy is not None:
            states = {item["state"] for item in detections}
            result["state"] = ("execution_error" if "execution_error" in states else
                               "accepted" if "accepted" in states else
                               "rejected" if detections else "no_detection")
        if return_enhanced_image:
            result["enhanced_image"] = selected
        return result
