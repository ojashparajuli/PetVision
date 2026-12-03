"""Focused pipeline tests; YOLO and ResNet inference are replaced by fakes."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

import src.petvision_pipeline as pipeline_module
import src.detection.yolo_detector as detector_module
from src.petvision_pipeline import (
    DetectionError, InvalidImageError, ModelLoadError, PetVisionPipeline,
)
from src.preprocessing.adaptive_enhancer import Enhancement
from src.preprocessing.image_quality import ImageQualityAnalyzer


def pet(species, bbox, confidence=0.8):
    return {"species": species, "bbox": bbox, "confidence": confidence}


def predictions(name):
    return [{"breed": f"{name} {i}", "confidence": 75.0 - i}
            for i in range(3)]


class FakeDetector:
    def __init__(self, pets):
        self.pets = pets
        self.images = []

    def detect(self, image):
        self.images.append(image.copy())
        return self.pets


class FakeEnhancer:
    def __init__(self):
        self.analyzer = ImageQualityAnalyzer()
        self.calls = 0

    def process(self, image):
        self.calls += 1
        return SimpleNamespace(image=np.full_like(image, 9),
                               measurements=self.analyzer.measure(image),
                               action=Enhancement.CLAHE)


def test_mixed_pets_route_original_rgb_crops_and_keep_confidences_separate(scene):
    original = scene.copy()
    detector = FakeDetector([pet("cat", [0, 0, 10, 10], 0.91),
                             pet("dog", [20, 10, 40, 30], 0.78)])
    enhancer = FakeEnhancer()
    seen = []

    def classifier(species):
        def predict(crop, top_k):
            assert isinstance(crop, Image.Image)
            assert crop.mode == "RGB" and top_k == 3
            seen.append((species, np.asarray(crop).copy()))
            return predictions(species)
        return predict

    app = PetVisionPipeline(detector=detector, enhancer=enhancer,
                            classifiers={"cat": classifier("cat"),
                                         "dog": classifier("dog")})
    result = app.predict(scene)

    assert enhancer.calls == 1
    assert np.array_equal(detector.images[0], np.full_like(scene, 9))
    assert np.array_equal(scene, original)
    assert [x[0] for x in seen] == ["cat", "dog"]
    assert np.array_equal(seen[0][1], cv2.cvtColor(original[0:10, 0:10],
                                                  cv2.COLOR_BGR2RGB))
    assert np.array_equal(seen[1][1], cv2.cvtColor(original[10:30, 20:40],
                                                  cv2.COLOR_BGR2RGB))
    assert result["enhancement_action"] == "clahe"
    assert result["adaptive_enhancement_enabled"] is True
    assert result["detections"][0] == {
        "species": "cat", "detection_confidence": 0.91,
        "bbox": [0, 0, 10, 10],
        "breed_predictions": [
            {"breed": f"cat {i}", "confidence_percent": 75.0 - i}
            for i in range(3)],
    }
    assert result["detections"][1]["species"] == "dog"
    assert result["image_quality"]["measured_width"] == scene.shape[1]
    assert result["processing_time_ms"] >= 0
    assert "breed" not in result["detections"][0]
    json.dumps(result, allow_nan=False)


def test_no_pets_and_disabled_enhancement_still_measure_quality(scene):
    detector = FakeDetector([])
    enhancer = FakeEnhancer()
    app = PetVisionPipeline(detector=detector, enhancer=enhancer,
                            adaptive_enhancement=False)

    result = app.predict(scene)

    assert result["detections"] == []
    assert result["enhancement_action"] == "none"
    assert result["adaptive_enhancement_enabled"] is False
    assert result["image_quality"]["brightness"] > 0
    assert enhancer.calls == 0
    assert np.array_equal(detector.images[0], scene)

    enabled = app.predict(scene, adaptive_enhancement=True)
    assert enabled["enhancement_action"] == "clahe"
    assert enhancer.calls == 1


def test_path_and_pil_inputs_are_accepted(scene, tmp_path):
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), scene)
    detector = FakeDetector([])
    app = PetVisionPipeline(detector=detector, adaptive_enhancement=False)

    app.predict(path)
    pil = Image.fromarray(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB))
    app.predict(pil)

    assert np.array_equal(detector.images[0], scene)
    assert np.array_equal(detector.images[1], scene)


@pytest.mark.parametrize("bad", [None, np.empty((0, 0, 3), np.uint8),
                                      np.zeros((5, 10, 3), np.uint8),
                                      np.zeros((20, 20), np.uint8),
                                      np.zeros((20, 20, 3), np.float32)])
def test_invalid_images_are_rejected(bad):
    app = PetVisionPipeline(detector=FakeDetector([]))
    with pytest.raises(InvalidImageError):
        app.predict(bad)


def test_missing_or_undecodable_image_is_rejected(tmp_path):
    app = PetVisionPipeline(detector=FakeDetector([]))
    with pytest.raises(InvalidImageError, match="does not exist"):
        app.predict(tmp_path / "missing.jpg")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(InvalidImageError, match="Could not decode"):
        app.predict(bad)


def test_classifier_failure_is_local_to_one_pet(scene):
    detector = FakeDetector([pet("cat", [0, 0, 10, 10]),
                             pet("dog", [10, 10, 30, 30])])

    def fail(crop, top_k):
        raise RuntimeError("classifier failed")

    app = PetVisionPipeline(detector=detector, adaptive_enhancement=False,
                            classifiers={"cat": fail,
                                         "dog": lambda crop, top_k: predictions("dog")})
    result = app.predict(scene)

    assert result["detections"][0]["breed_predictions"] == []
    assert result["detections"][0]["classification_error"] == "classifier failed"
    assert result["detections"][0]["classification_error_type"] == "inference_error"
    assert len(result["detections"][1]["breed_predictions"]) == 3
    json.dumps(result, allow_nan=False)


def test_missing_checkpoint_has_actionable_error(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "PROJECT_ROOT", tmp_path)
    app = PetVisionPipeline(detector=FakeDetector([pet("cat", [0, 0, 10, 10])]))

    result = app.predict(scene)

    assert "cats" in result["detections"][0]["classification_error"]
    assert "best_model.pth" in result["detections"][0]["classification_error"]
    assert result["detections"][0]["classification_error_type"] == "model_load_error"


def test_missing_breed_model_preserves_other_pet_results(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "PROJECT_ROOT", tmp_path)
    detector = FakeDetector([pet("dog", [10, 10, 20, 20]),
                             pet("cat", [0, 0, 10, 10])])
    app = PetVisionPipeline(detector=detector, adaptive_enhancement=False,
                            classifiers={"dog": lambda crop, top_k: predictions("dog")})

    result = app.predict(scene)

    assert len(result["detections"][0]["breed_predictions"]) == 3
    assert result["detections"][1]["breed_predictions"] == []
    assert result["detections"][1]["classification_error_type"] == "model_load_error"
    json.dumps(result, allow_nan=False)


def test_missing_yolo_checkpoint_is_reported_at_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ModelLoadError, match="YOLO checkpoint is missing"):
        PetVisionPipeline()


@pytest.mark.parametrize("available,count,expected", [
    (False, 0, "cpu"), (True, 0, "cpu"), (True, 1, 0),
])
def test_detector_selects_visible_cuda_or_cpu(monkeypatch, available, count, expected):
    monkeypatch.setattr(detector_module.torch.cuda, "is_available",
                        lambda: available)
    monkeypatch.setattr(detector_module.torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(detector_module, "YOLO", lambda path: object())

    detector = detector_module.YOLODetector("unused.pt")

    assert detector.device == expected


def test_default_detector_path_and_instance_are_cwd_independent(
        scene, tmp_path, monkeypatch):
    project = tmp_path / "project"
    model = project / "models/yolo11n.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"placeholder")
    monkeypatch.setattr(pipeline_module, "PROJECT_ROOT", project)
    created = []

    def fake_yolo(path, confidence):
        created.append((path, confidence))
        return FakeDetector([])

    monkeypatch.setattr(pipeline_module, "YOLODetector", fake_yolo)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    app = PetVisionPipeline(adaptive_enhancement=False)

    app.predict(scene)
    app.predict(scene)

    assert created == [(model, 0.25)]
    assert len(app.detector.images) == 2


@pytest.mark.parametrize("adaptive", [False, True])
def test_detector_mutation_cannot_change_original_crop(scene, adaptive):
    original = scene.copy()
    crops = []

    class MutatingDetector:
        def detect(self, image):
            image[:] = 0
            return [pet("cat", [0, 0, 10, 10])]

    def classify(crop, top_k):
        crops.append(np.asarray(crop).copy())
        return predictions("cat")

    app = PetVisionPipeline(detector=MutatingDetector(), enhancer=FakeEnhancer(),
                            classifiers={"cat": classify})
    app.predict(scene, adaptive_enhancement=adaptive)

    expected = cv2.cvtColor(original[0:10, 0:10], cv2.COLOR_BGR2RGB)
    assert np.array_equal(crops[0], expected)
    assert np.array_equal(scene, original)


def test_classifier_loader_is_reused_across_images_and_pets(
        scene, tmp_path, monkeypatch):
    root = tmp_path / "models/cats"
    root.mkdir(parents=True)
    for name in ("best_model.pth", "class_names.json", "model_config.json"):
        (root / name).write_bytes(b"placeholder")
    monkeypatch.setattr(pipeline_module, "PROJECT_ROOT", tmp_path)
    imports = []

    def fake_import(name):
        imports.append(name)
        return SimpleNamespace(predict_breed=lambda crop, top_k: predictions("cat"))

    monkeypatch.setattr(pipeline_module, "import_module", fake_import)
    detector = FakeDetector([pet("cat", [0, 0, 10, 10]),
                             pet("cat", [10, 10, 20, 20])])
    app = PetVisionPipeline(detector=detector, adaptive_enhancement=False)

    assert len(app.predict(scene)["detections"]) == 2
    assert len(app.predict(scene)["detections"]) == 2
    assert imports == ["src.cat_classifier"]
    assert len(detector.images) == 2


@pytest.mark.parametrize("detection", [
    pet("cat", [0, 0, 0, 10]),
    pet("dog", [-1, 0, 10, 10]),
    pet("rabbit", [0, 0, 10, 10]),
    pet("cat", [0, 0, 10, 10], float("nan")),
    pet("cat", [0, 0, 100000, 10]),
    pet("cat", [0, 0, 10, 100000]),
])
def test_invalid_detector_output_is_rejected(scene, detection):
    app = PetVisionPipeline(detector=FakeDetector([detection]),
                            adaptive_enhancement=False)
    with pytest.raises(DetectionError):
        app.predict(scene)


def test_invalid_classifier_result_is_reported(scene):
    app = PetVisionPipeline(
        detector=FakeDetector([pet("cat", [0, 0, 10, 10])]),
        adaptive_enhancement=False,
        classifiers={"cat": lambda crop, top_k: [
            {"breed": "X", "confidence": 200.0},
            {"breed": "Y", "confidence": 0.0},
            {"breed": "Z", "confidence": 0.0},
        ]})
    result = app.predict(scene)
    assert result["detections"][0]["breed_predictions"] == []
    assert "confidence" in result["detections"][0]["classification_error"]


class ScribblingDetector(FakeDetector):
    """A detector that overwrites its input, as some implementations may."""

    def detect(self, image):
        result = super().detect(image)
        image[:] = 0
        return result


@pytest.mark.parametrize("adaptive", [False, True])
def test_return_enhanced_image_is_what_the_detector_saw(scene, adaptive):
    original = scene.copy()
    detector = ScribblingDetector([pet("cat", [0, 0, 10, 10])])
    app = PetVisionPipeline(detector=detector,
                            classifiers={"cat": lambda crop, top_k: predictions("cat")},
                            adaptive_enhancement=adaptive)

    result = app.predict(scene, return_enhanced_image=True)

    assert np.array_equal(result.pop("enhanced_image"), detector.images[0])
    assert np.array_equal(scene, original)
    json.dumps(result)  # the remaining result stays serializable
    assert "enhanced_image" not in app.predict(scene)


def test_return_enhanced_image_must_be_bool(scene):
    app = PetVisionPipeline(detector=FakeDetector([]), classifiers={})
    with pytest.raises(ValueError):
        app.predict(scene, return_enhanced_image="yes")


def _write_bundle(folder, bias, checkpoint_name):
    """Tiny 3-class ResNet-18 bundle; ``bias`` decides which breed wins."""
    import torch
    from torch import nn
    from torchvision import models

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "class_names.json").write_text(json.dumps(["Alpha", "Beta", "Gamma"]))
    (folder / "model_config.json").write_text(json.dumps({
        "architecture": "resnet18", "num_classes": 3, "image_size": [32, 32],
        "mean": [.485, .456, .406], "std": [.229, .224, .225]}))
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 3)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor(bias))
    torch.save(model.state_dict(), folder / checkpoint_name)


def test_classifier_path_may_name_a_specific_checkpoint_file(scene, tmp_path):
    folder = tmp_path / "cats"
    _write_bundle(folder, [5., 0., 0.], "best_model.pth")   # default -> Alpha
    _write_bundle(folder, [0., 0., 5.], "finetuned.pth")    # chosen  -> Gamma
    detector = FakeDetector([pet("cat", [0, 0, 40, 40])])

    by_file = PetVisionPipeline(detector=detector, classifier_device="cpu",
                                classifier_model_paths={"cat": folder / "finetuned.pth"})
    by_folder = PetVisionPipeline(detector=detector, classifier_device="cpu",
                                  classifier_model_paths={"cat": folder})

    assert by_file.predict(scene)["detections"][0]["breed_predictions"][0]["breed"] == "Gamma"
    assert by_folder.predict(scene)["detections"][0]["breed_predictions"][0]["breed"] == "Alpha"


def test_missing_named_checkpoint_is_reported_per_detection(scene, tmp_path):
    folder = tmp_path / "cats"
    _write_bundle(folder, [5., 0., 0.], "best_model.pth")
    app = PetVisionPipeline(detector=FakeDetector([pet("cat", [0, 0, 40, 40])]),
                            classifier_device="cpu",
                            classifier_model_paths={"cat": folder / "missing.pth"})
    detection = app.predict(scene)["detections"][0]
    assert detection["classification_error_type"] == "model_load_error"
    assert "missing.pth" in detection["classification_error"]


def test_per_call_policy_switches_built_in_enhancers(scene):
    app = PetVisionPipeline(detector=FakeDetector([]), classifiers={})
    assert app.predict(scene, enhancement_policy="v2")["enhancement_policy"] == "v2"


def test_per_call_policy_is_refused_for_a_custom_enhancer(scene):
    app = PetVisionPipeline(detector=FakeDetector([]), enhancer=FakeEnhancer(), classifiers={})
    assert app.predict(scene, enhancement_policy="v1")["enhancement_policy"] == "v1"
    with pytest.raises(ValueError, match="custom enhancer"):
        app.predict(scene, enhancement_policy="v2")
