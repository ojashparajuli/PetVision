"""Synthetic checkpoint fixtures; these tests do not measure breed performance."""

import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

import src.breed_classifier as module


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(512, 3)

    def forward(self, images):
        return self.fc(torch.zeros((len(images), 512), device=images.device))


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(module.models, "resnet18", lambda weights: TinyResNet())
    names = tmp_path / "names.json"
    config = tmp_path / "config.json"
    checkpoint = tmp_path / "model.pth"
    names.write_text(json.dumps(["Alpha", "Beta", "Gamma"]))
    config.write_text(json.dumps({"architecture": "resnet18", "num_classes": 3,
        "image_size": [32, 32], "mean": [.485, .456, .406], "std": [.229, .224, .225]}))
    model = TinyResNet()
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor([3., 2., 1.]))
    torch.save(model.state_dict(), checkpoint)
    return checkpoint, names, config


def test_load_and_checkpoint_swap_are_instance_owned(bundle, tmp_path):
    first = module.ResNetBreedClassifier(*bundle, device="cpu")
    state = torch.load(bundle[0], weights_only=True)
    state["fc.bias"] = torch.tensor([1., 2., 3.])
    other_path = tmp_path / "second.pth"
    torch.save(state, other_path)
    second = module.ResNetBreedClassifier(other_path, *bundle[1:], device="cpu")
    image = Image.fromarray(np.zeros((12, 15, 3), np.uint8))
    assert first(image)[0]["breed"] == "Alpha"
    assert second(image)[0]["breed"] == "Gamma"
    assert first(image)[0]["breed"] == "Alpha"
    assert first.metadata["sha256"]["checkpoint"] != second.metadata["sha256"]["checkpoint"]
    assert not first.model.training
    assert first.metadata["effective_config"]["resize_mode"] == "stretch"


@pytest.mark.parametrize("field,value", [
    ("architecture", "resnet50"), ("num_classes", 4), ("num_classes", True),
    ("image_size", [224]), ("std", [0, .2, .3]), ("mean", [float("nan"), 0, 0]),
    ("color_mode", "BGR"), ("resize_mode", "center_crop"),
    ("interpolation", "unsupported"), ("antialias", False), ("unrecognized_transform", "crop"),
])
def test_invalid_configuration_rejected(bundle, field, value):
    config = json.loads(bundle[2].read_text())
    config[field] = value
    bundle[2].write_text(json.dumps(config))
    with pytest.raises(ValueError):
        module.ResNetBreedClassifier(*bundle, device="cpu")


@pytest.mark.parametrize("names", [["A", "A", "B"], {"0": "A"}, [" A", "B", "C"]])
def test_invalid_mapping_rejected(bundle, names):
    bundle[1].write_text(json.dumps(names))
    with pytest.raises(ValueError):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_output_dimension_mismatch(bundle):
    torch.save({"fc.weight": torch.zeros(4, 512), "fc.bias": torch.zeros(4)}, bundle[0])
    with pytest.raises(ValueError, match="output dimensions"):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_embedded_order_mismatch(bundle):
    state = torch.load(bundle[0], weights_only=True)
    torch.save({"state_dict": state, "class_names": ["Beta", "Alpha", "Gamma"]}, bundle[0])
    with pytest.raises(ValueError, match="ordered class mapping"):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_mapping_hash_mismatch(bundle):
    config = json.loads(bundle[2].read_text()) | {"class_names_sha256": "0" * 64}
    bundle[2].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="mapping hash"):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_missing_checkpoint_and_strict_state_loading(bundle):
    state = torch.load(bundle[0], weights_only=True)
    state["unexpected"] = torch.zeros(1)
    torch.save(state, bundle[0])
    with pytest.raises(RuntimeError, match="Unexpected key"):
        module.ResNetBreedClassifier(*bundle, device="cpu")
    bundle[0].unlink()
    with pytest.raises(FileNotFoundError):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_ties_follow_class_order_and_preprocessing(bundle):
    state = torch.load(bundle[0], weights_only=True)
    state["fc.bias"].zero_()
    torch.save(state, bundle[0])
    classifier = module.ResNetBreedClassifier(*bundle, device="cpu")
    image = Image.new("RGB", (30, 40), (255, 0, 0))
    assert [p["breed"] for p in classifier(image)] == ["Alpha", "Beta", "Gamma"]
    tensor = classifier.transform(image)
    assert tuple(tensor.shape) == (3, 32, 32)
    assert float(tensor[0, 0, 0]) == pytest.approx((1 - .485) / .229)
    with pytest.raises(ValueError, match="top_k"):
        classifier(image, top_k=4)


def test_artifact_change_during_load_rejected(bundle, monkeypatch):
    real_load = torch.load
    def changing_load(*args, **kwargs):
        state = real_load(*args, **kwargs)
        bundle[2].write_text(bundle[2].read_text() + " ")
        return state
    monkeypatch.setattr(torch, "load", changing_load)
    with pytest.raises(ValueError, match="changed during loading"):
        module.ResNetBreedClassifier(*bundle, device="cpu")


def test_image_files_are_classified_upright_using_exif(bundle, tmp_path):
    path = tmp_path / "phone.jpg"
    photo = Image.new("RGB", (200, 100), (200, 120, 40))
    exif = photo.getexif()
    exif[274] = 6  # Orientation: rotate 90 CW to display
    photo.save(path, "JPEG", exif=exif)

    classifier = module.ResNetBreedClassifier(*bundle, device="cpu")
    seen, transform = [], classifier.transform
    classifier.transform = lambda image: (seen.append(image.size), transform(image))[1]
    classifier(path)
    assert seen == [(100, 200)]  # portrait, as the pipeline's cv2.imread sees it
