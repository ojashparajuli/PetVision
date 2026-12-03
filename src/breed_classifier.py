"""Explicit, instance-owned ResNet inference; no model loads at import time."""

import hashlib
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_class_names(path):
    names = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(names, list) or len(names) < 3 or any(
        not isinstance(n, str) or not n.strip() or n != n.strip() or "::" in n
        for n in names
    ) or len(set(names)) != len(names):
        raise ValueError("class_names must be an ordered list of >=3 unique nonempty labels")
    return names


def resolve_device(value="auto"):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Evaluation supports cpu or cuda devices")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        if (device.index or 0) >= torch.cuda.device_count():
            raise ValueError("CUDA device index is unavailable")
    return device


def validate_config(config, names):
    required = {"architecture", "num_classes", "image_size", "mean", "std"}
    optional = {"color_mode", "resize_mode", "interpolation", "antialias", "class_names_sha256"}
    if not isinstance(config, dict) or not required <= config.keys():
        raise ValueError("Missing model preprocessing/architecture configuration")
    if config.keys() - required - optional:
        raise ValueError(f"Unsupported configuration keys: {config.keys() - required - optional}")
    if config["architecture"] != "resnet18":
        raise ValueError("Only resnet18 is supported; register other architectures explicitly")
    if type(config["num_classes"]) is not int or config["num_classes"] != len(names):
        raise ValueError("num_classes disagrees with ordered class mapping")
    size = config["image_size"]
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 8 for v in size):
        raise ValueError("image_size must contain two integers >=8")
    for key in ("mean", "std"):
        values = config[key]
        if not isinstance(values, list) or len(values) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            or (key == "std" and v <= 0) for v in values
        ):
            raise ValueError(f"Invalid RGB normalization {key}")
    effective = dict(config)
    for key, default in {"color_mode": "RGB", "resize_mode": "stretch",
                         "interpolation": "bilinear", "antialias": True}.items():
        effective.setdefault(key, default)
    if effective["color_mode"] != "RGB" or effective["resize_mode"] != "stretch":
        raise ValueError("Only RGB / stretch resize is supported")
    if effective["interpolation"] not in ("bilinear", "bicubic", "nearest"):
        raise ValueError("Unsupported interpolation")
    if effective["antialias"] is not True:
        raise ValueError("PIL preprocessing requires antialias=true")
    return effective


class ResNetBreedClassifier:
    """Callable compatible with PetVisionPipeline's classifier injection contract.

    Plain legacy state dicts cannot establish the semantic order of their output
    rows. The supplied ordered mapping is authoritative; artifacts are hashed.
    A checkpoint bundle may additionally contain class_names for an exact check.
    """

    def __init__(self, checkpoint_path, class_names_path, config_path, device="auto"):
        self.paths = {"checkpoint": Path(checkpoint_path).resolve(),
                      "class_names": Path(class_names_path).resolve(),
                      "config": Path(config_path).resolve()}
        hashes = {key: file_sha256(path) for key, path in self.paths.items()}
        self.class_names = read_class_names(self.paths["class_names"])
        self.config = validate_config(json.loads(self.paths["config"].read_text()), self.class_names)
        self.device = resolve_device(device)
        if self.config.get("class_names_sha256", hashes["class_names"]) != hashes["class_names"]:
            raise ValueError("Class mapping hash disagrees with model configuration")
        state = torch.load(self.paths["checkpoint"], map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            if state.get("class_names", self.class_names) != self.class_names:
                raise ValueError("Checkpoint ordered class mapping disagrees with class_names")
            state = state["state_dict"]
        if not isinstance(state, dict) or "fc.weight" not in state or "fc.bias" not in state:
            raise ValueError("Expected a ResNet state_dict with fc.weight and fc.bias")
        if tuple(state["fc.weight"].shape) != (len(self.class_names), 512) or \
                tuple(state["fc.bias"].shape) != (len(self.class_names),):
            raise ValueError("Checkpoint output dimensions disagree with mapping / ResNet-18")
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(512, len(self.class_names))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        if hashes != {key: file_sha256(path) for key, path in self.paths.items()}:
            raise ValueError("Model artifacts changed during loading")
        mode = transforms.InterpolationMode[self.config["interpolation"].upper()]
        self.transform = transforms.Compose([
            transforms.Resize(tuple(self.config["image_size"]), interpolation=mode, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(self.config["mean"], self.config["std"]),
        ])
        self.metadata = {"paths": {k: str(p) for k, p in self.paths.items()},
                         "sha256": hashes, "class_names": self.class_names,
                         "effective_config": self.config, "device": str(self.device)}

    def __call__(self, image, top_k=3):
        return self.predict_evidence(image, top_k=top_k)["predictions"]

    def predict_evidence(self, image, top_k=3):
        """Return original top-k results and raw logits from ONE forward pass."""
        if type(top_k) is not int or not 1 <= top_k <= len(self.class_names):
            raise ValueError("top_k is outside the class count")
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            # Upright like the pipeline's cv2.imread, which applies EXIF orientation.
            with Image.open(image) as source:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            if tuple(logits.shape) != (1, len(self.class_names)) or not torch.isfinite(logits).all():
                raise ValueError("Classifier produced invalid logits")
            probabilities = logits.softmax(dim=1)[0].cpu()
        # Stable ordering resolves equal scores using the checkpoint's class index.
        indices = torch.argsort(probabilities, descending=True, stable=True)[:top_k]
        return {"predictions": [
            {"breed": self.class_names[i], "confidence": float(probabilities[i]) * 100}
            for i in indices.tolist()], "logits": logits[0].detach().cpu().tolist()}
