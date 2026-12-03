import cv2
import numpy as np
from PIL import Image
import app

from app import annotated_image, apply_playground_transforms, crop_rgb, quality_rows, sample_thumbnail


def test_annotated_image_draws_detection_without_changing_dimensions():
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    rendered = annotated_image(image, [{"species": "cat", "confidence": 0.9,
                                        "detection_confidence": 0.9,
                                        "bbox": [10, 12, 50, 45]}])
    assert rendered.shape == (60, 80, 3)
    assert rendered.dtype == np.uint8
    assert rendered.sum() > 0


def test_crop_rgb_uses_original_bbox():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[2:8, 3:9] = (10, 20, 30)
    crop = crop_rgb(image, [3, 2, 9, 8])
    assert crop.shape == (6, 6, 3)
    assert tuple(crop[0, 0]) == (30, 20, 10)


def test_quality_rows_is_empty_when_pipeline_skips_measurement():
    assert quality_rows(None) == []


def test_sample_thumbnail_normalizes_preview_aspect_ratio(tmp_path):
    source = tmp_path / "wide.png"
    Image.new("RGB", (1200, 500), (230, 110, 50)).save(source)
    thumbnail = sample_thumbnail(source)
    assert thumbnail.shape == (480, 640, 3)


def test_playground_transforms_change_pixels_without_changing_shape():
    image = np.full((32, 40, 3), 120, dtype=np.uint8)
    transformed = apply_playground_transforms(image, brightness=20, contrast=1.1, blur_sigma=1.0, noise=4)
    assert transformed.shape == image.shape
    assert transformed.dtype == np.uint8
    assert not np.array_equal(transformed, image)


def test_playground_transform_is_repeatable_for_safe_preview_updates():
    image = np.full((24, 24, 3), 100, dtype=np.uint8)
    first = apply_playground_transforms(image, 0, 1.0, 0, 8)
    second = apply_playground_transforms(image, 0, 1.0, 0, 8)
    assert np.array_equal(first, second)


def test_device_selection_prefers_cuda_and_falls_back(monkeypatch):
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app.torch.cuda, "device_count", lambda: 1)
    assert app.resolve_device("Auto") == "cuda:0"
    assert app.resolve_device("GPU (CUDA)") == "cuda:0"
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: False)
    assert app.resolve_device("Auto") == "cpu"
    assert app.resolve_device("GPU (CUDA)") == "cpu"
    assert app.resolve_device("CPU") == "cpu"


def test_device_description_includes_gpu_name(monkeypatch):
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app.torch.cuda, "get_device_name", lambda index: "Test GPU")
    assert app.device_description("cuda:0").startswith("cuda:0")
    assert app.device_description("cuda:0").endswith("Test GPU")
    assert app.device_description("cpu").startswith("cpu")


def test_rejection_compatibility_is_limited_to_frozen_context():
    compatible, reason = app.rejection_compatible("Standard", "cuda:0")
    assert compatible is True
    assert reason == ""
    compatible, reason = app.rejection_compatible("Adaptive V1", "cuda:0")
    assert compatible is False
    assert "Standard" in reason
    compatible, reason = app.rejection_compatible("Standard", "cpu")
    assert compatible is False
    assert "cuda:0" in reason


def test_model_paths_selects_optimized_bundle():
    assert app.model_paths("Baseline")["cat"].name == "best_model.pth"
    assert app.model_paths("Optimized A2")["cat"].parent.name == "optimized"


def test_rejection_model_compatibility_disables_a2():
    compatible, reason = app.rejection_model_compatible("Optimized A2", app.model_paths("Optimized A2"))
    assert compatible is False
    assert "baseline" in reason.lower()


def _rotated_jpeg(path):
    """A 200x100 photo whose EXIF tag says 'rotate 90 degrees' (as phones write)."""
    image = Image.new("RGB", (200, 100), (230, 110, 50))
    exif = image.getexif()
    exif[274] = 6  # Orientation: rotate 90 CW to display
    image.save(path, "JPEG", exif=exif)
    return path


def test_uploads_follow_exif_orientation_like_samples(tmp_path):
    path = _rotated_jpeg(tmp_path / "phone.jpg")
    with path.open("rb") as upload:
        uploaded = app.bgr_from_upload(upload)
    assert uploaded.shape[:2] == cv2.imread(str(path)).shape[:2] == (200, 100)


def test_sample_thumbnail_follows_exif_orientation(tmp_path, monkeypatch):
    path = _rotated_jpeg(tmp_path / "phone.jpg")
    calls = []
    original_crop = Image.Image.crop
    monkeypatch.setattr(Image.Image, "crop", lambda self, box: calls.append(self.size) or original_crop(self, box))
    app.sample_thumbnail(path)
    assert calls == [(100, 200)]  # the upright (portrait) image was cropped
