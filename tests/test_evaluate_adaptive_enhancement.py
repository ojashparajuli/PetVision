import json
from dataclasses import asdict

import numpy as np
import pytest

import scripts.evaluate_adaptive_enhancement as ev
from src.preprocessing.adaptive_enhancer import EnhancementThresholds
from src.preprocessing.image_degrader import ImageDegrader
from src.preprocessing.image_enhancer import ImageEnhancer


# --------------------------------------------------------------- conditions

def test_strong_conditions_match_robustness_experiment(scene):
    """Same parameters as scripts/generate_coco_variants.py."""
    np.testing.assert_array_equal(ev.degrade(scene, "dark", 7),
                                  ImageDegrader.reduce_brightness(scene))
    np.testing.assert_array_equal(ev.degrade(scene, "low_contrast", 7),
                                  ImageDegrader.reduce_contrast(scene))
    np.testing.assert_array_equal(ev.degrade(scene, "blurred", 7),
                                  ImageDegrader.gaussian_blur(scene))


def test_noisy_condition_reproduces_variant_noise_stream(scene):
    expected = ImageDegrader.add_gaussian_noise(
        scene, np.random.default_rng([42, 123]))

    np.testing.assert_array_equal(ev.degrade(scene, "noisy", 123), expected)


def test_other_noise_conditions_use_their_own_stream(scene):
    mild = ev.degrade(scene, "mild_noisy", 123)
    same_sigma_variant_stream = ImageDegrader.add_gaussian_noise(
        scene, np.random.default_rng([42, 123]), sigma=10)

    assert not np.array_equal(mild, same_sigma_variant_stream)
    np.testing.assert_array_equal(mild, ev.degrade(scene, "mild_noisy", 123))


def test_combined_condition_applies_steps_in_order(scene):
    dark = ImageDegrader.reduce_brightness(scene, factor=0.4)
    import zlib
    rng = np.random.default_rng([42, 5, zlib.crc32(b"low_light")])
    expected = ImageDegrader.add_gaussian_noise(dark, rng, sigma=10)

    np.testing.assert_array_equal(ev.degrade(scene, "low_light", 5), expected)


def test_original_condition_is_unchanged(scene):
    np.testing.assert_array_equal(ev.degrade(scene, "original", 1), scene)
    np.testing.assert_array_equal(ev.reference_enhance(scene, "original"),
                                  scene)


@pytest.mark.parametrize("condition, enhance", [
    ("dark", lambda i: ImageEnhancer.gamma_correction(i, gamma=2.5)),
    ("low_contrast", ImageEnhancer.clahe),
    ("blurred", ImageEnhancer.sharpen),
    ("mild_blurred", ImageEnhancer.sharpen),
])
def test_reference_uses_known_enhancement(scene, condition, enhance):
    np.testing.assert_array_equal(ev.reference_enhance(scene, condition),
                                  enhance(scene))


def test_combined_reference_reverses_degradation_order(scene):
    # hazy = low contrast, then blur -> sharpen, then CLAHE
    expected = ImageEnhancer.clahe(ImageEnhancer.sharpen(scene))

    np.testing.assert_array_equal(ev.reference_enhance(scene, "hazy"),
                                  expected)


def test_condition_groups_cover_every_condition():
    assert set(ev.GROUP) == set(ev.CONDITIONS)
    assert ev.SUBSETS["internal_validation"]["conditions"] == list(ev.STRONG)


# ------------------------------------------------------------ box matching

def test_iou():
    assert ev.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert ev.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert ev.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert ev.iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_gt_boxes_converts_yolo_labels(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("15 0.5 0.5 0.2 0.4\n16 0.1 0.1 0.2 0.2\n")

    boxes = ev.gt_boxes(path, width=100, height=50)

    assert [b[0] for b in boxes] == [15, 16]
    assert boxes[0][1:] == pytest.approx((40, 15, 60, 35))
    assert boxes[1][1:] == pytest.approx((0, 0, 20, 10))


def test_gt_boxes_empty_label_file(tmp_path):
    path = tmp_path / "negative.txt"
    path.write_text("")

    assert ev.gt_boxes(path, 100, 50) == []


CLASS_IDS = {"cat": 15, "dog": 16}


def det(species, box, confidence=0.9):
    return {"species": species, "bbox": list(box), "confidence": confidence}


def test_match_counts_tp_fp_fn():
    truths = [(15, 0, 0, 10, 10), (16, 20, 20, 30, 30)]
    detections = [det("cat", (0, 0, 10, 10)), det("cat", (50, 50, 60, 60))]

    assert ev.match(detections, truths, CLASS_IDS) == (1, 1, 1)


def test_match_requires_same_class():
    truths = [(15, 0, 0, 10, 10)]

    assert ev.match([det("dog", (0, 0, 10, 10))], truths, CLASS_IDS) == \
        (0, 1, 1)


def test_match_requires_iou_of_at_least_half():
    truths = [(15, 0, 0, 10, 10)]
    exactly_half = det("cat", (0, 0, 10, 5))      # IoU = 0.5
    below_half = det("cat", (0, 0, 10, 4.9))      # IoU = 0.49

    assert ev.match([exactly_half], truths, CLASS_IDS) == (1, 0, 0)
    assert ev.match([below_half], truths, CLASS_IDS) == (0, 1, 1)


def test_match_counts_duplicate_detection_as_false_positive():
    truths = [(15, 0, 0, 10, 10)]
    detections = [det("cat", (0, 0, 10, 10), 0.6),
                  det("cat", (1, 1, 10, 10), 0.9)]

    assert ev.match(detections, truths, CLASS_IDS) == (1, 1, 0)


def test_match_on_negative_image():
    assert ev.match([det("dog", (0, 0, 5, 5))], [], CLASS_IDS) == (0, 1, 0)
    assert ev.match([], [], CLASS_IDS) == (0, 0, 0)


# ------------------------------------------------- mAP from captured stats

def image_stats(n_targets, hits, cls=15):
    """One image: n_targets boxes of class cls, one prediction per hit flag."""
    tp = np.array([[h] * 10 for h in hits], dtype=bool).reshape(-1, 10)
    return {"tp": tp,
            "conf": np.linspace(0.9, 0.5, len(hits)),
            "pred_cls": np.full(len(hits), cls, dtype=float),
            "target_cls": np.full(n_targets, cls, dtype=float),
            "target_img": np.unique(np.full(n_targets, cls, dtype=float))}


def test_map_from_perfect_detections():
    per_image = {"a": image_stats(1, [True]), "b": image_stats(2, [True, True])}

    map50, map50_95 = ev.map_from(per_image, ["a", "b"])

    assert map50 == pytest.approx(1.0, abs=0.01)
    assert map50_95 == pytest.approx(1.0, abs=0.01)


def test_map_from_missed_detections_is_lower():
    perfect = {"a": image_stats(2, [True, True])}
    half = {"a": image_stats(2, [True, False])}

    assert ev.map_from(half, ["a"])[0] < ev.map_from(perfect, ["a"])[0]


def test_map_from_without_targets_is_nan():
    per_image = {"neg": image_stats(0, [False])}

    assert all(np.isnan(ev.map_from(per_image, ["neg"])))


def test_map_from_uses_only_requested_images():
    per_image = {"good": image_stats(1, [True]), "bad": image_stats(1, [False])}

    assert ev.map_from(per_image, ["good"])[0] > \
        ev.map_from(per_image, ["good", "bad"])[0]


# ---------------------------------------------------------------- bootstrap

def test_bootstrap_identical_predictions_has_zero_interval():
    stats = {s: image_stats(1, [True]) for s in "abc"}

    delta, ci = ev.bootstrap_delta(stats, dict(stats),
                                   np.random.default_rng(0))

    np.testing.assert_array_equal(delta, [0, 0])
    np.testing.assert_array_equal(ci, np.zeros((2, 2)))


def test_bootstrap_detects_clear_improvement(monkeypatch):
    monkeypatch.setattr(ev, "BOOTSTRAP", 200)
    base = {f"i{k}": image_stats(1, [k % 2 == 0]) for k in range(20)}
    better = {f"i{k}": image_stats(1, [True]) for k in range(20)}

    delta, ci = ev.bootstrap_delta(base, better, np.random.default_rng(0))

    assert delta[0] > 0
    assert ci[0][0] > 0            # lower bound of the mAP50 change
    assert ci[0][0] <= delta[0] <= ci[1][0]


def test_bootstrap_is_reproducible(monkeypatch):
    monkeypatch.setattr(ev, "BOOTSTRAP", 50)
    base = {f"i{k}": image_stats(1, [k % 3 == 0]) for k in range(12)}
    other = {f"i{k}": image_stats(1, [k % 2 == 0]) for k in range(12)}

    first = ev.bootstrap_delta(base, other, np.random.default_rng(1))
    second = ev.bootstrap_delta(base, other, np.random.default_rng(1))

    np.testing.assert_array_equal(first[1], second[1])


# ------------------------------------------------------------- stats capture

class FakeModel:
    def __init__(self):
        self.callbacks = {}

    def add_callback(self, event, function):
        self.callbacks[event] = function


class FakeValidator:
    def __init__(self, stats, files):
        self.metrics = type("M", (), {"stats": stats})()
        self.dataloader = type("D", (), {
            "dataset": type("S", (), {"im_files": files})()})()
        self.seen = len(files)


def test_stats_capture_keeps_stats_after_clear():
    model = FakeModel()
    capture = ev.StatsCapture(model)
    stats = {"tp": [np.ones((1, 10), bool), np.zeros((0, 10), bool)],
             "conf": [np.array([0.9]), np.array([])]}
    validator = FakeValidator(stats, ["x/a.png", "x/b.png"])

    model.callbacks["on_val_batch_end"](validator)
    for values in stats.values():
        values.clear()  # what Ultralytics does in clear_stats()
    model.callbacks["on_val_end"](validator)

    per_image = capture.per_image()
    assert list(per_image) == ["a", "b"]
    assert per_image["a"]["conf"][0] == 0.9
    assert capture.seen == 2


def test_stats_capture_rejects_misaligned_stats():
    model = FakeModel()
    capture = ev.StatsCapture(model)
    validator = FakeValidator({"tp": [np.ones((1, 10), bool)]},
                              ["a.png", "b.png"])

    model.callbacks["on_val_batch_end"](validator)
    model.callbacks["on_val_end"](validator)

    with pytest.raises(RuntimeError):
        capture.per_image()


# -------------------------------------------------------- frozen thresholds

def test_frozen_thresholds_accepted(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"thresholds": asdict(EnhancementThresholds())}))
    monkeypatch.setattr(ev, "POLICY_PATH", path)

    assert ev.check_frozen_thresholds() == asdict(EnhancementThresholds())


def test_changed_thresholds_rejected(tmp_path, monkeypatch):
    saved = asdict(EnhancementThresholds())
    saved["low_contrast"] = 33.9
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"thresholds": saved}))
    monkeypatch.setattr(ev, "POLICY_PATH", path)

    with pytest.raises(RuntimeError, match="Thresholds changed"):
        ev.check_frozen_thresholds()
