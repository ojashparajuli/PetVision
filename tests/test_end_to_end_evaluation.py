"""Fake models only: scoring arithmetic and routing, never model accuracy."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest

from src.petvision_pipeline import DetectionError, PetVisionPipeline
from src.evaluation.end_to_end import predict_arm, select_detection, warmup
from src.evaluation.metrics import paired_bootstrap, summarize, validate_pairs


NAMES = {"dog": ["Alpha", "Beta", "Gamma"], "cat": ["Alpha", "Beta", "Gamma"]}


def classifier(image, top_k=3):
    return [{"breed": name, "confidence": score} for name, score in zip(NAMES["dog"], (70., 20., 5.))]


class Detector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


def raw(species="dog", confidence=.9, box=None):
    return {"species": species, "confidence": confidence, "bbox": box or [0, 0, 10, 10]}


def infer(detections, arm="B", classifiers=None):
    classifiers = classifiers or dict.fromkeys(NAMES, classifier)
    pipeline = PetVisionPipeline(detector=Detector(detections), classifiers=classifiers)
    return predict_arm(arm, np.full((20, 20, 3), 100, np.uint8),
        {"image_id": "one", "species": "dog", "breed": "Alpha"},
        pipeline, classifiers, NAMES, "cpu")


def test_no_detection_is_retained_as_incorrect_not_execution_error():
    row = infer([])
    assert row["status"] == "no_detection"
    assert not row["top1_correct"] and not row["top3_correct"] and not row["species_correct"]
    assert not row["execution_errors"]


def test_wrong_species_same_breed_name_still_fails():
    row = infer([raw("cat")])
    assert row["breed_predictions"][0]["breed"] == "Alpha"
    assert row["status"] == "wrong_species"
    assert not row["top1_correct"] and not row["top3_correct"]


def test_multiple_detections_do_not_use_true_species_or_merge_top_three():
    row = infer([raw("dog", .7), raw("cat", .95)])
    assert len(row["detections"]) == 2
    assert row["selected_detection_index"] == 1
    assert row["predicted_species"] == "cat"
    assert not row["top3_correct"]


def test_tie_breaking_independent_of_detection_order():
    boxes = [dict(species="dog", detection_confidence=.9, bbox=[0, 0, 10, 10]),
             dict(species="cat", detection_confidence=.9, bbox=[0, 0, 12, 12]),
             dict(species="dog", detection_confidence=.9, bbox=[1, 1, 13, 13])]
    for order in permutations(boxes):
        assert order[select_detection(order, 20, 20)] == boxes[1]


def test_species_lexical_tie_and_invalid_detection():
    boxes = [dict(species=s, detection_confidence=.9, bbox=[0, 0, 10, 10]) for s in ("dog", "cat")]
    assert select_detection(boxes, 20, 20) == 1
    boxes[0]["bbox"] = [-1, 0, 10, 10]
    with pytest.raises(DetectionError):
        select_detection(boxes, 20, 20)


def test_classifier_failure_remains_in_denominator_and_invalidates_execution():
    def fail(image, top_k):
        raise RuntimeError("simulated classifier failure")
    row = infer([raw()], classifiers={"dog": fail, "cat": classifier})
    assert row["status"] == "classification_failure"
    assert row["species_correct"]
    assert not row["top1_correct"] and not row["top3_correct"]
    assert row["execution_errors"]
    summary = next(r for r in summarize([row], NAMES)["summary"] if r["arm"] == "B" and r["scope"] == "dog")
    assert summary["n"] == 1 and summary["top1_accuracy"] == 0
    assert summary["conditional_species_n"] == 1 and summary["conditional_top1_accuracy"] == 0


def test_nonselected_classifier_error_is_still_an_execution_error():
    def fail(image, top_k):
        raise RuntimeError("failure")
    row = infer([raw("dog", .9), raw("cat", .7)], classifiers={"dog": classifier, "cat": fail})
    assert row["top1_correct"]
    assert row["execution_errors"]  # Runner must refuse a successful experiment.


def test_a_is_oracle_and_b_c_use_original_rgb_crops():
    seen = []
    def capture(image, top_k):
        seen.append(np.asarray(image).copy())
        return classifier(image, top_k)
    models = dict.fromkeys(NAMES, capture)
    image = np.zeros((20, 30, 3), np.uint8)
    image[:] = [5, 30, 90]
    pipeline = PetVisionPipeline(detector=Detector([raw()]), classifiers=models)
    truth = {"image_id": "fixture", "species": "dog", "breed": "Alpha"}
    for arm in "ABC":
        row = predict_arm(arm, image, truth, pipeline, models, NAMES, "cpu")
        assert row["top1_correct"] and not row["execution_errors"]
        if arm == "A":
            assert row["species_correct"] is None and not row["detections"]
    assert seen[0].shape == (20, 30, 3)
    assert seen[1].shape == seen[2].shape == (10, 10, 3)
    assert all(np.array_equal(pixels[0, 0], [90, 30, 5]) for pixels in seen)


def test_standard_mode_can_skip_quality_without_changing_default():
    pipeline = PetVisionPipeline(detector=Detector([]))
    image = np.full((20, 20, 3), 100, np.uint8)
    assert pipeline.predict(image, adaptive_enhancement=False)["image_quality"] is not None
    assert pipeline.predict(image, adaptive_enhancement=False, measure_quality=False)["image_quality"] is None


def test_warmup_loads_both_species_without_pet_detections():
    calls = {s: 0 for s in NAMES}
    def make(species):
        def call(image, top_k):
            calls[species] += 1
            return classifier(image, top_k)
        return call
    models = {s: make(s) for s in NAMES}
    pipeline = PetVisionPipeline(detector=Detector([]), classifiers=models)
    warmup(pipeline, models, NAMES, "cpu", iterations=2)
    assert calls == {"dog": 2, "cat": 2}


def scoring_row(i, truth, predicted=None, species="dog", top3=None):
    predictions = [{"breed": b, "confidence_percent": score} for b, score in
                   zip(top3 or ([predicted] if predicted else []), (70, 20, 5))]
    return {"image_id": str(i), "arm": "B", "true_species": "dog", "true_breed": truth,
            "predicted_species": species if predicted else None, "breed_predictions": predictions,
            "species_correct": species == "dog" and predicted is not None,
            "top1_correct": predicted == truth and species == "dog",
            "top3_correct": truth in [p["breed"] for p in predictions] and species == "dog",
            "status": "classified" if predicted else "no_detection", "execution_errors": [],
            "latency_ms": float(i) * 10}


def test_hand_calculated_metrics_include_misses_and_wrong_species():
    rows = [scoring_row(1, "Alpha", "Alpha"),
            scoring_row(2, "Alpha", "Beta", top3=["Beta", "Alpha", "Gamma"]),
            scoring_row(3, "Beta"), scoring_row(4, "Beta", "Alpha", species="cat")]
    metrics = summarize(rows, NAMES)
    result = next(r for r in metrics["summary"] if r["arm"] == "B" and r["scope"] == "dog")
    assert result["n"] == 4
    assert result["top1_accuracy"] == .25 and result["top3_accuracy"] == .5
    assert result["species_accuracy"] == .5 and result["no_detection_rate"] == .25
    assert result["macro_precision"] == pytest.approx(1 / 3)
    assert result["macro_recall"] == pytest.approx(1 / 6)
    assert result["macro_f1"] == pytest.approx(2 / 9)
    assert result["weighted_precision"] == .5
    assert result["weighted_recall"] == .25
    assert result["weighted_f1"] == pytest.approx(1 / 3)
    assert result["conditional_species_n"] == 2
    assert result["conditional_top1_accuracy"] == .5
    assert result["conditional_top3_accuracy"] == 1
    assert result["latency_mean_ms"] == result["latency_median_ms"] == 25
    assert result["latency_p95_ms"] == pytest.approx(38.5)
    counts = [r for r in metrics["confusion_counts"] if r["arm"] == "B" and r["scope"] == "combined"]
    assert sum(r["count"] for r in counts) == 4
    assert any(r["predicted_label"] == "cat::Alpha" for r in counts)
    assert any(r["predicted_label"] == "__no_detection__" for r in counts)


def test_a_species_and_detection_metrics_not_applicable():
    row = scoring_row(1, "Alpha", "Alpha") | {"arm": "A", "species_correct": None}
    result = next(r for r in summarize([row], NAMES)["summary"] if r["arm"] == "A" and r["scope"] == "dog")
    assert result["species_accuracy"] is None and result["no_detection_rate"] is None
    assert result["conditional_top1_accuracy"] is None


def paired_rows():
    return [scoring_row(i, "Alpha", "Alpha") | {"arm": arm} for arm in "ABC" for i in range(1, 5)]


def test_paired_bootstrap_is_reproducible_and_identical_arms_have_zero_ci():
    rows = paired_rows()
    first = paired_bootstrap(rows, 100, 42)
    assert first == paired_bootstrap(list(reversed(rows)), 100, 42)
    assert all(r["ci95_lower"] == r["ci95_upper"] == 0 for r in first)
    for row in rows:
        if row["arm"] == "A":
            row["top1_correct"] = row["top3_correct"] = False
    result = paired_bootstrap(rows, 100, 42)
    assert all(r["delta_other_minus_base"] == r["ci95_lower"] == r["ci95_upper"] == 1
               for r in result if r["base"] == "A")


def test_nonconstant_bootstrap_uses_paired_image_outcomes():
    rows = paired_rows()
    for row in rows:
        if row["arm"] == "A":
            row["top1_correct"] = row["image_id"] in ("1", "2")
        elif row["arm"] == "B":
            row["top1_correct"] = row["image_id"] in ("2", "3")
    results = paired_bootstrap(rows, 200, 42)
    assert results == paired_bootstrap(list(reversed(rows)), 200, 42)
    row = next(r for r in results if r["scope"] == "dog" and r["base"] == "A" and
               r["other"] == "B" and r["metric"] == "top1_accuracy")
    assert row["delta_other_minus_base"] == 0
    assert row["wins"] == row["losses"] == 1 and row["ties"] == 2
    assert row["ci95_lower"] < 0 < row["ci95_upper"]


def test_malformed_classifier_output_is_execution_error():
    def malformed(image, top_k):
        return [{"breed": "Unknown", "confidence": 30.}] * 3
    row = infer([raw()], classifiers={"dog": malformed, "cat": classifier})
    assert row["execution_errors"] and not row["top1_correct"] and not row["top3_correct"]


def test_detector_exception_is_not_an_ordinary_miss():
    class BrokenDetector:
        def detect(self, image):
            raise RuntimeError("simulated CUDA error")
    models = dict.fromkeys(NAMES, classifier)
    pipeline = PetVisionPipeline(detector=BrokenDetector(), classifiers=models)
    row = predict_arm("B", np.full((20, 20, 3), 100, np.uint8),
        {"image_id": "fixture", "species": "dog", "breed": "Alpha"}, pipeline, models, NAMES, "cpu")
    assert row["status"] == "execution_error"
    assert not row["detection_completed"] and row["execution_errors"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "truth"])
def test_pairing_rejects_incomplete_duplicate_or_misaligned_images(change):
    rows = paired_rows()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(deepcopy(rows[0]))
    else:
        rows[0]["true_breed"] = "Beta"
    with pytest.raises(ValueError):
        validate_pairs(rows)
