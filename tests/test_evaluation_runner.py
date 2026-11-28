"""Full result lifecycle using synthetic images and fake models only."""

import json
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import scripts.evaluate_end_to_end as runner
from src.breed_classifier import file_sha256
from src.evaluation.dataset_manifest import import_cat_splits, write_json_new


@pytest.fixture
def configured_runner(tmp_path, monkeypatch):
    names = ["Alpha", "Beta", "Gamma"]
    for name, content in (("classes.json", json.dumps(names)), ("config.json", "{}"), ("weights.pth", "fake-weights"),
                          ("yolo.pt", "fake-detector"), ("authority.txt", "Synthetic provenance fixture")):
        (tmp_path / name).write_text(content)
    rows = []
    for i, split in enumerate(("train", "validation", "test")):
        path = tmp_path / f"{split}.png"
        cv2.imwrite(str(path), np.full((16, 16, 3), 40 + i * 30, np.uint8))
        rows.append({"image_id": split, "path": path.name, "species": "cat", "breed": names[i],
                     "sha256": file_sha256(path), "split": split})
    manifest = tmp_path / "manifest.json"
    metadata = {
        "root": str(tmp_path), "dataset_id": "synthetic", "dataset_version": "fixture-v1",
        "membership_authority": "unit test only", "checkpoint_sha256": [file_sha256(tmp_path / "weights.pth")],
        "expected_counts": {"train": 1, "validation": 1, "test": 1}}
    authority = tmp_path / "authority.json"
    authority.write_text(json.dumps(metadata))
    files = {}
    for row in rows:
        file = tmp_path / f"{row['split']}.csv"
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        files[row["split"]] = file
    metadata, rows = import_cat_splits(tmp_path, files, authority)
    write_json_new(manifest, {"schema_version": 1, "images": rows, "datasets": {"cat": metadata}})
    class FakeClassifier:
        def __init__(self, checkpoint, classes, config, device):
            self.metadata = {"test_only": True, "sha256": {"checkpoint": file_sha256(checkpoint)}}
            self.class_names = names

        def __call__(self, image, top_k=3):
            return [{"breed": name, "confidence": score} for name, score in zip(names, (70, 20, 5))]

    class FakeDetector:
        fail = False

        def __init__(self, *args, **kwargs):
            self.calls = 0
            self.settings = kwargs
            self.model = SimpleNamespace(names={15: "cat", 16: "dog"})

        def detect(self, image):
            self.calls += 1
            if self.fail and self.calls > 4:
                raise RuntimeError("simulated detector execution error")
            return [{"species": "cat", "confidence": .9, "bbox": [0, 0, 12, 12]}]

    monkeypatch.setattr(runner, "ResNetBreedClassifier", FakeClassifier)
    monkeypatch.setattr(runner, "YOLODetector", FakeDetector)
    monkeypatch.setattr(runner, "git_info", lambda: {"revision": "synthetic-fixture"})
    monkeypatch.setattr(runner, "environment", lambda device: {"device": "cpu", "test_only": True})
    argv = ["--manifest", str(manifest), "--output-root", str(tmp_path / "runs"),
            "--run-id", "synthetic-test", "--device", "cpu", "--warmup", "1", "--bootstrap-resamples", "20",
            "--detector-checkpoint", str(tmp_path / "yolo.pt")]
    for species in ("cat", "dog"):
        argv.extend([f"--{species}-checkpoint", str(tmp_path / "weights.pth"),
                     f"--{species}-classes", str(tmp_path / "classes.json"),
                     f"--{species}-config", str(tmp_path / "config.json")])
    return runner.parser().parse_args(argv), FakeDetector


def test_complete_synthetic_run_outputs_and_no_overwrite(configured_runner):
    args, _ = configured_runner
    output = runner.run(args)
    expected = {"predictions.jsonl", "metrics.json", "summary.csv", "per_breed.csv", "confusion_counts.csv",
                "run_config.json", "dataset_provenance_audit.json", "dataset_manifest.json", "paired_comparisons.csv",
                "comparison_cat.png", "comparison_combined.png", "paired_accuracy_deltas.png", "status.json"}
    assert expected <= {p.name for p in output.iterdir()}
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and {r["image_id"] for r in rows} == {"test"}
    assert all(r["input_sha256"] for r in rows)
    before = (output / "metrics.json").read_bytes()
    with pytest.raises(FileExistsError):
        runner.run(args)
    assert (output / "metrics.json").read_bytes() == before


def test_execution_failure_cannot_publish_successful_experiment(configured_runner):
    args, detector = configured_runner
    detector.fail = True
    with pytest.raises(RuntimeError, match="Execution errors"):
        runner.run(args)
    output = args.output_root / args.run_id
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert not (output / "metrics.json").exists()
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert any(r["status"] == "execution_error" and not r["top3_correct"] for r in rows)


def test_preflight_failure_is_explicit(configured_runner):
    args, _ = configured_runner
    document = json.loads(args.manifest.read_text())
    document["images"][-1]["sha256"] = "0" * 64
    args.manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="hash mismatch"):
        runner.run(args)
    output = args.output_root / args.run_id
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert json.loads((output / "dataset_provenance_audit.json").read_text())["status"] == "failed"
    assert not (output / "metrics.json").exists()


def test_smoke_never_serializes_fabricated_breed_accuracy(configured_runner, monkeypatch):
    args, _ = configured_runner
    args.smoke = True
    args.manifest = None
    path = args.cat_classes.parent / "test.png"
    monkeypatch.setattr(runner, "smoke_records", lambda names: [{"image_id": "smoke-fixture",
        "species": "cat", "breed": "Alpha", "resolved_path": str(path), "sha256": file_sha256(path)}])
    output = runner.run(args)
    assert not (output / "metrics.json").exists()
    assert json.loads((output / "status.json").read_text())["status"] == "smoke_complete"
    for line in (output / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert "true_breed" not in row and "top1_correct" not in row and "species_correct" not in row


def test_plot_failure_does_not_publish_complete_metrics(configured_runner, monkeypatch):
    import src.evaluation.reporting as reporting
    args, _ = configured_runner
    def fail(*args):
        raise RuntimeError("plot failed")
    monkeypatch.setattr(reporting, "comparison_plots", fail)
    with pytest.raises(RuntimeError, match="plot failed"):
        runner.run(args)
    output = args.output_root / args.run_id
    assert not (output / "metrics.json").exists()
    assert json.loads((output / "status.json").read_text())["status"] == "failed"


def test_compact_records_do_not_retain_detection_audits():
    row = {"image_id": "sample", "detections": [{"large_audit": "x" * 1000}] * 300,
           "breed_predictions": [], "image_quality": {"extra": 1}}
    compact = runner.compact_prediction(row)
    assert "detections" not in compact and "image_quality" not in compact
    assert compact["detection_count"] == 300


@pytest.mark.parametrize("protocol", ["strict", "stanford-official-v1", "stanford-content-disjoint-v1"])
def test_dog_only_prepare_and_run_without_cat_data(configured_runner, monkeypatch, protocol):
    from scipy.io import savemat
    import scripts.prepare_breed_evaluation_manifest as preparation
    from src.evaluation.dataset_manifest import import_stanford_dogs, validate_manifest
    monkeypatch.setattr("src.evaluation.dataset_manifest.STANFORD_COUNTS", {"trainval":3,"test":3})
    monkeypatch.setattr("src.evaluation.dataset_manifest.STANFORD_BREEDS", 3)
    args, _ = configured_runner
    root = args.manifest.parent / "dogs"
    root.mkdir()
    names = json.loads(args.dog_classes.read_text())
    for split in ("train", "test"):
        paths = []
        for i, name in enumerate(names):
            folder = root / f"n{i:08d}-{name.lower()}"
            folder.mkdir(exist_ok=True)
            image = folder / f"{split}.png"
            cv2.imwrite(str(image), np.full((16, 16, 3), i * 30 + (split == "test"), np.uint8))
            paths.append(image.relative_to(root).as_posix())
        savemat(root / f"{split}.mat", {"file_list": np.array(paths, dtype=object)[:, None],
                                      "labels": np.arange(1, 4)[:, None]})
    provenance = root / "authority.json"
    provenance.write_text(json.dumps({"dataset_id": "synthetic-dogs", "dataset_version": "fixture",
        "membership_authority": "synthetic owner", "checkpoint_sha256": [file_sha256(args.dog_checkpoint)]}))
    # Only the fixture replaces official counts; the real CLI enforces 12,000/8,580.
    monkeypatch.setattr(preparation, "import_stanford_dogs", lambda *a: import_stanford_dogs(*a, expected_counts=(3, 3)))
    args.manifest = root / "verified.json"
    monkeypatch.setattr("sys.argv", ["prepare", "--dog-root", str(root), "--dog-train-list", str(root / "train.mat"),
        "--dog-test-list", str(root / "test.mat"), "--dog-provenance", str(provenance),
        "--dog-classes", str(args.dog_classes), "--cat-classes", str(root / "absent-cat-classes.json"),
        "--protocol", protocol, "--output", str(args.manifest)])
    preparation.main()
    # Delete the cat fixture memberships/images: the dog run cannot use them.
    for split in ("train", "validation", "test"):
        (root.parent / f"{split}.csv").unlink()
        (root.parent / f"{split}.png").unlink()
    output = runner.run(args)
    audit = json.loads((output / "dataset_provenance_audit.json").read_text())
    assert set(audit["datasets"]) == {"dog"} and audit["test_images"] == 3
    metrics = json.loads((output / "metrics.json").read_text())
    assert all(r["n"] == (0 if r["scope"] == "cat" else 3) for r in metrics["summary"])
    assert metrics["protocol"] == protocol
    if protocol == "stanford-official-v1":
        assert "NOT leakage-free" in metrics["protocol_warning"]
    document = json.loads(args.manifest.read_text())
    document["images"][0]["split"], document["images"][3]["split"] = "test", "trainval"
    args.manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="authoritative split sources"):
        validate_manifest(args.manifest, {"dog": names})


def test_image_warmup_precedes_measured_passes(configured_runner, monkeypatch):
    args, _ = configured_runner
    real_predict = runner.predict_arm
    calls = []
    def track(arm, *rest):
        calls.append(arm)
        return real_predict(arm, *rest)
    monkeypatch.setattr(runner, "predict_arm", track)
    output = runner.run(args)
    assert calls == ["A", "B", "C", "A", "B", "C"]
    assert all(json.loads(line)["image_warmup_total_ms"] > 0
               for line in (output / "predictions.jsonl").read_text().splitlines())


def test_failed_smoke_warmup_does_not_export_fabricated_truth(configured_runner, monkeypatch):
    args, _ = configured_runner
    args.smoke = True
    path = args.manifest.parent / "test.png"
    monkeypatch.setattr(runner, "smoke_records", lambda names: [{"image_id": "smoke",
        "species": "cat", "breed": "Alpha", "resolved_path": str(path), "sha256": file_sha256(path)}])
    real_predict = runner.predict_arm
    def fail(arm, *rest):
        row = real_predict(arm, *rest)
        row["execution_errors"] = [{"message": "warmup failed"}]
        return row
    monkeypatch.setattr(runner, "predict_arm", fail)
    with pytest.raises(RuntimeError, match="Execution errors during image warmup"):
        runner.run(args)
    output = args.output_root / args.run_id
    row = json.loads((output / "predictions.jsonl").read_text())
    assert row["phase"] == "image_warmup"
    assert "true_breed" not in row and "top1_correct" not in row
    assert json.loads((output / "status.json").read_text())["status"] == "failed"


def test_pilot_outputs_marked_and_identical_selection_for_all_arms(configured_runner):
    args, _ = configured_runner
    args.pilot = True
    output = runner.run(args)
    selection = json.loads((output/"selection.json").read_text())
    assert selection["mode"] == "pilot" and selection["selected_ids"] == ["test"]
    assert selection["pilot_seed"] == 42
    assert json.loads((output/"status.json").read_text())["status"] == "pilot_complete"
    assert json.loads((output/"metrics.json").read_text())["status"] == "pilot_complete"
    for line in (output/"predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["mode"] == "pilot" and row["image_id"] == "test"
        assert row["selected_fingerprint"] == selection["selected_fingerprint"]
    for file in ("summary.csv", "per_breed.csv", "confusion_counts.csv", "paired_comparisons.csv"):
        with (output/file).open() as stream:
            assert all(row["mode"] == "pilot" for row in csv.DictReader(stream))
    args.run_id = "synthetic-pilot-repeat"
    args.expected_selection_fingerprint = selection["selected_fingerprint"]
    second = runner.run(args)
    assert json.loads((second/"selection.json").read_text()) == selection


def test_pilot_validates_training_images_before_selection(configured_runner, monkeypatch):
    args, _ = configured_runner
    args.pilot = True
    (args.manifest.parent/"train.png").write_bytes(b"bad training image")
    def forbidden(*args):
        raise AssertionError("Pilot selection happened before complete validation")
    monkeypatch.setattr(runner,"select_pilot",forbidden)
    with pytest.raises(ValueError,match="Undecodable"):
        runner.run(args)


@pytest.mark.parametrize("protocol", ["strict", "cat-content-disjoint-v1"])
def test_selection_mismatch_rejected_before_model_loading(configured_runner, monkeypatch, protocol):
    args, _ = configured_runner
    document = json.loads(args.manifest.read_text())
    document["protocol"] = protocol
    args.manifest.write_text(json.dumps(document))
    args.expected_selection_fingerprint = "0"*64
    def forbidden(*args):
        raise AssertionError("Model loaded despite selection mismatch")
    monkeypatch.setattr(runner,"ResNetBreedClassifier",forbidden)
    with pytest.raises(ValueError,match="selection fingerprint"):
        runner.run(args)


@pytest.mark.parametrize("protocol", ["strict", "cat-content-disjoint-v1"])
def test_eligible_pool_mismatch_rejected_before_pilot_or_model_loading(configured_runner, monkeypatch, protocol):
    args, _ = configured_runner
    document = json.loads(args.manifest.read_text())
    document["protocol"] = protocol
    args.manifest.write_text(json.dumps(document))
    args.pilot = True
    args.expected_eligible_fingerprint = "0"*64
    def forbidden(*args):
        raise AssertionError("Must validate full eligible pool before selection/model loading")
    monkeypatch.setattr(runner,"select_pilot",forbidden)
    monkeypatch.setattr(runner,"ResNetBreedClassifier",forbidden)
    with pytest.raises(ValueError,match="expected eligible fingerprint"):
        runner.run(args)
