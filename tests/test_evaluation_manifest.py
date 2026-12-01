"""Synthetic images and authoritative fixture files; no real dataset downloads."""

import csv
import json
import shutil

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from src.breed_classifier import file_sha256
from src.evaluation.dataset_manifest import (
    ManifestError, artifact, import_cat_splits, import_stanford_dogs,
    validate_manifest, write_json_new,
)


NAMES = {"cat": ["Alpha", "Beta", "Gamma"]}


@pytest.fixture
def manifest(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    rows = []
    for i, split in enumerate(("train", "validation", "test")):
        path = root / f"{split}.png"
        cv2.imwrite(str(path), np.full((12, 13, 3), i * 40, np.uint8))
        rows.append({"image_id": split, "path": path.name, "species": "cat", "breed": NAMES["cat"][i],
                     "sha256": file_sha256(path), "split": split})
    metadata = {"root": str(root), "dataset_id": "synthetic-cats", "dataset_version": "fixture-v1",
                "membership_authority": "synthetic fixture", "checkpoint_sha256": ["a" * 64],
                "expected_counts": {"train": 1, "validation": 1, "test": 1}}
    evidence = tmp_path / "authority.json"
    evidence.write_text(json.dumps(metadata))
    files = {}
    for row in rows:
        file = tmp_path / f"source_{row['split']}.csv"
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        files[row["split"]] = file
    metadata, rows = import_cat_splits(root, files, evidence)
    path = tmp_path / "manifest.json"
    document = {"schema_version": 1, "datasets": {"cat": metadata}, "images": rows}
    write_json_new(path, document)
    return path, document, root


def save(document, path):
    path.write_text(json.dumps(document))


def test_verified_manifest_returns_only_exact_test_membership(manifest):
    path, _, _ = manifest
    rows, audit = validate_manifest(path, NAMES, {"cat": "a" * 64})
    assert [r["image_id"] for r in rows] == ["test"]
    assert audit["total_images_checked"] == 3
    assert audit["manifest_sha256"] == file_sha256(path)


@pytest.mark.parametrize("protocol", ["stanford-official-v1", "stanford-content-disjoint-v1"])
def test_stanford_exception_cannot_be_applied_to_cat_manifest(manifest, protocol):
    path, document, _ = manifest
    document["protocol"] = protocol
    save(document, path)
    with pytest.raises(ManifestError, match="restricted to official dog"):
        validate_manifest(path, NAMES)


def test_owner_confirmation_cannot_be_changed_in_prepared_manifest(manifest):
    from pathlib import Path
    path, document, _ = manifest
    metadata = document["datasets"]["cat"]
    source = Path(metadata["source_roles"]["metadata"])
    original = json.loads(source.read_text())
    original["owner_confirmation"] = {"verbatim":"Original synthetic owner statement"}
    source.write_text(json.dumps(original))
    metadata["source_artifacts"][0]["sha256"] = file_sha256(source)
    metadata["owner_confirmation"] = {"verbatim":"Changed statement"}
    save(document,path)
    with pytest.raises(ManifestError,match="owner_confirmation"):
        validate_manifest(path,NAMES)


@pytest.mark.parametrize("field,value", [("species", "dog"), ("breed", "Unknown"),
    ("split", "unknown"), ("sha256", "b" * 64), ("path", "missing.png"),
    ("path", "../outside.png"), ("image_id", "")])
def test_invalid_record_fails_preflight(manifest, field, value):
    path, document, _ = manifest
    document["images"][-1][field] = value
    save(document, path)
    with pytest.raises(ManifestError):
        validate_manifest(path, NAMES)


def test_hash_change_on_training_image_also_fails(manifest):
    path, _, root = manifest
    cv2.imwrite(str(root / "train.png"), np.full((12, 13, 3), 5, np.uint8))
    with pytest.raises(ManifestError, match="hash mismatch"):
        validate_manifest(path, NAMES)


def test_undecodable_file_with_matching_hash_rejected(manifest):
    path, document, root = manifest
    (root / "test.png").write_bytes(b"not an image")
    document["images"][-1]["sha256"] = file_sha256(root / "test.png")
    save(document, path)
    with pytest.raises(ManifestError, match="Undecodable"):
        validate_manifest(path, NAMES)


@pytest.mark.parametrize("same_split", [False, True])
def test_duplicate_content_and_cross_split_leakage_rejected(manifest, same_split):
    path, document, root = manifest
    shutil.copyfile(root / "train.png", root / "test.png")
    document["images"][-1]["sha256"] = file_sha256(root / "test.png")
    if same_split:
        document["images"][-1]["split"] = "train"
    save(document, path)
    with pytest.raises(ManifestError, match="Duplicate content"):
        validate_manifest(path, NAMES)


def test_identical_decoded_pixels_in_different_formats_rejected(manifest):
    path, document, root = manifest
    cv2.imwrite(str(root / "test.bmp"), cv2.imread(str(root / "train.png")))
    document["images"][-1].update(path="test.bmp", sha256=file_sha256(root / "test.bmp"))
    save(document, path)
    with pytest.raises(ManifestError, match="decoded pixels"):
        validate_manifest(path, NAMES)


@pytest.mark.parametrize("kind", ["image_id", "path", "group_id"])
def test_identity_or_group_overlap_rejected(manifest, kind):
    path, document, _ = manifest
    if kind == "group_id":
        for row in document["images"]:
            row[kind] = "same-source"
    else:
        document["images"][-1][kind] = document["images"][0][kind]
        if kind == "path":
            document["images"][-1]["sha256"] = document["images"][0]["sha256"]
    save(document, path)
    with pytest.raises(ManifestError):
        validate_manifest(path, NAMES)


def test_unknown_checkpoint_not_covered_by_provenance(manifest):
    with pytest.raises(ManifestError, match="Checkpoint not covered"):
        validate_manifest(manifest[0], NAMES, {"cat": "b" * 64})


@pytest.mark.parametrize("field", ["expected_counts", "membership_authority", "dataset_version", "source_artifacts"])
def test_missing_provenance_is_not_randomly_reconstructed(manifest, field):
    path, document, _ = manifest
    document["datasets"]["cat"].pop(field)
    save(document, path)
    with pytest.raises(ManifestError):
        validate_manifest(path, NAMES)


def test_authoritative_counts_detect_missing_members(manifest):
    path, document, _ = manifest
    document["images"].pop()
    save(document, path)
    with pytest.raises(ManifestError, match="count mismatch"):
        validate_manifest(path, NAMES)


def test_source_artifact_tamper_rejected(manifest):
    path, document, _ = manifest
    from pathlib import Path
    Path(document["datasets"]["cat"]["source_artifacts"][0]["path"]).write_text("changed")
    with pytest.raises(ManifestError, match="Changed provenance"):
        validate_manifest(path, NAMES)


def test_relabeling_split_without_changing_counts_rejected(manifest):
    path, document, _ = manifest
    document["images"][0]["split"], document["images"][2]["split"] = "test", "train"
    save(document, path)
    with pytest.raises(ManifestError, match="authoritative split sources"):
        validate_manifest(path, NAMES)


def test_forged_checkpoint_allowlist_rejected(manifest):
    path, document, _ = manifest
    document["datasets"]["cat"]["checkpoint_sha256"].append("b" * 64)
    save(document, path)
    with pytest.raises(ManifestError, match="authoritative metadata"):
        validate_manifest(path, NAMES, {"cat": "b" * 64})


def test_cat_import_preserves_memberships_and_expected_hashes(manifest, tmp_path):
    _, document, root = manifest
    files = {}
    for row in document["images"]:
        file = tmp_path / f"{row['split']}.csv"
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        files[row["split"]] = file
    metadata = tmp_path / "provenance.json"
    metadata.write_text(json.dumps(document["datasets"]["cat"]))
    dataset, rows = import_cat_splits(root, files, metadata)
    assert [r["image_id"] for r in rows] == [r["image_id"] for r in document["images"]]
    assert rows[-1]["sha256"] == document["images"][-1]["sha256"]
    with pytest.raises(ManifestError, match="require authoritative"):
        import_cat_splits(root, {"test": files["test"]}, metadata)
    assert len(dataset["source_artifacts"]) == 4


def test_stanford_lists_preserved_and_labels_verified(tmp_path):
    names = ["Alpha", "Beta", "Gamma"]
    train, test = [], []
    for i, name in enumerate(names):
        folder = tmp_path / f"n{i:08d}-{name.lower()}"
        folder.mkdir()
        for split, records in (("train", train), ("test", test)):
            path = folder / f"{split}.png"
            cv2.imwrite(str(path), np.full((12, 12, 3), 10 * i + (split == "test"), np.uint8))
            records.append(path.relative_to(tmp_path).as_posix())
    for split, records in (("train", train), ("test", test)):
        savemat(tmp_path / f"{split}.mat", {"file_list": np.array(records, dtype=object)[:, None],
                                          "labels": np.arange(1, 4)[:, None]})
    metadata = tmp_path / "provenance.json"
    metadata.write_text("{}")
    dataset, rows = import_stanford_dogs(tmp_path, tmp_path / "train.mat", tmp_path / "test.mat",
                                       names, metadata, expected_counts=(3, 3))
    assert [r["path"] for r in rows if r["split"] == "test"] == test
    assert dataset["expected_counts"] == {"trainval": 3, "test": 3}
    with pytest.raises(ManifestError, match="split counts"):
        import_stanford_dogs(tmp_path, tmp_path / "train.mat", tmp_path / "test.mat", names, metadata)
    with pytest.raises(ManifestError, match="folder order"):
        import_stanford_dogs(tmp_path, tmp_path / "train.mat", tmp_path / "test.mat", names[::-1], metadata,
                            expected_counts=(3, 3))
    savemat(tmp_path / "test.mat", {"file_list": np.array(test, dtype=object)[:, None],
                                   "labels": np.array([2, 1, 3])[:, None]})
    with pytest.raises(ManifestError, match="label/path mismatch"):
        import_stanford_dogs(tmp_path, tmp_path / "train.mat", tmp_path / "test.mat", names, metadata,
                            expected_counts=(3, 3))
