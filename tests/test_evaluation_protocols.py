"""Synthetic content groups and official MAT fixtures, never real model accuracy."""

import json
import cv2
import numpy as np
import pytest
from scipy.io import savemat

from src.evaluation.protocols import STRICT, OFFICIAL, DISJOINT, derive_protocol, select_pilot, fingerprint
from src.evaluation.dataset_manifest import import_stanford_dogs, validate_manifest, ManifestError


def row(i, split="test", breed="Alpha", sha=None, pixels=None):
    return dict(image_id=i, path=i+".png", species="dog", breed=breed, split=split,
                sha256=sha or i, pixel_sha256=pixels or i)


def test_union_groups_cross_split_conflicts_and_unique_exclusion_counts():
    rows = [row("train", "trainval", sha="file1", pixels="pixels1"),
            row("t1", sha="file1", pixels="pixels2"),
            row("t2", breed="Beta", sha="file2", pixels="pixels2"),
            row("t3", sha="file2", pixels="pixels3"), row("clean")]
    eligible, audit = derive_protocol(rows, DISJOINT)
    assert [r["image_id"] for r in eligible] == ["clean"]
    assert len(audit["duplicate_groups"]) == 1
    assert len(audit["duplicate_groups"][0]["members"]) == 4
    assert audit["excluded_unique_images"] == 3
    assert audit["exclusion_reason_counts"] == {"content_in_training_pool": 3, "conflicting_test_labels": 3}
    assert derive_protocol(rows, OFFICIAL)[1]["excluded_unique_images"] == 0
    with pytest.raises(ValueError, match="strict"):
        derive_protocol(rows, STRICT)


def test_conflicting_group_excludes_every_member():
    rows = [row("a", breed="Alpha", pixels="same"), row("b", breed="Beta", pixels="same"),
            row("c", breed="Alpha", pixels="same"), row("d")]
    selected, audit = derive_protocol(rows, DISJOINT)
    assert [r["image_id"] for r in selected] == ["d"]
    assert audit["excluded_unique_images"] == 3


def test_same_label_group_retains_stable_representative_independent_of_order():
    rows = [row("z", pixels="same"), row("a", pixels="same"), row("b", pixels="same")]
    selected, audit = derive_protocol(rows, DISJOINT)
    assert [r["image_id"] for r in selected] == ["a"]
    assert audit["excluded_unique_images"] == 2
    assert derive_protocol(list(reversed(rows)), DISJOINT) == (selected, audit)


def test_pilot_seeded_order_independent_and_up_to_two_per_breed():
    rows = [row(str(i), breed="Alpha" if i < 10 else "Beta") for i in range(11)]
    chosen = select_pilot(rows, 42)
    assert len(chosen) == 3
    assert chosen == select_pilot(rows[::-1], 42)
    assert chosen != select_pilot(rows, 43)
    assert fingerprint(chosen) == fingerprint(select_pilot([dict(r, checkpoint="future") for r in rows], 42))
    with pytest.raises(ValueError, match="Duplicate"):
        select_pilot(rows + rows[:1])


def test_selected_fingerprint_alone_does_not_lock_unselected_pool():
    rows = [row(str(i)) for i in range(10)]
    chosen = select_pilot(rows, 42)
    unselected = next(r for r in rows if r not in chosen)
    changed = [dict(r, sha256="changed-content") if r is unselected else dict(r) for r in rows]
    assert fingerprint(select_pilot(changed,42)) == fingerprint(chosen)
    assert fingerprint(changed) != fingerprint(rows)


@pytest.mark.parametrize("field,value", [("image_id","other"),("breed","Beta"),("species","cat"),
                                         ("sha256","other-bytes"),("pixel_sha256","other-pixels")])
def test_comparison_fingerprint_binds_identity_truth_and_content(field, value):
    original = row("test")
    assert fingerprint([original]) != fingerprint([dict(original,**{field:value})])


@pytest.fixture
def dog_manifest(tmp_path, monkeypatch):
    # Synthetic MAT fixtures only; production protocol enforces 12,000/8,580 and 120 breeds.
    monkeypatch.setattr("src.evaluation.dataset_manifest.STANFORD_COUNTS", {"trainval":3,"test":7})
    monkeypatch.setattr("src.evaluation.dataset_manifest.STANFORD_BREEDS", 3)
    names = ["Alpha", "Beta", "Gamma"]
    specs = [("train", 0, "train", 1), ("train", 1, "train", 2), ("train", 2, "train", 3),
             ("test", 0, "cross", 1), ("test", 1, "b3", 4), ("test", 1, "b1", 4),
             ("test", 1, "b2", 4), ("test", 0, "conflict", 5), ("test", 2, "conflict", 5),
             ("test", 2, "clean", 6)]
    lists = {"train": [], "test": []}
    for split, label, name, value in specs:
        folder = tmp_path / f"n{label:08d}-{names[label].lower()}"
        folder.mkdir(exist_ok=True)
        path = folder / f"{name}.png"
        cv2.imwrite(str(path), np.full((12, 12, 3), value, np.uint8))
        lists[split].append((path.relative_to(tmp_path).as_posix(), label+1))
    for split, values in lists.items():
        savemat(tmp_path/f"{split}.mat", {"file_list": np.array([p for p,l in values],dtype=object)[:,None],
                                         "labels": np.array([l for p,l in values])[:,None]})
    provenance = tmp_path/"authority.json"
    provenance.write_text(json.dumps(dict(dataset_id="synthetic", dataset_version="fixture",
        membership_authority="synthetic owner", checkpoint_sha256=["a"*64])))
    metadata, rows = import_stanford_dogs(tmp_path, tmp_path/"train.mat", tmp_path/"test.mat",
                                         names, provenance, expected_counts=(3,7))
    path = tmp_path/"manifest.json"
    document = dict(schema_version=1, datasets={"dog":metadata}, images=rows)
    return path, document, {"dog":names}, provenance


def save(fixture, protocol):
    path, document, names, _ = fixture
    document["protocol"] = protocol
    path.write_text(json.dumps(document))
    return path, names


def test_named_protocols_validate_full_sources_and_strict_remains_default(dog_manifest):
    path, document, names, _ = dog_manifest
    path.write_text(json.dumps(document))
    with pytest.raises(ManifestError, match="Duplicate"):
        validate_manifest(path,names)
    eligible, audit = validate_manifest(*save(dog_manifest, OFFICIAL), {"dog":"a"*64})
    assert len(eligible)==7 and audit["total_images_checked"]==10
    assert "NOT leakage-free" in audit["protocol_audit"]["warning"]
    eligible, audit = validate_manifest(*save(dog_manifest, DISJOINT), {"dog":"a"*64})
    assert len(eligible)==2 and audit["protocol_audit"]["excluded_unique_images"]==5
    assert sum(r["eligible"] for r in audit["protocol_audit"]["per_breed"])==2
    document["images"].pop(0)  # Even excluded/training rows remain mandatory.
    with pytest.raises(ManifestError, match="count mismatch"):
        validate_manifest(*save(dog_manifest, DISJOINT))


@pytest.mark.parametrize("protocol", [OFFICIAL, DISJOINT])
def test_protocol_does_not_bypass_checkpoint_or_identity_validation(dog_manifest, protocol):
    with pytest.raises(ManifestError, match="Checkpoint not covered"):
        validate_manifest(*save(dog_manifest,protocol), {"dog":"b"*64})
    dog_manifest[1]["images"][-1]["image_id"] = dog_manifest[1]["images"][0]["image_id"]
    with pytest.raises(ManifestError, match="image ID"):
        validate_manifest(*save(dog_manifest,protocol))


def test_protocol_restricted_to_stanford_and_unknown_protocol_rejected(dog_manifest):
    with pytest.raises(ManifestError, match="Unknown evaluation"):
        validate_manifest(*save(dog_manifest,"ignore_duplicates"))
    dog_manifest[1]["datasets"]["cat"] = dog_manifest[1]["datasets"]["dog"]
    with pytest.raises(ManifestError, match="restricted"):
        validate_manifest(*save(dog_manifest,OFFICIAL))


def test_named_protocol_rejects_truncated_official_counts(dog_manifest):
    dog_manifest[1]["datasets"]["dog"]["expected_counts"]["test"] = 6
    with pytest.raises(ManifestError, match="full official counts"):
        validate_manifest(*save(dog_manifest,OFFICIAL))


def test_draft_can_audit_data_but_cannot_authorize_inference(dog_manifest):
    path, document, names, authority = dog_manifest
    from src.breed_classifier import file_sha256
    original = json.loads(authority.read_text());original["membership_authority"]=""
    authority.write_text(json.dumps(original))
    document["datasets"]["dog"]["membership_authority"]=""
    document["datasets"]["dog"]["source_artifacts"][0]["sha256"]=file_sha256(authority)
    document["approval_state"]="draft"
    save(dog_manifest,DISJOINT)
    eligible,audit=validate_manifest(path,names,draft=True)
    assert len(eligible)==2 and audit["status"]=="draft_not_approved"
    with pytest.raises(ManifestError,match="Draft manifest"):
        validate_manifest(path,names)
    with pytest.raises(ManifestError,match="cannot authorize checkpoints"):
        validate_manifest(path,names,{"dog":"a"*64},draft=True)
