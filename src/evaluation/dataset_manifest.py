"""Import existing memberships and reject unverifiable or leaking datasets.

No function in this module creates a random split. Provenance statements are
supplied by the training owner; validation checks their artifacts and contents,
not the historical truth of an attestation.
"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import cv2
import numpy as np

from src.breed_classifier import file_sha256
from src.evaluation.protocols import (STRICT, OFFICIAL, DISJOINT, CAT_DISJOINT,
                                      PROTOCOLS, MIN_IMAGE_DIMENSION, derive_protocol)

STANFORD_COUNTS = {"trainval": 12000, "test": 8580}
STANFORD_BREEDS = 120


class ManifestError(ValueError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def resolve_image(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ManifestError("Image paths must be relative POSIX paths")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ManifestError(f"Image path escapes dataset root: {relative}")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ManifestError(f"Missing image or path outside root: {path}")
    return path


def inspect_image(path, *, historical_dimensions=False):
    # The decoder and channel convention match the production pipeline.
    data = Path(path).read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or (not historical_dimensions and min(image.shape[:2]) < MIN_IMAGE_DIMENSION):
        raise ManifestError(f"Undecodable or too-small image: {path}")
    pixels = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
    return hashlib.sha256(data).hexdigest(), pixels, list(image.shape)


def artifact(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def import_cat_splits(root, manifests, metadata_path, class_names=None):
    """Import evaluation CSVs or original runtime filename/label CSVs unchanged."""
    if set(manifests) != {"train", "validation", "test"}:
        raise ManifestError("Cats require authoritative train, validation and test CSVs")
    metadata = read_json(metadata_path)
    rows = []
    for split, path in manifests.items():
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"image_id", "path", "species", "breed", "sha256"}
            fields = set(reader.fieldnames or [])
            runtime_format = {"image_id", "filename", "label", "breed", "sha256"} <= fields and not required <= fields
            if runtime_format and class_names is None:
                raise ManifestError("Original cat runtime CSVs require the ordered class mapping")
            if not runtime_format and not required <= fields:
                raise ManifestError(f"Authoritative CSV lacks {required}: {path}")
            for row in reader:
                if runtime_format:
                    try:
                        label = int(row["label"])
                        if not 0 <= label < len(class_names) or class_names[label] != row["breed"] or \
                                PurePosixPath(row["filename"]).parts[0] != row["breed"]:
                            raise ValueError("label/path mismatch")
                    except (ValueError, IndexError) as exc:
                        raise ManifestError("Original cat label/path disagrees with ordered mapping") from exc
                    row = dict(row, path=row["filename"], species="cat")
                if row["species"] != "cat":
                    raise ManifestError("Cat split contains a non-cat species")
                rows.append({key: row[key] for key in required} | {
                    "split": split, "group_id": row.get("group_id", "")})
    metadata["root"] = str(Path(root).resolve())
    metadata["source_artifacts"] = [artifact(metadata_path)] + [artifact(p) for p in manifests.values()]
    metadata["source_format"] = "cat_csv"
    metadata["source_roles"] = {"metadata": str(Path(metadata_path).resolve()),
                                **{k: str(Path(v).resolve()) for k, v in manifests.items()}}
    return metadata, rows


def _mat_paths(path):
    from scipy.io import loadmat
    contents = loadmat(path)
    if "file_list" not in contents or "labels" not in contents:
        raise ManifestError("Stanford lists must contain file_list and labels")
    paths = []
    for item in contents["file_list"].ravel():
        while isinstance(item, np.ndarray):
            if item.size != 1:
                raise ManifestError("Invalid Stanford file_list entry")
            item = item.item()
        if not isinstance(item, str):
            raise ManifestError("Invalid Stanford filename")
        paths.append(item)
    labels = contents["labels"].ravel()
    if len(labels) != len(paths) or any(float(x) != int(x) for x in labels):
        raise ManifestError("Invalid Stanford labels")
    return list(zip(paths, map(int, labels)))


def import_stanford_dogs(root, train_list, test_list, class_names, metadata_path,
                         *, expected_counts=(12000, 8580)):
    """Preserve official trainval/test membership; do not regenerate validation.

    expected_counts exists for small synthetic unit fixtures. The CLI always
    requires the official 12,000 / 8,580 memberships.
    """
    lists = {"trainval": _mat_paths(train_list), "test": _mat_paths(test_list)}
    if tuple(len(lists[k]) for k in ("trainval", "test")) != expected_counts:
        raise ManifestError("Official Stanford Dogs split counts do not match")
    folders = sorted({PurePosixPath(p).parts[0] for values in lists.values() for p, _ in values})
    names = [folder.split("-", 1)[-1].replace("_", " ").title() for folder in folders]
    if names != class_names:
        raise ManifestError("Stanford folder order disagrees with ordered breed mapping")
    rows = []
    for split, values in lists.items():
        for relative, label in values:
            folder = PurePosixPath(relative).parts[0]
            if not 1 <= label <= len(names) or folders[label - 1] != folder:
                raise ManifestError(f"Stanford label/path mismatch: {relative}")
            path = resolve_image(root, relative)
            rows.append({"image_id": f"dog:{relative}", "path": relative, "species": "dog",
                         "breed": names[label - 1], "split": split, "sha256": file_sha256(path)})
    metadata = read_json(metadata_path)
    metadata.update(root=str(Path(root).resolve()),
                    expected_counts=dict(zip(("trainval", "test"), expected_counts)),
                    source_artifacts=[artifact(metadata_path), artifact(train_list), artifact(test_list)])
    metadata["source_format"] = "stanford_mat"
    metadata["source_roles"] = {"metadata": str(Path(metadata_path).resolve()),
                                "trainval": str(Path(train_list).resolve()),
                                "test": str(Path(test_list).resolve())}
    return metadata, rows


def validate_source_membership(species, metadata, rows, names):
    """Reconcile derived records with the hashed, owner-supplied source files."""
    roles = metadata.get("source_roles", {})
    required = {"metadata", "trainval", "test"} if species == "dog" else {"metadata", "train", "validation", "test"}
    if set(roles) != required or set(roles.values()) != {s["path"] for s in metadata["source_artifacts"]}:
        raise ManifestError("Missing or inconsistent authoritative source roles")
    original = read_json(roles["metadata"])
    # All owner-supplied evidence must survive unchanged, including optional
    # confirmation quotes and historical metrics, not just the checkpoint list.
    generated = {"root", "expected_counts", "source_artifacts", "source_format", "source_roles"}
    for key in (original.keys() | metadata.keys()) - generated:
        if original.get(key) != metadata.get(key):
            raise ManifestError(f"Provenance disagrees with authoritative metadata: {key}")
    fields = ("image_id", "path", "species", "breed", "split")
    if species == "cat":
        if metadata.get("source_format") != "cat_csv" or original.get("expected_counts") != metadata["expected_counts"]:
            raise ManifestError("Cat source format/counts disagree with authority")
        _, expected = import_cat_splits(metadata["root"], {k: roles[k] for k in ("train", "validation", "test")}, roles["metadata"], names)
        fields += ("sha256", "group_id")
    else:
        if metadata.get("source_format") != "stanford_mat":
            raise ManifestError("Missing Stanford source format")
        lists = {k: _mat_paths(roles[k]) for k in ("trainval", "test")}
        if {k: len(v) for k, v in lists.items()} != metadata["expected_counts"]:
            raise ManifestError("Stanford source counts disagree")
        folders = sorted({PurePosixPath(p).parts[0] for values in lists.values() for p, _ in values})
        if [f.split("-", 1)[-1].replace("_", " ").title() for f in folders] != names:
            raise ManifestError("Stanford folder order disagrees with ordered breed mapping")
        expected = []
        for split, values in lists.items():
            for relative, label in values:
                if not 1 <= label <= len(names) or PurePosixPath(relative).parts[0] != folders[label - 1]:
                    raise ManifestError("Stanford label/path mismatch")
                expected.append(dict(image_id=f"dog:{relative}", path=relative, species="dog",
                                     breed=names[label - 1], split=split))
    def membership(records):
        return Counter(tuple(r.get(k, "") for k in fields) for r in records)
    if membership(expected) != membership(rows):
        raise ManifestError("Prepared membership disagrees with authoritative split sources")


def validate_manifest(path, class_names, checkpoint_hashes=None, *, draft=False):
    """Check ALL train/val/test images, then return test rows and a full audit.

    Exact file duplicates and identical decoded pixels are rejected even within
    one split. No rows are removed automatically. Near-duplicates need a separate
    human/source-group audit; hashes cannot establish their absence.
    """
    manifest_bytes = Path(path).read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("datasets"), dict):
        raise ManifestError("Unsupported manifest schema")
    datasets, rows = manifest["datasets"], manifest.get("images")
    if not datasets or not set(datasets) <= {"dog", "cat"} or not isinstance(rows, list) or not rows:
        raise ManifestError("Manifest needs dog/cat datasets and image records")
    protocol = manifest.get("protocol", STRICT)
    if protocol not in PROTOCOLS:
        raise ManifestError("Unknown evaluation protocol")
    if protocol in (OFFICIAL, DISJOINT) and (set(datasets) != {"dog"} or
            datasets["dog"].get("source_format") != "stanford_mat" or
            set(datasets["dog"].get("expected_counts", {})) != {"trainval", "test"}):
        raise ManifestError("Stanford protocols are restricted to official dog MAT memberships")
    if protocol in (OFFICIAL, DISJOINT) and (datasets["dog"]["expected_counts"] != STANFORD_COUNTS or
                                len(class_names.get("dog", [])) != STANFORD_BREEDS):
        raise ManifestError("Stanford protocol requires full official counts and breed mapping")
    if protocol == CAT_DISJOINT and (set(datasets) != {"cat"} or
            datasets["cat"].get("source_format") != "cat_csv" or
            set(datasets["cat"].get("expected_counts", {})) != {"train", "validation", "test"}):
        raise ManifestError("Cat protocol is restricted to authoritative cat CSV memberships")
    if draft:
        if manifest.get("approval_state") != "draft" or checkpoint_hashes is not None:
            raise ManifestError("Draft inspection requires an explicitly draft manifest and cannot authorize checkpoints")
    elif manifest.get("approval_state", "approved") != "approved":
        raise ManifestError("Draft manifest cannot authorize evaluation; owner confirmation is required")
    for species, metadata in datasets.items():
        for field in ("dataset_id", "dataset_version", "membership_authority"):
            if draft and field == "membership_authority" and metadata.get(field) == "":
                continue
            if not isinstance(metadata.get(field), str) or not metadata[field].strip() or \
                    ("<" in metadata[field] and ">" in metadata[field]):
                raise ManifestError(f"Missing provenance field: {species}.{field}")
        hashes = metadata.get("checkpoint_sha256", [])
        if not isinstance(hashes, list) or not hashes or not all(valid_hash(h) for h in hashes):
            raise ManifestError(f"Missing checkpoint provenance for {species}")
        if checkpoint_hashes is not None and checkpoint_hashes.get(species) not in hashes:
            raise ManifestError(f"Checkpoint not covered by {species} split provenance")
        counts = metadata.get("expected_counts", {})
        allowed = ({"trainval", "test"}, {"train", "validation", "test"})
        if set(counts) not in allowed or any(type(n) is not int or n <= 0 for n in counts.values()):
            raise ManifestError(f"Authoritative split counts missing for {species}")
        if species == "cat" and set(counts) != {"train", "validation", "test"}:
            raise ManifestError("Cat provenance needs separate train / validation / test memberships")
        if not metadata.get("source_artifacts"):
            raise ManifestError("Missing authoritative source artifacts")
        for source in metadata["source_artifacts"]:
            if not valid_hash(source.get("sha256")) or file_sha256(source["path"]) != source["sha256"]:
                raise ManifestError(f"Changed provenance artifact: {source.get('path')}")
    seen_ids, seen_paths, seen_bytes, seen_pixels, groups = {}, {}, {}, {}, {}
    counts = {s: Counter() for s in datasets}
    inspected, dimension_violations = [], []
    for row in rows:
        species, breed, split = row.get("species"), row.get("breed"), row.get("split")
        if species not in datasets or species not in class_names or breed not in class_names[species]:
            raise ManifestError(f"Unknown species / breed: {species} / {breed}")
        if split not in datasets[species]["expected_counts"]:
            raise ManifestError(f"Unknown split: {split}")
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id.strip():
            raise ManifestError("Missing stable image_id")
        image_path = resolve_image(datasets[species]["root"], row.get("path"))
        # Only the named cat protocol separates decoding from eligibility.
        # All pixels are hashed; undersized test rows are excluded by derive_protocol.
        digest, pixels, shape = inspect_image(image_path, historical_dimensions=protocol == CAT_DISJOINT)
        if min(shape[:2]) < MIN_IMAGE_DIMENSION:
            dimension_violations.append(dict(image_id=image_id, path=row["path"], species=species,
                breed=breed, split=split, shape=shape, minimum_dimension=MIN_IMAGE_DIMENSION,
                role="test_eligibility" if split == "test" else "historical_quality"))
        if not valid_hash(row.get("sha256")) or row["sha256"] != digest:
            raise ManifestError(f"Content hash mismatch: {image_id}")
        for seen, key, name in ((seen_ids, image_id, "image ID"), (seen_paths, str(image_path), "path"),
                                (seen_bytes, digest, "content"), (seen_pixels, pixels, "decoded pixels")):
            if key in seen:
                if protocol == STRICT or name in ("image ID", "path"):
                    raise ManifestError(f"Duplicate {name} / split overlap: {seen[key]} and {image_id}")
            seen[key] = image_id
        group = row.get("group_id")
        if group:
            if group in groups and groups[group] != split:
                raise ManifestError(f"Source group leaks across splits: {group}")
            groups[group] = split
        counts[species][split] += 1
        inspected.append(dict(row, resolved_path=str(image_path), pixel_sha256=pixels, shape=shape))
    for species, actual in counts.items():
        if dict(actual) != datasets[species]["expected_counts"]:
            raise ManifestError(f"Membership count mismatch for {species}: {dict(actual)}")
        validate_source_membership(species, datasets[species],
                                   [r for r in rows if r["species"] == species], class_names[species])
        for source in datasets[species]["source_artifacts"]:
            if file_sha256(source["path"]) != source["sha256"]:
                raise ManifestError("Provenance artifact changed during preflight")
    if file_sha256(path) != manifest_digest:
        raise ManifestError("Manifest changed during preflight")
    tests, protocol_audit = derive_protocol(inspected, protocol)
    if not tests:
        raise ManifestError("Protocol leaves no eligible test images")
    audit = {"status": "draft_not_approved" if draft else "verified", "manifest_path": str(Path(path).resolve()),
             "manifest_sha256": manifest_digest, "datasets": datasets,
             "counts": {k: dict(v) for k, v in counts.items()}, "total_images_checked": len(rows),
             "test_images": len(tests), "byte_duplicates": len(rows) - len(seen_bytes),
             "pixel_duplicates": len(rows) - len(seen_pixels), "protocol_audit": protocol_audit,
             "dimension_violations": dimension_violations,
             "limitations": ["Authority and checkpoint training coverage are owner attestations.",
                             "Near-duplicate / upstream pretraining independence is not proven."]}
    return sorted(tests, key=lambda r: r["image_id"]), audit
