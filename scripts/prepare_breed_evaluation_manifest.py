"""Import authoritative split files, validate every image, and save a manifest."""

import argparse
from pathlib import Path

from src.breed_classifier import read_class_names
from src.evaluation.dataset_manifest import (
    import_cat_splits, import_stanford_dogs, validate_manifest, write_json_new,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dog-root", type=Path)
    parser.add_argument("--dog-train-list", type=Path)
    parser.add_argument("--dog-test-list", type=Path)
    parser.add_argument("--dog-provenance", type=Path)
    parser.add_argument("--cat-root", type=Path)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--cat-{split}", type=Path)
    parser.add_argument("--cat-provenance", type=Path)
    parser.add_argument("--dog-classes", type=Path, default=Path("models/dogs/class_names.json"))
    parser.add_argument("--cat-classes", type=Path, default=Path("models/cats/class_names.json"))
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".audit.json").exists():
        parser.error("Output already exists; choose a new manifest name")
    datasets, rows, names = {}, [], {}
    for species, fields in (("dog", (args.dog_root, args.dog_train_list, args.dog_test_list, args.dog_provenance)),
                            ("cat", (args.cat_root, args.cat_train, args.cat_validation, args.cat_test, args.cat_provenance))):
        if not any(fields):
            continue
        if not all(fields):
            parser.error(f"Supply all {species} root, split and provenance arguments")
        names[species] = read_class_names(getattr(args, f"{species}_classes"))
        if species == "dog":
            metadata, imported = import_stanford_dogs(*fields[:3], names[species], fields[3])
        else:
            metadata, imported = import_cat_splits(fields[0], dict(zip(
                ("train", "validation", "test"), fields[1:4])), fields[4])
        datasets[species] = metadata
        rows.extend(imported)
    if not datasets:
        parser.error("Supply at least one authoritative dataset")
    # A failed validation must never leave an apparently ready final manifest.
    pending = args.output.with_suffix(args.output.suffix + ".pending")
    write_json_new(pending, {"schema_version": 1, "datasets": datasets, "images": rows})
    try:
        _, audit = validate_manifest(pending, names)
        pending.rename(args.output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    audit["manifest_path"] = str(args.output.resolve())
    write_json_new(args.output.with_suffix(".audit.json"), audit)
    print(f"Verified {audit['test_images']} test images; wrote {args.output}")


if __name__ == "__main__":
    main()
