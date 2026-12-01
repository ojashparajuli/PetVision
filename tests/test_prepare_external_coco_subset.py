import json

import pytest

import scripts.prepare_external_coco_subset as prep


def record(image_id, categories=()):
    return {"image_id": image_id, "file_name": f"{image_id:012d}.jpg",
            "width": 100, "height": 50,
            "objects": [{"category_id": c, "bbox": [10, 5, 20, 10]}
                        for c in categories]}


# ------------------------------------------------------------------ grouping

@pytest.mark.parametrize("categories, group", [
    (set(), "negative"),
    ({17}, "cats_only"),
    ({18}, "dogs_only"),
    ({17, 18}, "mixed"),
])
def test_group_of(categories, group):
    assert prep.group_of(categories) == group


# ----------------------------------------------------------------- selection

def pools():
    return {
        "cats_only": [record(i, [17]) for i in range(100, 160)],
        "dogs_only": [record(i, [18]) for i in range(200, 230)],
        "mixed": [],
        "negative": [record(i) for i in range(300, 400)],
    }


def test_select_respects_targets_and_availability():
    selected = prep.select(pools())
    groups = [prep.group_of({o["category_id"] for o in r["objects"]})
              for r in selected]

    assert groups.count("cats_only") == 40
    assert groups.count("dogs_only") == 30   # only 30 available
    assert groups.count("mixed") == 0        # none available
    assert groups.count("negative") == 20


def test_select_is_deterministic_and_order_independent():
    shuffled = {k: list(reversed(v)) for k, v in pools().items()}

    assert prep.select(pools()) == prep.select(pools()) == prep.select(shuffled)


def test_select_has_no_duplicates():
    ids = [r["image_id"] for r in prep.select(pools())]

    assert len(ids) == len(set(ids))


# ----------------------------------------------------------- label conversion

def test_yolo_line_normalizes_and_maps_classes():
    line = prep.to_yolo_line({"category_id": 17, "bbox": [10, 5, 20, 10]},
                             100, 50)

    assert line == "15 0.200000 0.200000 0.200000 0.200000"


def test_yolo_line_maps_dog_class():
    line = prep.to_yolo_line({"category_id": 18, "bbox": [0, 0, 100, 50]},
                             100, 50)

    assert line.startswith("16 0.500000 0.500000 1.000000 1.000000")


def test_yolo_line_clips_boxes_to_image():
    line = prep.to_yolo_line({"category_id": 17, "bbox": [-10, -10, 60, 40]},
                             100, 50)
    _, cx, cy, w, h = map(float, line.split())

    assert (cx, cy, w, h) == pytest.approx((0.25, 0.3, 0.5, 0.6))


def test_yolo_line_rejects_empty_box():
    with pytest.raises(ValueError):
        prep.to_yolo_line({"category_id": 17, "bbox": [120, 10, 5, 5]},
                          100, 50)


# ------------------------------------------------------------- verification

@pytest.fixture
def dataset_dirs(tmp_path, monkeypatch):
    development, external = tmp_path / "coco", tmp_path / "external"
    (development / "images").mkdir(parents=True)
    for folder in ("images", "labels"):
        (external / folder).mkdir(parents=True)
    monkeypatch.setattr(prep, "DEVELOPMENT_DIR", development)
    monkeypatch.setattr(prep, "OUTPUT_DIR", external)
    return development, external


def write_files(external, selected):
    for r in selected:
        (external / "images" / r["file_name"]).write_bytes(b"jpg")
        (external / "labels" / r["file_name"].replace(".jpg", ".txt")) \
            .write_text("")


def test_verify_accepts_disjoint_subset(dataset_dirs):
    _, external = dataset_dirs
    selected = [record(1, [17]), record(2)]
    write_files(external, selected)

    prep.verify(selected, excluded_ids={99})


def test_verify_rejects_overlapping_ids(dataset_dirs):
    _, external = dataset_dirs
    selected = [record(1, [17]), record(2)]
    write_files(external, selected)

    with pytest.raises(ValueError, match="Overlap"):
        prep.verify(selected, excluded_ids={2})


def test_verify_rejects_overlapping_file_names(dataset_dirs):
    development, external = dataset_dirs
    selected = [record(1, [17])]
    write_files(external, selected)
    (development / "images" / selected[0]["file_name"]).write_bytes(b"jpg")

    with pytest.raises(ValueError, match="File names"):
        prep.verify(selected, excluded_ids=set())


def test_verify_rejects_duplicates(dataset_dirs):
    _, external = dataset_dirs
    selected = [record(1, [17]), record(1, [17])]
    write_files(external, selected)

    with pytest.raises(ValueError, match="Duplicate"):
        prep.verify(selected, excluded_ids=set())


def test_verify_rejects_missing_label(dataset_dirs):
    _, external = dataset_dirs
    selected = [record(1, [17]), record(2)]
    write_files(external, selected)
    (external / "labels" / "000000000002.txt").unlink()

    with pytest.raises(ValueError, match="labels"):
        prep.verify(selected, excluded_ids=set())


def test_real_external_subset_is_disjoint_if_present():
    """Guards the generated data when it exists (data/ is not in Git)."""
    external = prep.OUTPUT_DIR / "selected_annotations.json"
    development = prep.DEVELOPMENT_DIR / "selected_annotations.json"
    if not (external.exists() and development.exists()):
        pytest.skip("COCO subsets not prepared on this machine")

    ext_ids = {r["image_id"] for r in json.loads(external.read_text())}
    dev_ids = {r["image_id"] for r in json.loads(development.read_text())}

    assert ext_ids and not ext_ids & dev_ids
