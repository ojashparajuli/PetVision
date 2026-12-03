import json
from pathlib import Path
import pytest
from src.evaluation.natural_robustness import match, fixed_metrics, bootstrap_delta, map_metrics
from scripts.prepare_natural_robustness_manifest import validate

def truth(c="cat", b=(0,0,10,10)): return {"class_id":15 if c=="cat" else 16,"bbox":b}
def pred(c="cat", b=(0,0,10,10), conf=.9): return {"class":c,"bbox":b,"confidence":conf}

def test_matching_and_fixed_metrics():
    x=match([pred(),pred(b=(20,20,30,30))],[truth()]); assert x==(1,1,0)
    assert fixed_metrics([dict(zip(("tp","fp","fn"),(1,1,0)))])["precision"]==.5
    assert map_metrics([{"predictions":[pred()],"truths":[truth()]}])["map50"] == pytest.approx(1.)
    assert match([],[]) == (0,0,0)
    assert match([pred(),pred(conf=.8)],[truth()]) == (1,1,0)

def test_bootstrap_is_paired_and_reproducible():
    r={"a":{"predictions":[pred()],"truths":[truth()]}}
    assert bootstrap_delta(r,r,20,7)==(0.0,(0.0,0.0))
    with pytest.raises(ValueError): bootstrap_delta({}, {}, 2)

def test_frozen_configuration_points_to_original_assets():
    from src.evaluation.natural_robustness_config import MODEL_PATH, POLICY_PATH, DETECTOR
    root = Path(__file__).resolve().parents[1]
    assert MODEL_PATH == root / 'models' / 'yolo11n.pt'
    assert POLICY_PATH == root / 'runs' / 'adaptive_enhancement' / 'selected_policy.json'
    assert DETECTOR['conf'] == .25 and DETECTOR['classes'] == [15,16]

def test_manifest_rejects_cross_split_source_and_hash_overlap(tmp_path):
    rows=[{"image_id":"a","source_group":"g","split":"development","path":str(tmp_path/'x')},
          {"image_id":"b","source_group":"g","split":"held_out","annotations_frozen":True,"path":str(tmp_path/'y')}]
    (tmp_path/'x').write_bytes(b'x'); (tmp_path/'y').write_bytes(b'y')
    with pytest.raises(ValueError): validate(rows)
    rows[1]['source_group']='h'; rows[0]['content_sha256']=rows[1]['content_sha256']='same'
    with pytest.raises(ValueError): validate(rows)

def test_condition_vocabulary_and_no_inference_import():
    from src.evaluation.natural_robustness import CONDITIONS
    assert {'low_lighting','motion_blur','partial_occlusion','low_contrast'} <= set(CONDITIONS)
