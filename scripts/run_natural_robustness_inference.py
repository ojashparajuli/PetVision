"""Run the paired standard/adaptive detector experiment.

This command is intentionally separate from reporting. It references the
original PetVision checkpoint and policy, writes only to the requested output,
and uses the same decoded image, detector settings, device and precision for
both arms. It is not run by the test suite.
"""
import argparse, json, time
from pathlib import Path
import cv2
from src.evaluation.natural_robustness_config import MODEL_PATH, POLICY_PATH, DETECTOR

def validate_inference_manifest(path):
    data=json.loads(Path(path).read_text()); status=data.get("status", "")
    rows=data.get("rows", [])
    retrospective=status == "retrospective_not_held_out" and all(r.get("retrospective") for r in rows)
    approved=status in {"approved_held_out", "approved_fresh"} and rows and all(r.get("annotations_frozen") for r in rows)
    if not (retrospective or approved):
        raise RuntimeError("manifest is not approved for inference; retrospective or approved frozen annotations required")
    return rows

def frozen_policy():
    from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer, EnhancementThresholds
    saved=json.loads(Path(POLICY_PATH).read_text())["thresholds"]
    current=EnhancementThresholds().__dict__
    if saved != current: raise RuntimeError(f"frozen policy mismatch: {saved} != {current}")
    return AdaptiveEnhancer(EnhancementThresholds(**saved))

def run(manifest, output, device=None):
    from src.detection.yolo_detector import YOLODetector
    rows=validate_inference_manifest(manifest)
    if not rows: raise ValueError("manifest has no rows")
    enhancer=frozen_policy()
    detector=YOLODetector(MODEL_PATH, confidence=DETECTOR["conf"], device=device,
                          imgsz=DETECTOR["imgsz"], iou=DETECTOR["iou"], max_det=DETECTOR["max_det"])
    import torch
    cuda_device = detector.device if isinstance(detector.device, int) and torch.cuda.is_available() else None
    def sync():
        if cuda_device is not None: torch.cuda.synchronize(cuda_device)
    output=Path(output); output.mkdir(parents=True, exist_ok=True); results={}
    for row in rows:
        image=cv2.imread(row["path"], cv2.IMREAD_COLOR)
        if image is None: raise FileNotFoundError(row["path"])
        sync(); t=time.perf_counter(); standard=detector.detect(image); sync(); standard_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter(); enhanced=enhancer.process(image); sync(); adaptive=detector.detect(enhanced.image); sync(); adaptive_ms=(time.perf_counter()-t)*1000
        def clean(items): return [{"class":d["species"],"class_id":15 if d["species"]=="cat" else 16,"confidence":d["confidence"],"bbox":[float(x) for x in d["bbox"]]} for d in items]
        truth=row.get("truths",[])
        results[row["image_id"]]={"standard":{"predictions":clean(standard),"truths":truth,"latency_ms":standard_ms,"enhancement_action":"none"},"adaptive":{"predictions":clean(adaptive),"truths":truth,"latency_ms":adaptive_ms,"enhancement_action":enhanced.action.value},"adaptive_action":enhanced.action.value}
    (output/"predictions.json").write_text(json.dumps(results,indent=2))
    return results

def main():
    p=argparse.ArgumentParser(); p.add_argument("manifest"); p.add_argument("output"); p.add_argument("--device",default=None); a=p.parse_args(); run(a.manifest,a.output,a.device)
if __name__=="__main__": main()
