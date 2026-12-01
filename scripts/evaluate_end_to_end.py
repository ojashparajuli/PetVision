"""Run a verified held-out A/B/C evaluation, or an explicitly unscored smoke test."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from src.breed_classifier import ResNetBreedClassifier, file_sha256, read_class_names, resolve_device
from src.detection.yolo_detector import YOLODetector
from src.petvision_pipeline import PetVisionPipeline
from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer, EnhancementThresholds
from src.evaluation.dataset_manifest import validate_manifest, write_json_new
from src.evaluation.end_to_end import ARMS, predict_arm, synchronize, warmup
from src.evaluation.metrics import paired_bootstrap, summarize, validate_pairs
from src.evaluation.reporting import set_status, write_results
from src.evaluation.protocols import select_pilot, fingerprint, STRICT


ROOT = Path(__file__).resolve().parents[1]
FROZEN_POLICY = {"dark_brightness": 61.4, "low_contrast": 29.3,
                 "blur_sharpness": 0.0141, "max_relative_noise": None, "min_contrast": 5.0}


def compact_prediction(row):
    """Keep metric inputs in RAM; full detection audit lives only in JSONL."""
    excluded = {"detections", "image_quality", "input_path", "input_sha256", "enhancement_action"}
    return {k: v for k, v in row.items() if k not in excluded} | {"detection_count": len(row["detections"])}


def remove_smoke_truth(row):
    row["oracle_species_input"] = row["true_species"] if row["arm"] == "A" else None
    for key in ("true_species", "true_breed", "top1_correct", "top3_correct", "species_correct"):
        row.pop(key)
    if row["status"] == "wrong_species":
        row["status"] = "classified"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--smoke", action="store_true", help="Unscored local sample compatibility check")
    result.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    result.add_argument("--output-root", type=Path, default=ROOT / "runs/end_to_end_evaluation")
    result.add_argument("--device", default="auto")
    result.add_argument("--detector-checkpoint", type=Path, default=ROOT / "models/yolo11n.pt")
    for species, folder in (("dog", "dogs"), ("cat", "cats")):
        for option, name in (("checkpoint", "best_model.pth"), ("classes", "class_names.json"), ("config", "model_config.json")):
            result.add_argument(f"--{species}-{option}", type=Path, default=ROOT / "models" / folder / name)
    result.add_argument("--confidence", type=float, default=.25)
    result.add_argument("--imgsz", type=int, default=640)
    result.add_argument("--iou", type=float, default=.7)
    result.add_argument("--max-det", type=int, default=300)
    result.add_argument("--warmup", type=int, default=3)
    result.add_argument("--bootstrap-resamples", type=int, default=2000)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--pilot", action="store_true", help="After complete validation, evaluate up to two eligible images per breed")
    result.add_argument("--pilot-seed", type=int, default=42)
    result.add_argument("--expected-selection-fingerprint", help="Require this exact image/label/content selection, e.g. for improved checkpoints")
    result.add_argument("--expected-eligible-fingerprint", help="Require the same complete eligible pool, including images outside a pilot")
    return result


def git_info():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()
    return {"revision": git("rev-parse", "HEAD"), "status": git("status", "--porcelain"),
            "branch": git("branch", "--show-current"),
            "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p)
                              for folder in ("src", "scripts") for p in sorted((ROOT / folder).rglob("*.py"))}}


def environment(device):
    packages = ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "scipy",
                "pandas", "scikit-learn", "Pillow", "matplotlib")
    return {"python": sys.version, "packages": {p: importlib.metadata.version(p) for p in packages},
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic}


def smoke_records(names):
    # Species selects A's classifier only; these samples have NO breed truth.
    samples = [("test.jpg", "dog"), ("cat.png", "cat"),
               ("mixed_pets.png", "dog"), ("no_pets.jpg", "cat")]
    records = []
    for filename, species in samples:
        path = ROOT / "data/samples" / filename
        if not path.is_file() and filename == "no_pets.jpg":
            path = ROOT / "data/samples/no_pets.png"
        if not path.is_file():
            raise FileNotFoundError(f"Smoke sample missing: {path}")
        records.append({"image_id": f"smoke:{path.name}", "species": species,
                        "breed": names[species][0], "resolved_path": str(path), "sha256": file_sha256(path)})
    return records


def run(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("run-id must be a simple directory name")
    if not 0 < args.confidence < 1 or not 0 < args.iou < 1 or args.imgsz < 32 or args.max_det < 1:
        raise ValueError("Invalid detector settings")
    if args.warmup < 1 or args.bootstrap_resamples < 1 or args.seed < 0:
        raise ValueError("Warmup/resamples must be positive and seed nonnegative")
    if args.pilot_seed < 0 or (args.smoke and (args.pilot or args.expected_selection_fingerprint or args.expected_eligible_fingerprint)):
        raise ValueError("Pilot/selection checks require a manifest and a nonnegative pilot seed")
    mode = "unscored_smoke" if args.smoke else "pilot" if args.pilot else "held_out_evaluation"
    output = args.output_root / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    set_status(output, "running", mode=mode)
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = resolve_device(args.device)
        if asdict(EnhancementThresholds()) != FROZEN_POLICY:
            raise ValueError("Adaptive policy differs from the frozen baseline")
        names = {s: read_class_names(getattr(args, f"{s}_classes")) for s in ("dog", "cat")}
        hashes = {s: file_sha256(getattr(args, f"{s}_checkpoint")) for s in names}
        if args.smoke:
            records = smoke_records(names)
            audit = {"status": "unscored_smoke", "held_out_verified": False,
                     "reason": "Demonstration images; no breed ground truth or split provenance"}
        else:
            records, audit = validate_manifest(args.manifest, names, hashes)
            manifest_bytes = args.manifest.read_bytes()
            if hashlib.sha256(manifest_bytes).hexdigest() != audit["manifest_sha256"]:
                raise ValueError("Manifest changed after preflight")
            with (output / "dataset_manifest.json").open("xb") as snapshot:
                snapshot.write(manifest_bytes)
            eligible_count = len(records)
            if args.expected_eligible_fingerprint and args.expected_eligible_fingerprint != audit["protocol_audit"]["eligible_fingerprint"]:
                raise ValueError("Complete eligible pool differs from expected eligible fingerprint")
            if args.pilot:
                records = select_pilot(records, args.pilot_seed)
            selection = {"mode": mode, "protocol": audit["protocol_audit"]["protocol"],
                         "eligible_count": eligible_count, "selected_count": len(records),
                         "eligible_fingerprint": audit["protocol_audit"]["eligible_fingerprint"],
                         "selected_fingerprint": fingerprint(records),
                         "selected_ids": [r["image_id"] for r in records],
                         "pilot_seed": args.pilot_seed if args.pilot else None,
                         "method": "seeded SHA256 rank; up to two per species/breed" if args.pilot else "all eligible images"}
            if args.expected_selection_fingerprint and args.expected_selection_fingerprint != selection["selected_fingerprint"]:
                raise ValueError("Selected images/content differ from expected selection fingerprint")
            write_json_new(output / "selection.json", selection)
        protocol = audit.get("protocol_audit", {}).get("protocol", STRICT)
        context = {"mode": mode, "protocol": protocol,
                   "protocol_warning": audit.get("protocol_audit", {}).get("warning", "Unscored smoke"),
                   "selected_fingerprint": None if args.smoke else selection["selected_fingerprint"]}
        audit.update(mode=mode)
        write_json_new(output / "dataset_provenance_audit.json", audit)
        synchronize(device)
        start = time.perf_counter()
        classifiers = {s: ResNetBreedClassifier(getattr(args, f"{s}_checkpoint"),
                       getattr(args, f"{s}_classes"), getattr(args, f"{s}_config"), str(device)) for s in names}
        for species, classifier in classifiers.items():
            if classifier.metadata["sha256"]["checkpoint"] != hashes[species] or classifier.class_names != names[species]:
                raise ValueError("Model artifacts changed between preflight and loading")
        if not args.detector_checkpoint.is_file():
            raise FileNotFoundError(args.detector_checkpoint)  # Never trigger an Ultralytics download.
        detector_hash = file_sha256(args.detector_checkpoint)
        detector = YOLODetector(args.detector_checkpoint, args.confidence, device=str(device),
                                imgsz=args.imgsz, iou=args.iou, max_det=args.max_det)
        if file_sha256(args.detector_checkpoint) != detector_hash:
            raise ValueError("Detector checkpoint changed during loading")
        if detector.model.names.get(15) != "cat" or detector.model.names.get(16) != "dog":
            raise ValueError("Detector does not have the expected COCO cat/dog mapping")
        pipeline = PetVisionPipeline(detector=detector, classifiers=classifiers, enhancer=AdaptiveEnhancer())
        synchronize(device)
        loading_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        warmup(pipeline, classifiers, names, device, args.warmup)
        warmup_ms = (time.perf_counter() - start) * 1000
        config = {**context,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "arms": ARMS, "models": {s: c.metadata for s, c in classifiers.items()},
            "detector": {"checkpoint": str(args.detector_checkpoint.resolve()),
                         "sha256": detector_hash, "classes": [15, 16],
                         "confidence": args.confidence, **detector.settings},
            "adaptive_policy": FROZEN_POLICY, "environment": environment(device), "git": git_info(),
            "loading_ms": loading_ms, "warmup_ms": warmup_ms,
            "manifest_sha256": audit.get("manifest_sha256"), "expected_images": len(records),
            "selection": "confidence desc, box area desc, xyxy asc, species asc",
            "timing": "synchronized batch-one; decoded input to audited prediction; all detections classified; no disk IO",
            "image_warmup": "One unmeasured pass per arm per image before measured passes; errors invalidate run",
            "arm_order": "ABC, BCA, CAB rotated by sorted image index",
            "bootstrap": {"seed": args.seed, "resamples": args.bootstrap_resamples,
                          "unit": "image, paired and stratified by true species"}}
        write_json_new(output / "run_config.json", config)
        rows = []
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for i, record in enumerate(records):
                # Recheck bytes immediately before decoding to catch post-preflight changes.
                data = Path(record["resolved_path"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError(f"Image changed after preflight: {record['image_id']}")
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or min(image.shape[:2]) < 8:
                    raise ValueError(f"Invalid image: {record['image_id']}")
                order = list(ARMS)
                order = order[i % 3:] + order[:i % 3]
                current = []
                image_warmup_ms = 0.0
                for arm in order:
                    warm = predict_arm(arm, image, record, pipeline, classifiers, names, device)
                    image_warmup_ms += warm["latency_ms"]
                    if warm["execution_errors"]:
                        if args.smoke:
                            remove_smoke_truth(warm)
                        stream.write(json.dumps(dict(warm, phase="image_warmup", **context), allow_nan=False) + "\n")
                        stream.flush()
                        raise RuntimeError(f"Execution errors during image warmup: {warm['execution_errors']}")
                for arm in order:
                    row = predict_arm(arm, image, record, pipeline, classifiers, names, device)
                    row.update(input_sha256=record["sha256"], input_path=record["resolved_path"])
                    row.update(context)
                    current.append(row)
                    row["image_warmup_total_ms"] = image_warmup_ms
                    if args.smoke:
                        # Remove fabricated truth / correctness before any serialized output.
                        remove_smoke_truth(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(compact_prediction(row))
                if any(r["execution_errors"] for r in current):
                    raise RuntimeError(f"Execution errors on {record['image_id']}; no successful metrics will be published")
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{len(records)} images", flush=True)
        if args.smoke:
            smoke = {"status": "smoke_complete", "held_out_accuracy_measured": False,
                     "images": len(records), "predictions": len(rows), "loading_ms": loading_ms,
                     "warmup_ms": warmup_ms, "device": str(device),
                     "results": [{"image_id": r["image_id"], "arm": r["arm"], "status": r["status"],
                                  "detections": r["detection_count"], "latency_ms": r["latency_ms"]} for r in rows]}
            write_json_new(output / "smoke_summary.json", smoke)
            set_status(output, "smoke_complete", held_out_accuracy_measured=False)
        else:
            paired = validate_pairs(rows)
            if len(paired["A"]) != len(records):
                raise RuntimeError("Evaluation did not cover the entire verified test manifest")
            metrics = summarize(rows, names)
            comparisons = paired_bootstrap(rows, args.bootstrap_resamples, args.seed)
            write_results(output, metrics, comparisons, context=context)
            set_status(output, "pilot_complete" if args.pilot else "complete", **context,
                       evaluated_images=len(records), prediction_rows=len(rows))
        print(f"Results: {output}")
        return output
    except BaseException as exc:
        # Consumers must require status=complete, even if report generation failed late.
        if not (output / "dataset_provenance_audit.json").exists():
            write_json_new(output / "dataset_provenance_audit.json", {
                "status": "failed", "mode": mode, "reason": str(exc), "held_out_verified": False})
        if not (output / "run_config.json").exists():
            write_json_new(output / "run_config.json", {
                "status": "failed_before_inference", "mode": mode, "arguments": {
                    k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "error": str(exc)})
        set_status(output, "failed", mode=mode, error_type=type(exc).__name__, error=str(exc),
                   instruction="Incomplete/invalid run. Do not use any artifacts as successful experiment metrics.")
        raise


if __name__ == "__main__":
    run(parser().parse_args())
