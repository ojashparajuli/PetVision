"""Frozen external-artifact references and detector settings."""
from pathlib import Path

ORIGINAL_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ORIGINAL_ROOT / "runs" / "adaptive_enhancement" / "selected_policy.json"
MODEL_PATH = ORIGINAL_ROOT / "models" / "yolo11n.pt"
DETECTOR = {"classes": [15, 16], "imgsz": 640, "conf": 0.25, "iou": 0.7, "max_det": 300, "augment": False}
