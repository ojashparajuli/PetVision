"""Frozen external-artifact references and detector settings."""
ORIGINAL_ROOT = r"C:\Users\crisu\Desktop\PetVision"
POLICY_PATH = ORIGINAL_ROOT + r"\runs\adaptive_enhancement\selected_policy.json"
MODEL_PATH = ORIGINAL_ROOT + r"\models\yolo11n.pt"
DETECTOR = {"classes": [15, 16], "imgsz": 640, "conf": 0.25, "iou": 0.7, "max_det": 300, "augment": False}
