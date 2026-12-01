import torch
from ultralytics import YOLO


def evaluate():

    model = YOLO("models/yolo11n.pt")

    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"Evaluation device: {device}")

    metrics = model.val(
        data="data/coco/dataset.yaml",
        split="val",
        classes=[15, 16],
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.7,
        device=device,
        workers=0,
        plots=True,
        project="runs/coco_evaluation",
        name="baseline"
    )

    print("\n--- Baseline Evaluation Results ---")

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")

    print(f"\nResults saved to: {metrics.save_dir}")


if __name__ == "__main__":
    evaluate()