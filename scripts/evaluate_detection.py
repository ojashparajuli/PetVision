import csv
import time
from pathlib import Path
from collections import Counter

from src.detection.yolo_detector import YOLODetector


# Expected animals in each original image
EXPECTED = {
    "test": {"dog": 1},
    "cat": {"cat": 1},
    "multiple_pets": {"dog": 3},
    "mixed_pets": {"dog": 1, "cat": 1},
    "no_pets": {}
}

DEGRADATIONS = [
    "dark",
    "low_contrast",
    "noisy",
    "blurred"
]


def evaluate():

    detector = YOLODetector()

    output_dir = Path("runs/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    folders = {
        "original": Path("data/samples"),
        "degraded": Path("data/degraded"),
        "enhanced": Path("data/enhanced")
    }

    rows = []

    # Warm up the model before measuring time
    detector.detect("data/samples/test.jpg")

    for condition, folder in folders.items():

        for image_path in sorted(folder.iterdir()):

            if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            name = image_path.stem
            base_name = name.removesuffix("_enhanced")
            degradation = "none"

            for method in DEGRADATIONS:
                if base_name.endswith(f"_{method}"):
                    base_name = base_name.removesuffix(f"_{method}")
                    degradation = method
                    break

            if base_name not in EXPECTED:
                continue

            expected = EXPECTED[base_name]

            # Measure detection time
            start = time.perf_counter()

            detections = detector.detect(str(image_path))

            elapsed_ms = (time.perf_counter() - start) * 1000

            predicted = Counter(
                d["species"] for d in detections
            )

            confidences = [
                d["confidence"] for d in detections
            ]

            avg_confidence = (
                sum(confidences) / len(confidences)
                if confidences else None
            )

            correct = dict(predicted) == expected

            rows.append({
                "image": image_path.name,
                "condition": condition,
                "degradation": degradation,
                "expected_dogs": expected.get("dog", 0),
                "expected_cats": expected.get("cat", 0),
                "detected_dogs": predicted.get("dog", 0),
                "detected_cats": predicted.get("cat", 0),
                "expected_count": sum(expected.values()),
                "detected_count": len(detections),
                "average_confidence": (
                    round(avg_confidence * 100, 2)
                    if avg_confidence is not None else ""
                ),
                "predicted_species": str([
                    d["species"] for d in detections
                ]),
                "confidence_scores": str([
                    round(d["confidence"] * 100, 2)
                    for d in detections
                ]),
                "bounding_boxes": str([
                    d["bbox"] for d in detections
                ]),
                "detection_time_ms": round(elapsed_ms, 2),
                "correct": correct
            })

            status = "PASS" if correct else "FAIL"

            print(
                f"{image_path.name}: "
                f"{dict(predicted)} | {status} | "
                f"{elapsed_ms:.2f} ms"
            )

    if not rows:
        print("No images evaluated.")
        return

    csv_path = output_dir / "detection_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n--- Evaluation Summary ---")

    for condition in folders:

        subset = [
            row for row in rows
            if row["condition"] == condition
        ]

        if not subset:
            continue

        correct_count = sum(
            row["correct"] for row in subset
        )

        match_rate = correct_count / len(subset) * 100

        print(
            f"{condition}: "
            f"{correct_count}/{len(subset)} correct "
            f"({match_rate:.2f}%)"
        )

    print(f"\nTotal images evaluated: {len(rows)}")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    evaluate()