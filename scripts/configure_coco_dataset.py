from pathlib import Path
import yaml
from ultralytics import YOLO

model = YOLO("models/yolo11n.pt")

data_dir = Path("data/coco").resolve()

config = {
    "path": data_dir.as_posix(),
    "train": "images",
    "val": "images",
    "nc": len(model.names),
    "names": model.names
}

config_path = data_dir / "dataset.yaml"

with open(config_path, "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print(f"Configuration saved: {config_path}")
print(f"Total model classes: {len(model.names)}")
print(f"Class 15: {model.names[15]}")
print(f"Class 16: {model.names[16]}")