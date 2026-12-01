from datasets import load_dataset

dataset = load_dataset(
    "srishti-kaushik/COCO-2017",
    "images_val2017",
    streaming=True
)

print("Available splits:", list(dataset.keys()))

for split_name, split in dataset.items():
    print("\nSplit:", split_name)
    print("Features:", split.features)

    sample = next(iter(split))

    print("\nAvailable fields:", list(sample.keys()))

    for key, value in sample.items():
        print(f"{key}: {str(value)[:500]}")

    break