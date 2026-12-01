from datasets import load_dataset

dataset = load_dataset(
    "srishti-kaushik/COCO-2017",
    "instances_val2017",
    streaming=True
)

print("Available splits:")
print(list(dataset.keys()))

for split_name, split in dataset.items():
    print(f"\nSplit: {split_name}")
    print("Features:", split.features)

    sample = next(iter(split))

    print("\nAvailable fields:")
    print(list(sample.keys()))

    for key, value in sample.items():
        if key != "image":
            print(f"\n{key}: {str(value)[:1500]}")

    break