import os
import json
import random
from collections import defaultdict

# 1. Source directory from your verified Kaggle cache
CACHE_BASE = r"C:\Users\Mustafa\.cache\kagglehub\datasets\marquis03\bdd100k-scenario-classification\versions\1"
OUTPUT_SPLIT_FILE = "bdd100k_10k_stratified_split.json"

CLASSES = ["city street", "highway", "residential", "parking lot", "tunnel", "gas stations"]
QUOTA_TOTAL = 10000

# 2. Gather filepaths by scenario
categorized = defaultdict(list)

for split in ["train", "val"]:
    split_path = os.path.join(CACHE_BASE, split)
    if not os.path.exists(split_path):
        continue
    for cls in CLASSES:
        cls_dir = os.path.join(split_path, cls)
        if os.path.exists(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    categorized[cls].append(os.path.join(cls_dir, fname))

print("Available images per scenario in local cache:")
total_available = 0
for cls, files in categorized.items():
    print(f" - {cls}: {len(files)}")
    total_available += len(files)

# 3. Stratified sampling
random.seed(42)
samples_per_class = QUOTA_TOTAL // len(CLASSES)
selected_dataset = []

for cls, files in categorized.items():
    random.shuffle(files)
    take = min(len(files), samples_per_class)
    for p in files[:take]:
        selected_dataset.append({
            "image_path": p,
            "filename": os.path.basename(p),
            "scenario": cls.replace(" ", "_")
        })

# Fill remainder if any class had fewer than quota
if len(selected_dataset) < QUOTA_TOTAL:
    remaining_pool = []
    for cls, files in categorized.items():
        remaining_pool.extend([
            {"image_path": p, "filename": os.path.basename(p), "scenario": cls.replace(" ", "_")}
            for p in files[samples_per_class:]
        ])
    random.shuffle(remaining_pool)
    selected_dataset.extend(remaining_pool[:(QUOTA_TOTAL - len(selected_dataset))])

random.shuffle(selected_dataset)

# 4. Strict Thesis Split: 7,000 Train / 1,500 Val / 1,500 Test (Calibration)
final_splits = {
    "train": selected_dataset[:7000],
    "val": selected_dataset[7000:8500],
    "test_calibration": selected_dataset[8500:10000]
}

with open(OUTPUT_SPLIT_FILE, "w") as f:
    json.dump(final_splits, f, indent=2)

print(f"\nStratified index successfully written to {OUTPUT_SPLIT_FILE}")
print(f" - Train cohort: {len(final_splits['train'])}")
print(f" - Validation cohort: {len(final_splits['val'])}")
print(f" - Test / PTQ Calibration cohort: {len(final_splits['test_calibration'])}")