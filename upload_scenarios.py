import os
import json
import shutil
from tqdm import tqdm
import edgeimpulse as ei

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
# Replace with your key from: Studio -> Project Settings -> Keys -> API Key
EI_API_KEY = os.environ["EI_API_KEY"]  # set EI_API_KEY in your shell; never commit the key

ANNOTATION_FILE = os.path.join("bdd100k", "labels", "bdd100k_labels_images_train.json")
SOURCE_IMAGE_DIR = os.path.join("bdd100k", "images", "100k", "train")
STAGING_DIR = "scenario_staging"

# Stratification quota: images per scenario class for baseline profiling
MAX_PER_CATEGORY = 250

# -------------------------------------------------------------
# 1. Stratify & Extract Scenario Metadata
# -------------------------------------------------------------
if not os.path.exists(ANNOTATION_FILE):
    raise FileNotFoundError(f"Missing BDD100K label file at: {ANNOTATION_FILE}")

print("Parsing BDD100K scenario metadata...")
with open(ANNOTATION_FILE, "r") as f:
    annotations = json.load(f)

os.makedirs(STAGING_DIR, exist_ok=True)
category_counts = {}

print("Filtering stratified scenario cohorts (Day/Night x Clear/Rain/Snow)...")
for item in tqdm(annotations):
    img_name = item.get("name")
    attrs = item.get("attributes", {})

    timeofday = attrs.get("timeofday", "undefined")
    weather = attrs.get("weather", "undefined")

    # Focus on primary edge operational design domains
    if timeofday in ["daytime", "night"] and weather in ["clear", "rainy", "snowy"]:
        label = f"{timeofday}_{weather}"
        
        category_counts.setdefault(label, 0)
        if category_counts[label] >= MAX_PER_CATEGORY:
            continue

        src_path = os.path.join(SOURCE_IMAGE_DIR, img_name)
        if os.path.exists(src_path):
            dst_dir = os.path.join(STAGING_DIR, label)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src_path, os.path.join(dst_dir, img_name))
            category_counts[label] += 1

print("\nExtracted scenario distribution:")
for k, v in category_counts.items():
    print(f" - {k}: {v} samples")

# -------------------------------------------------------------
# 2. Upload and Register to Edge Impulse
# -------------------------------------------------------------
print("\nAuthenticating with Edge Impulse...")
ei.API_KEY = EI_API_KEY

print("Uploading stratified scenario dataset (with train/test auto-split)...")
result = ei.experimental.data.upload_directory(
    directory=STAGING_DIR,
    category="split"
)

print("\nUpload process finished successfully:")
print(result)