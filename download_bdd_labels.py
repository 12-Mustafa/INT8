import os
import shutil
import kagglehub

TARGET_DIR = r"bdd100k\labels"
os.makedirs(TARGET_DIR, exist_ok=True)

# Files required for bounding boxes and lane polylines
TARGET_FILES = [
    "bdd100k_labels_images_val.json",    # ~208 MB
    "bdd100k_labels_images_train.json"   # ~1.45 GB
]

print("Fetching targeted BDD100K annotation files...")

for file_name in TARGET_FILES:
    dest_path = os.path.join(TARGET_DIR, file_name)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000000:
        print(f"[FOUND] {file_name} already exists locally ({os.path.getsize(dest_path) / (1024*1024):.1f} MB). Skipping.")
        continue

    print(f"\n[DOWNLOADING] {file_name}...")
    try:
        # Download only the single targeted file
        downloaded_path = kagglehub.dataset_download(
            "tcjpaperdatasets/tcjpaperdatasets",
            path=file_name
        )
        
        # If returned path is a directory containing the file or the file directly
        if os.path.isdir(downloaded_path):
            src_file = os.path.join(downloaded_path, file_name)
        else:
            src_file = downloaded_path

        if os.path.exists(src_file):
            print(f"Copying to {dest_path}...")
            shutil.copy2(src_file, dest_path)
            print(f"[SUCCESS] Placed {file_name} in {TARGET_DIR}")
        else:
            print(f"[WARNING] Could not locate {file_name} at {downloaded_path}")

    except Exception as e:
        print(f"[ERROR] Failed to download {file_name}: {e}")

print("\nCurrent files in bdd100k/labels:")
print(os.listdir(TARGET_DIR))