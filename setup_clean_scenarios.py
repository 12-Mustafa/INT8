import os
import shutil
from tqdm import tqdm

SOURCE_DIR = r"C:\Users\Mustafa\.cache\kagglehub\datasets\marquis03\bdd100k-scenario-classification\versions\1\train"
OUTPUT_DIR = "clean_scenarios"

# Target classes to stage
CLASSES = {
    "city street": "city_street",
    "highway": "highway",
    "residential": "residential",
    "parking lot": "parking_lot",
    "tunnel": "tunnel"
}

# Quota per scenario class for quick profiling
SAMPLES_PER_CLASS = 150

os.makedirs(OUTPUT_DIR, exist_ok=True)

for raw_name, clean_name in CLASSES.items():
    src_folder = os.path.join(SOURCE_DIR, raw_name)
    dst_folder = os.path.join(OUTPUT_DIR, clean_name)
    os.makedirs(dst_folder, exist_ok=True)
    
    if not os.path.exists(src_folder):
        continue
        
    images = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:SAMPLES_PER_CLASS]
    for img in tqdm(images, desc=f"Staging {clean_name}"):
        shutil.copy2(os.path.join(src_folder, img), os.path.join(dst_folder, img))

print("\nStaging complete at:", os.path.abspath(OUTPUT_DIR))