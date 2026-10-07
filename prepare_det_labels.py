"""Collect detection boxes + scene attributes for the 10k split into one JSON.

Reads the per-image BDD100K label files (bdd100k/100k/{train,val,test}/<name>.json)
once and writes bdd100k/det_labels_10k.json, so training (locally or on Kaggle)
never has to open 10,000 small files.

Classes (vehicles + pedestrians only):
    0 vehicle    = car, truck, bus, train
    1 pedestrian = person, rider
Bikes, motorcycles, traffic lights and traffic signs are dropped.

Usage:  python prepare_det_labels.py
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_FILE = os.path.join(ROOT, "bdd100k_10k_stratified_split.json")
LABEL_DIR = os.path.join(ROOT, "bdd100k", "100k")
OUT_FILE = os.path.join(ROOT, "bdd100k", "det_labels_10k.json")

CLASS_NAMES = ["vehicle", "pedestrian"]
CATEGORY_TO_CLASS = {"car": 0, "truck": 0, "bus": 0, "train": 0, "person": 1, "rider": 1}


def load(filename):
    name = os.path.splitext(filename)[0]
    for split in ("train", "val", "test"):
        path = os.path.join(LABEL_DIR, split, name + ".json")
        if os.path.exists(path):
            with open(path) as f:
                label = json.load(f)
            break
    else:
        raise FileNotFoundError(f"no label file for {filename}")
    boxes = []
    for frame in label["frames"]:
        for obj in frame["objects"]:
            cls = CATEGORY_TO_CLASS.get(obj["category"])
            if cls is None or "box2d" not in obj:
                continue
            b = obj["box2d"]
            boxes.append([cls, round(b["x1"], 2), round(b["y1"], 2), round(b["x2"], 2), round(b["y2"], 2)])
    return filename, {"boxes": boxes, "attributes": label.get("attributes", {})}


def main():
    with open(SPLIT_FILE) as f:
        split = json.load(f)
    files = [it["filename"] for items in split.values() for it in items]
    with ThreadPoolExecutor(32) as ex:
        labels = dict(ex.map(load, files))
    out = {"classes": CLASS_NAMES, "box_format": "cls,x1,y1,x2,y2 (pixels, 1280x720)", "images": labels}
    with open(OUT_FILE, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    n = sum(len(v["boxes"]) for v in labels.values())
    print(f"wrote {OUT_FILE}: {len(labels)} images, {n} boxes")


if __name__ == "__main__":
    main()
