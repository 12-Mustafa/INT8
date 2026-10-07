"""Collect the 10k subset into one folder ready for `kaggle datasets create`.

Output layout (kaggle_dataset/), which bdd_multitask.py reads directly with
root=<dataset> and image_root=<dataset>/images:

    bdd100k_10k_stratified_split.json
    bdd100k/det_labels_10k.json
    bdd100k/lane_masks/<name>.png
    images/{train,val}/<scenario>/<name>.jpg
    dataset-metadata.json

Existing files are skipped, so the script can be re-run to resume.

Usage:  python build_kaggle_dataset.py [--image-root DIR] [--kaggle-user NAME]
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "kaggle_dataset")
SPLIT_FILE = "bdd100k_10k_stratified_split.json"
DEFAULT_IMAGE_ROOT = os.environ.get(
    "BDD_IMAGE_ROOT",
    os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "marquis03",
                 "bdd100k-scenario-classification", "versions", "1"),
)


def copy(src, dst):
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return "skipped"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    return "copied"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    args = ap.parse_args()

    with open(os.path.join(ROOT, SPLIT_FILE)) as f:
        split = json.load(f)

    jobs = [(os.path.join(ROOT, SPLIT_FILE), os.path.join(OUT, SPLIT_FILE)),
            (os.path.join(ROOT, "bdd100k", "det_labels_10k.json"),
             os.path.join(OUT, "bdd100k", "det_labels_10k.json"))]
    for items in split.values():
        for it in items:
            rel = it["image_path"].replace("\\", "/").split("/versions/1/")[-1]
            jobs.append((os.path.join(args.image_root, *rel.split("/")),
                         os.path.join(OUT, "images", *rel.split("/"))))
            mask = os.path.splitext(it["filename"])[0] + ".png"
            jobs.append((os.path.join(ROOT, "bdd100k", "lane_masks", mask),
                         os.path.join(OUT, "bdd100k", "lane_masks", mask)))

    counts = {"copied": 0, "skipped": 0}
    with ThreadPoolExecutor(16) as ex:
        for status in ex.map(lambda j: copy(*j), jobs):
            counts[status] += 1

    meta = {
        "title": "BDD100K 10k multitask subset",
        "id": f"{args.kaggle_user}/bdd100k-10k-multitask",
        "licenses": [{"name": "other"}],
    }
    with open(os.path.join(OUT, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{len(jobs)} files: {counts} -> {OUT}")


if __name__ == "__main__":
    main()
