"""Rasterize BDD100K lane polylines into binary lane masks for the 10k split.

Reads per-image label JSONs from bdd100k/100k/{train,val,test}/<name>.json and
writes bdd100k/lane_masks/<name>.png (1280x720, uint8, 0 = background, 255 = lane).
Masks stay at full resolution so the DataLoader can crop/flip/resize image and
mask together.

All lane/* categories are drawn as one class, 8 px wide at 1280x720
(same convention as YOLOP / HybridNets). Existing masks are skipped, so the
script can be re-run to resume.

Usage:  python build_lane_masks.py [--limit N] [--overwrite]
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_FILE = os.path.join(ROOT, "bdd100k_10k_stratified_split.json")
LABEL_DIR = os.path.join(ROOT, "bdd100k", "100k")
OUT_DIR = os.path.join(ROOT, "bdd100k", "lane_masks")
H, W = 720, 1280
THICKNESS = 8


def bezier(p0, p1, p2, p3, n=20):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3


def poly_to_points(poly2d):
    """BDD poly2d: [[x, y, 'L'|'C'], ...]; 'C' vertices come in pairs of control points."""
    pts = [np.array(poly2d[0][:2], dtype=np.float64)]
    i = 1
    while i < len(poly2d):
        x, y, kind = poly2d[i]
        if kind == "C" and i + 2 < len(poly2d):
            c1 = np.array([x, y], dtype=np.float64)
            c2 = np.array(poly2d[i + 1][:2], dtype=np.float64)
            end = np.array(poly2d[i + 2][:2], dtype=np.float64)
            pts.extend(bezier(pts[-1], c1, c2, end)[1:])
            i += 3
        else:
            pts.append(np.array([x, y], dtype=np.float64))
            i += 1
    return np.round(np.array(pts)).astype(np.int32)


def find_label(name):
    for split in ("train", "val", "test"):
        path = os.path.join(LABEL_DIR, split, name + ".json")
        if os.path.exists(path):
            return path
    return None


def build(filename, overwrite=False):
    name = os.path.splitext(filename)[0]
    out = os.path.join(OUT_DIR, name + ".png")
    if not overwrite and os.path.exists(out):
        return "skipped", 0
    label = find_label(name)
    if label is None:
        return "missing", 0
    with open(label) as f:
        frames = json.load(f)["frames"]
    mask = np.zeros((H, W), dtype=np.uint8)
    n = 0
    for frame in frames:
        for obj in frame["objects"]:
            if not obj["category"].startswith("lane/") or "poly2d" not in obj:
                continue
            pts = poly_to_points(obj["poly2d"])
            cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=THICKNESS)
            n += 1
    cv2.imwrite(out, mask)
    return "written", n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(SPLIT_FILE) as f:
        split = json.load(f)
    files = [it["filename"] for items in split.values() for it in items][: args.limit]
    os.makedirs(OUT_DIR, exist_ok=True)

    counts = {"written": 0, "skipped": 0, "missing": 0}
    empty = 0
    with ThreadPoolExecutor(32) as ex:
        for status, n in ex.map(lambda fn: build(fn, args.overwrite), files):
            counts[status] += 1
            empty += status == "written" and n == 0
    print(f"{len(files)} images: {counts}, empty masks written: {empty}")


if __name__ == "__main__":
    main()
