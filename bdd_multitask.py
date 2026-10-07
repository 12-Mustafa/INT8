"""Joint BDD100K DataLoader: vehicle/pedestrian boxes + binary lane masks.

One sample = one image with its boxes and its lane mask. Every geometric
augmentation is applied to image, boxes and mask together by one
Albumentations pipeline, so the two tasks always stay aligned.

Expected layout (same locally and on Kaggle, only the two roots change):

    <root>/bdd100k_10k_stratified_split.json
    <root>/bdd100k/det_labels_10k.json        (from prepare_det_labels.py)
    <root>/bdd100k/lane_masks/<name>.png      (from build_lane_masks.py)
    <image_root>/{train,val}/<scenario>/<name>.jpg

Batch format (see collate_fn):
    images   float32 (B, 3, 384, 640), ImageNet-normalised
    masks    float32 (B, 1, 384, 640), 1 = lane
    targets  float32 (M, 6) rows of [batch_idx, cls, cx, cy, w, h],
             box coordinates normalised to 0..1 (YOLOv8 convention)
    meta     list of dicts: filename, scenario, weather, timeofday

Images are letterboxed: 1280x720 is scaled by 0.5 to 640x360 and padded
12 px top and bottom to 640x384.

Requires: torch, albumentations>=2.0, opencv-python, numpy.
Quick check:  python bdd_multitask.py --image-root <folder with train/ and val/>
"""
import argparse
import json
import os

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE_ROOT = os.environ.get(
    "BDD_IMAGE_ROOT",
    os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "marquis03",
                 "bdd100k-scenario-classification", "versions", "1"),
)
IMG_H, IMG_W = 384, 640
PAD_VALUE = 114
CLASS_NAMES = ["vehicle", "pedestrian"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(train):
    """Letterbox to 640x384; in training also flip, scale/shift and colour jitter."""
    pad = dict(border_mode=cv2.BORDER_CONSTANT, fill=PAD_VALUE, fill_mask=0)
    ops = [
        A.LongestMaxSize(max_size=IMG_W),
        A.PadIfNeeded(min_height=IMG_H, min_width=IMG_W, position="center", **pad),
    ]
    if train:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.75, 1.25), translate_percent=(-0.1, 0.1), p=0.5, **pad),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.3),
        ]
    ops += [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]
    return A.Compose(
        ops,
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["cls"],
                                 min_visibility=0.3, min_area=4, clip=True),
    )


class BDDMultiTask(Dataset):
    def __init__(self, split, root=ROOT, image_root=DEFAULT_IMAGE_ROOT, transform=None):
        with open(os.path.join(root, "bdd100k_10k_stratified_split.json")) as f:
            self.items = json.load(f)[split]
        with open(os.path.join(root, "bdd100k", "det_labels_10k.json")) as f:
            self.labels = json.load(f)["images"]
        self.mask_dir = os.path.join(root, "bdd100k", "lane_masks")
        self.image_root = image_root
        self.transform = transform or build_transforms(train=(split == "train"))

    def __len__(self):
        return len(self.items)

    def image_path(self, item):
        # Split file stores absolute Windows paths into the Kaggle cache; keep only
        # the part after the dataset root (e.g. train/city street/<name>.jpg).
        rel = item["image_path"].replace("\\", "/").split("/versions/1/")[-1]
        return os.path.join(self.image_root, *rel.split("/"))

    def __getitem__(self, i):
        item = self.items[i]
        name = os.path.splitext(item["filename"])[0]
        path = self.image_path(item)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(self.mask_dir, name + ".png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"lane mask for {name}")
        mask = (mask > 0).astype(np.uint8)

        h, w = image.shape[:2]
        label = self.labels[item["filename"]]
        boxes, cls = [], []
        for c, x1, y1, x2, y2 in label["boxes"]:
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            if x2 - x1 >= 1 and y2 - y1 >= 1:
                boxes.append([x1, y1, x2, y2])
                cls.append(c)

        out = self.transform(image=image, mask=mask, bboxes=np.array(boxes, dtype=np.float32).reshape(-1, 4),
                             cls=np.array(cls, dtype=np.int64))
        b = np.asarray(out["bboxes"], dtype=np.float32).reshape(-1, 4)
        cxcywh = np.stack([(b[:, 0] + b[:, 2]) / 2 / IMG_W, (b[:, 1] + b[:, 3]) / 2 / IMG_H,
                           (b[:, 2] - b[:, 0]) / IMG_W, (b[:, 3] - b[:, 1]) / IMG_H], axis=1)
        attrs = label.get("attributes", {})
        return {
            "image": out["image"],
            "mask": out["mask"].unsqueeze(0).float(),
            "boxes": torch.from_numpy(cxcywh),
            "cls": torch.as_tensor(np.asarray(out["cls"], dtype=np.int64)),
            "meta": {"filename": item["filename"], "scenario": item["scenario"],
                     "weather": attrs.get("weather"), "timeofday": attrs.get("timeofday")},
        }


def collate_fn(samples):
    targets = [torch.cat([torch.full((len(s["cls"]), 1), i, dtype=torch.float32),
                          s["cls"].float().unsqueeze(1), s["boxes"]], dim=1)
               for i, s in enumerate(samples)]
    return {
        "images": torch.stack([s["image"] for s in samples]),
        "masks": torch.stack([s["mask"] for s in samples]),
        "targets": torch.cat(targets) if targets else torch.zeros((0, 6)),
        "meta": [s["meta"] for s in samples],
    }


def seed_worker(worker_id):
    # Give each worker its own augmentation stream.
    info = torch.utils.data.get_worker_info()
    info.dataset.transform.set_random_seed(torch.initial_seed() % 2**32)


def build_dataloaders(root=ROOT, image_root=DEFAULT_IMAGE_ROOT, batch_size=16, num_workers=4):
    loaders = {}
    for split in ("train", "val", "test_calibration"):
        ds = BDDMultiTask(split, root, image_root)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"), drop_last=(split == "train"),
            num_workers=num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
        )
    return loaders


def draw_batch(batch, out_path, n=4):
    """Save a grid of de-normalised images with boxes (green/red) and lanes (magenta)."""
    mean, std = np.array(MEAN) * 255, np.array(STD) * 255
    tiles = []
    for i in range(min(n, len(batch["images"]))):
        img = batch["images"][i].permute(1, 2, 0).numpy() * std + mean
        img = np.clip(img, 0, 255).astype(np.uint8).copy()
        lane = batch["masks"][i, 0].numpy() > 0
        img[lane] = (0.4 * img[lane] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        for _, c, cx, cy, w, h in batch["targets"][batch["targets"][:, 0] == i].tolist():
            x1, y1 = int((cx - w / 2) * IMG_W), int((cy - h / 2) * IMG_H)
            x2, y2 = int((cx + w / 2) * IMG_W), int((cy + h / 2) * IMG_H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0) if c == 0 else (255, 0, 0), 1)
        tiles.append(img)
    grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load a few batches and save a visual check.")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    ds = BDDMultiTask(args.split, args.root, args.image_root)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                        num_workers=args.num_workers,
                        worker_init_fn=seed_worker if args.num_workers > 0 else None)
    batch = next(iter(loader))
    print(f"{args.split}: {len(ds)} images")
    print("images ", tuple(batch["images"].shape), batch["images"].dtype)
    print("masks  ", tuple(batch["masks"].shape), f"lane pixels {batch['masks'].mean().item():.2%}")
    print("targets", tuple(batch["targets"].shape))
    print("meta   ", batch["meta"][0])
    out = os.path.join(args.root, f"dataloader_check_{args.split}.jpg")
    draw_batch(batch, out)
    print("saved", out)
