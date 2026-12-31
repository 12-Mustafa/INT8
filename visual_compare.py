"""Figure: ground truth and the predictions of FP32, FP16, INT8 PTQ and INT8 QAT side by side.

Picks one test image per driving condition (day, night, rain or snow, dawn/dusk) that
contains pedestrians, runs every model, and draws one row per image:
ground truth | FP32 | FP16 | INT8 PTQ | INT8 QAT.
Vehicles are drawn in blue, pedestrians in red, and the predicted lane mask
(probability > 0.5) in green; only detections above --conf are drawn.

    python visual_compare.py
    python visual_compare.py --images 0a0c3694-4cc8b0e3.jpg b1d0a191-06deb55d.jpg   # choose images
        -> runs/figures/pred_comparison.png (and .pdf)
"""
import argparse
import os

import cv2
import numpy as np
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, MEAN, ROOT, STD, BDDMultiTask, collate_fn
from condition_eval import make_runner
from export import calibration_test_split
from metrics import nms, targets_to_boxes

PED = CLASS_NAMES.index("pedestrian")
MODELS = [
    ("FP32", "runs/mt_equal/best.pt"),
    ("FP16", "runs/mt_equal/model_fp16.onnx"),
    ("INT8 PTQ", "runs/mt_equal/model_int8_entropy.onnx"),
    ("INT8 QAT", "runs/mt_equal_qat/model_int8_qat.onnx"),
]
CONDITIONS = [
    ("Day, clear", lambda m: m["timeofday"] == "daytime" and m["weather"] == "clear"),
    ("Night", lambda m: m["timeofday"] == "night"),
    ("Rain or snow", lambda m: m["weather"] in ("rainy", "snowy")),
    ("Dawn or dusk", lambda m: m["timeofday"] == "dawn/dusk"),
]
BLUE, RED, GREEN = (255, 140, 0), (40, 40, 230), (60, 200, 60)      # BGR


def to_bgr(t):
    img = t.permute(1, 2, 0).numpy() * (np.array(STD) * 255) + np.array(MEAN) * 255
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def draw(img, boxes, lane=None):
    out = img.copy()
    if lane is not None:
        overlay = out.copy()
        overlay[lane] = GREEN
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for cls, x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), RED if int(cls) == PED else BLUE, 2)
    return out


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (8 + 11 * len(text), 26), (255, 255, 255), -1)
    cv2.putText(out, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="*", help="test image file names to show (default: one per condition)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-peds", type=int, default=3, help="minimum pedestrians in an automatically chosen image")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", default="runs/figures/pred_comparison.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.backend == "trt" else "cpu")
    ds = BDDMultiTask("test_calibration", args.root, args.image_root)
    _, test_idx = calibration_test_split(len(ds))

    # choose images: given names, or the first test image per condition with enough pedestrians
    chosen = []
    if args.images:
        names = {ds.items[i]["filename"]: i for i in test_idx}
        chosen = [(n, names[n]) for n in args.images if n in names]
    else:
        for cname, test in CONDITIONS:
            for i in test_idx:
                s = ds[i]
                n_ped = int((s["cls"] == PED).sum())
                if test(s["meta"]) and n_ped >= args.min_peds and i not in [c[1] for c in chosen]:
                    chosen.append((cname, i))
                    break
    if not chosen:
        raise SystemExit("no images chosen")
    print("images:", [(c, ds.items[i]["filename"]) for c, i in chosen])

    batches = [collate_fn([ds[i]]) for _, i in chosen]
    panels = [[] for _ in chosen]
    for r, b in enumerate(batches):
        img = to_bgr(b["images"][0])
        gt = targets_to_boxes(b["targets"], 0).cpu().numpy()
        lane_gt = b["masks"][0, 0].numpy() > 0.5
        panels[r].append(label(draw(img, gt, lane_gt), f"{chosen[r][0]}: ground truth"))
    for mname, path in MODELS:
        if not os.path.exists(path):
            print(f"skip {mname}: {path} not found")
            continue
        runner = make_runner(path, args.backend, device)
        with torch.no_grad():
            for r, b in enumerate(batches):
                out = runner(b["images"].to(device))
                p = nms(out["det"].to(device))[0].cpu().numpy()
                p = p[p[:, 4] >= args.conf]
                boxes = np.concatenate((p[:, 5:6], p[:, :4]), 1)
                lane = (torch.sigmoid(out["lane"][0, 0].float()).cpu().numpy() > 0.5)
                n_ped = int((p[:, 5] == PED).sum())
                panels[r].append(label(draw(to_bgr(b["images"][0]), boxes, lane), f"{mname} ({n_ped} ped.)"))
        del runner
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gap = 6
    rows = []
    for row in panels:
        cells = []
        for k, p in enumerate(row):
            cells.append(p)
            if k < len(row) - 1:
                cells.append(np.full((p.shape[0], gap, 3), 255, np.uint8))
        rows.append(np.concatenate(cells, 1))
    grid = []
    for k, r in enumerate(rows):
        grid.append(r)
        if k < len(rows) - 1:
            grid.append(np.full((gap, r.shape[1], 3), 255, np.uint8))
    fig = np.concatenate(grid, 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, fig)
    print(f"wrote {args.out} ({fig.shape[1]} x {fig.shape[0]} px)")


if __name__ == "__main__":
    main()
