"""Pedestrian failure analysis: which pedestrians are missed, and does INT8 miss more?

Every ground-truth pedestrian in the 1,000 test images is matched (IoU >= 0.5, same
class) to the detections of each model above a confidence threshold. The script
reports recall and false negatives by box size, by time of day and by occlusion-free
size bins, plus the pedestrians that FP32 finds but a quantised model loses.

Size bins use the box area in the 640 x 384 network input (COCO convention):
small < 32^2 px, medium 32^2 to 96^2 px, large > 96^2 px; the box height is also binned.

    python ped_analysis.py                    # FP32, FP16, INT8 PTQ, INT8 QAT; threshold 0.25
    python ped_analysis.py --conf 0.1
        -> runs/ped_analysis.csv        recall / FN per model and bin
        -> runs/ped_lost_examples.csv   pedestrians found by FP32 but missed by INT8 QAT
"""
import argparse
import csv
import os

import numpy as np
import torch
import torchvision

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from condition_eval import make_runner
from export import calibration_test_split
from metrics import nms, targets_to_boxes

PED = CLASS_NAMES.index("pedestrian")
DEFAULT_MODELS = [
    "fp32=runs/mt_equal/best.pt",
    "fp16=runs/mt_equal/model_fp16.onnx",
    "int8_ptq=runs/mt_equal/model_int8_entropy.onnx",
    "int8_qat=runs/mt_equal_qat/model_int8_qat.onnx",
]


def size_bin(area):
    return "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")


def height_bin(h):
    return "h<20" if h < 20 else ("h20-40" if h < 40 else ("h40-80" if h < 80 else "h>=80"))


@torch.no_grad()
def detect_flags(runner, ds, test_idx, device, conf):
    """For each GT pedestrian (in a fixed order): (image index, box, detected?, best IoU, best score)."""
    out = []
    for k, i in enumerate(test_idx):
        batch = collate_fn([ds[i]])
        pred = nms(runner(batch["images"].to(device))["det"].to(device))[0].cpu()
        gt = targets_to_boxes(batch["targets"], 0).cpu()
        gt = gt[gt[:, 0] == PED]
        p = pred[(pred[:, 5] == PED) & (pred[:, 4] >= conf)]
        if len(gt):
            iou = torchvision.ops.box_iou(gt[:, 1:], p[:, :4]) if len(p) else torch.zeros(len(gt), 0)
            for g in range(len(gt)):
                best = float(iou[g].max()) if iou.shape[1] else 0.0
                out.append((k, gt[g, 1:].tolist(), best >= 0.5, best, batch["meta"][0]["timeofday"],
                            batch["meta"][0]["weather"], batch["meta"][0]["filename"]))
        if k % 200 == 0:
            print(f"  scored {k}/{len(test_idx)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, help="name=path pairs; the first is the reference")
    ap.add_argument("--conf", type=float, default=0.25, help="detection score threshold")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.backend == "trt" else "cpu")
    ds = BDDMultiTask("test_calibration", args.root, args.image_root)
    _, test_idx = calibration_test_split(len(ds))
    flags = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"\n=== {name}: {path}")
        runner = make_runner(path, args.backend, device)
        flags[name] = detect_flags(runner, ds, test_idx, device, args.conf)
        del runner
        if device.type == "cuda":
            torch.cuda.empty_cache()

    names = list(flags)
    ref = flags[names[0]]
    n = len(ref)
    boxes = np.array([r[1] for r in ref])
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    bins = {
        "all": np.ones(n, bool),
        **{b: np.array([size_bin(a) == b for a in w * h]) for b in ("small", "medium", "large")},
        **{b: np.array([height_bin(x) == b for x in h]) for b in ("h<20", "h20-40", "h40-80", "h>=80")},
        **{t: np.array([r[4] == t for r in ref]) for t in ("daytime", "night", "dawn/dusk")},
    }
    det = {m: np.array([r[2] for r in flags[m]]) for m in names}

    rows = []
    print(f"\nGT pedestrians: {n}; detection threshold {args.conf}; recall (false negatives)")
    print(f"{'bin':10} {'count':>6} " + " ".join(f"{m:>16}" for m in names) + "   lost vs " + names[0])
    for b, sel in bins.items():
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        cells = []
        for m in names:
            rec = det[m][sel].mean()
            fn = int((~det[m][sel]).sum())
            lost = int((det[names[0]][sel] & ~det[m][sel]).sum())
            gained = int((~det[names[0]][sel] & det[m][sel]).sum())
            rows.append({"bin": b, "count": cnt, "model": m, "recall": round(float(rec), 4), "false_negatives": fn,
                         f"lost_vs_{names[0]}": lost, f"gained_vs_{names[0]}": gained})
            cells.append(f"{rec:6.3f} ({fn:4d})")
        lost_last = int((det[names[0]][sel] & ~det[names[-1]][sel]).sum())
        print(f"{b:10} {cnt:6d} " + " ".join(f"{c:>16}" for c in cells) + f"   {names[-1]}: {lost_last}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "ped_analysis.csv")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    lost_csv = os.path.join(args.out_dir, "ped_lost_examples.csv")
    with open(lost_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x1", "y1", "x2", "y2", "height_px", "timeofday", "weather"])
        for j in np.nonzero(det[names[0]] & ~det[names[-1]])[0]:
            r = ref[j]
            wr.writerow([r[6], *[round(v, 1) for v in r[1]], round(float(h[j]), 1), r[4], r[5]])
    print(f"\nwrote {out_csv} and {lost_csv}")
    print(f"median height of all GT pedestrians {np.median(h):.1f} px; of those missed by {names[0]} "
          f"{np.median(h[~det[names[0]]]) if (~det[names[0]]).any() else float('nan'):.1f} px")


if __name__ == "__main__":
    main()
