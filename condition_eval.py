"""Phase 3 step 6: accuracy per driving condition (time of day, weather).

Scores each model once on the 1,000 held-out test images and splits the
metrics by the BDD100K image attributes, so the thesis can show whether INT8
loses more at night or in bad weather than in daylight.

    python condition_eval.py
        -> runs/condition_results.csv   one row per (model, group)

Default models: PyTorch FP32 (runs/mt_equal/best.pt), TensorRT FP16
(runs/mt_equal/model_fp16.onnx) and TensorRT INT8 QAT
(runs/mt_equal_qat/model_int8_qat.onnx); engines built by trt_eval.py are reused.
Pick others with --models name=path ...  (.pt = PyTorch, .onnx = TensorRT).

Groups are small for some conditions (snow, dawn/dusk), so every row carries
the number of images and of ground-truth pedestrians it was scored on.
"""
import argparse
import csv
import os

import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from export import calibration_test_split
from metrics import DetMetric, LaneMetric, nms
from trt_eval import ORTRunner, TorchRunner, TRTRunner

DEFAULT_MODELS = [
    "fp32=runs/mt_equal/best.pt",
    "fp16=runs/mt_equal/model_fp16.onnx",
    "int8_qat=runs/mt_equal_qat/model_int8_qat.onnx",
]

# group name -> test for an image's meta dict
GROUPS = {
    "all":       lambda m: True,
    "day":       lambda m: m["timeofday"] == "daytime",
    "night":     lambda m: m["timeofday"] == "night",
    "dawn_dusk": lambda m: m["timeofday"] == "dawn/dusk",
    "clear":     lambda m: m["weather"] == "clear",
    "cloudy":    lambda m: m["weather"] in ("overcast", "partly cloudy"),
    "rain":      lambda m: m["weather"] == "rainy",
    "snow":      lambda m: m["weather"] == "snowy",
    "adverse":   lambda m: m["weather"] in ("rainy", "snowy", "foggy"),
}


def make_runner(path, backend, device):
    if path.endswith(".pt"):
        return TorchRunner(path, device)
    return TRTRunner(path) if backend == "trt" else ORTRunner(path)


def score_by_group(runner, ds, test_idx, device):
    det = {g: DetMetric(len(CLASS_NAMES), CLASS_NAMES) for g in GROUPS}
    lane = {g: LaneMetric() for g in GROUPS}
    counts = {g: {"images": 0, "gt_pedestrians": 0} for g in GROUPS}
    for k, i in enumerate(test_idx):
        batch = collate_fn([ds[i]])
        meta = batch["meta"][0]
        groups = [g for g, test in GROUPS.items() if test(meta)]
        out = runner(batch["images"].to(device))
        targets = batch["targets"].to(device)
        preds = nms(out["det"].to(device)) if "det" in out else None
        n_ped = int((targets[:, 1] == CLASS_NAMES.index("pedestrian")).sum()) if len(targets) else 0
        for g in groups:
            counts[g]["images"] += 1
            counts[g]["gt_pedestrians"] += n_ped
            if preds is not None:
                det[g].update(preds, targets)
            if "lane" in out:
                lane[g].update(out["lane"].to(device), batch["masks"].to(device))
        if k % 200 == 0:
            print(f"  scored {k}/{len(test_idx)}", flush=True)
    return {g: {**counts[g], **det[g].compute(), **lane[g].compute()} for g in GROUPS if counts[g]["images"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, help="name=path pairs")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"], help="for .onnx models")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test images (0 = all 1,000)")
    ap.add_argument("--out", default="runs/condition_results.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.backend == "trt" else "cpu")
    ds = BDDMultiTask("test_calibration", args.root, args.image_root)
    _, test_idx = calibration_test_split(len(ds))
    if args.limit:
        test_idx = test_idx[:args.limit]

    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"\n=== {name}: {path}")
        runner = make_runner(path, args.backend, device)
        for g, res in score_by_group(runner, ds, test_idx, device).items():
            rows.append({"model": name, "group": g, **{k: round(v, 4) if isinstance(v, float) else v
                                                      for k, v in res.items()}})
        del runner
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")

    # mAP50 / pedestrian AP50 / lane IoU per group, and each model as % of the first one
    ref = args.models[0].split("=", 1)[0]
    base = {r["group"]: r for r in rows if r["model"] == ref}
    print(f"\n{'model':10} {'group':10} {'imgs':>5} {'peds':>5} {'mAP50':>6} {'ped50':>6} {'laneIoU':>7}  % of {ref}")
    for r in rows:
        b = base.get(r["group"], {})
        pct = " ".join(f"{100 * r.get(k, 0) / b[k]:.0f}%" if b.get(k) else "-"
                       for k in ("mAP50", "AP50_pedestrian", "lane_IoU"))
        print(f"{r['model']:10} {r['group']:10} {r['images']:5d} {r['gt_pedestrians']:5d} "
              f"{r.get('mAP50', 0):6.3f} {r.get('AP50_pedestrian', 0):6.3f} {r.get('lane_IoU', 0):7.3f}  {pct}")


if __name__ == "__main__":
    main()
