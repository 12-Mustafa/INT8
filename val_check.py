"""Test-set bias check: score every quantisation configuration on the validation images.

The PTQ variants (Table 5.4) and the final precisions were compared on the same
1,000 test images that the thesis reports. This script scores the same engines on
the 1,500 validation images instead, which were never used for calibration and
never used to compare quantisation configurations. If the ranking of the
configurations and the pass/fail against the 90% target are the same on both
sets, the choice of configuration did not depend on the test images.

    python val_check.py                 # all configurations whose ONNX file exists
    python val_check.py --only fp32 fp16 int8_ptq int8_qat
        -> runs/mt_equal/val_check.csv   one row per configuration (% of FP32 on val)

Engines already built by sensitivity.py / trt_eval.py are reused.
"""
import argparse
import csv
import os

import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from condition_eval import make_runner
from metrics import DetMetric, LaneMetric, nms

D, Q = "runs/mt_equal/", "runs/mt_equal_qat/"
CONFIGS = {                     # name -> model file (the first one is the reference)
    "fp32":          D + "best.pt",
    "fp16":          D + "model_fp16.onnx",
    "int8_ptq":      D + "model_int8_entropy.onnx",
    "max":           D + "model_int8_max_max.onnx",
    "stem_fp16":     D + "model_int8_entropy_stem_fp16.onnx",
    "early_fp16":    D + "model_int8_entropy_early_fp16.onnx",
    "backbone_fp16": D + "model_int8_entropy_backbone_fp16.onnx",
    "convmm_only":   D + "model_int8_entropy_mixed_convmm_only.onnx",
    "mixed":         D + "model_int8_entropy_mixed_mixed.onnx",
    "mixed_max":     D + "model_int8_max_mixed_mixed_max.onnx",
    "expand_fp16":   D + "model_int8_entropy_expand_fp16.onnx",
    "dw_fp16":       D + "model_int8_entropy_dw_fp16.onnx",
    "project_fp16":  D + "model_int8_entropy_project_fp16.onnx",
    "int8_qat":      Q + "model_int8_qat.onnx",
    "int8_qatw_full": Q + "model_int8_entropy_qatw.onnx",
}
KEYS = ["mAP50", "AP50_pedestrian", "lane_IoU"]


@torch.no_grad()
def score(runner, ds, device):
    det, lane = DetMetric(len(CLASS_NAMES), CLASS_NAMES), LaneMetric()
    for k in range(len(ds)):
        batch = collate_fn([ds[k]])
        out = runner(batch["images"].to(device))
        det.update(nms(out["det"].to(device)), batch["targets"].to(device))
        lane.update(out["lane"].to(device), batch["masks"].to(device))
        if k % 300 == 0:
            print(f"  scored {k}/{len(ds)}", flush=True)
    return {**det.compute(), **lane.compute()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(CONFIGS))
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", default=D + "val_check.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.backend == "trt" else "cpu")
    ds = BDDMultiTask("val", args.root, args.image_root)
    names = ["fp32"] + [n for n in (args.only or CONFIGS) if n != "fp32"]
    rows = {}

    def write_csv():
        if "fp32" not in rows:
            return
        ref = rows["fp32"]
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config"] + KEYS + [f"{k}_pct_of_fp32" for k in KEYS])
            for name, r in rows.items():
                pct = [100 * r[k] / max(ref[k], 1e-9) for k in KEYS]
                w.writerow([name] + [round(r[k], 4) for k in KEYS] + [round(p, 1) for p in pct])

    failed = []
    for name in names:
        path = CONFIGS[name]
        if not os.path.exists(path):
            print(f"skip {name}: {path} not found")
            continue
        print(f"\n=== {name}: {path} ({len(ds)} validation images)")
        try:
            runner = make_runner(path, args.backend, device)
            rows[name] = score(runner, ds, device)
            del runner
        except Exception as e:  # e.g. TensorRT finds no kernel for a layer placement
            if name == "fp32":
                raise
            print(f"skip {name}: {type(e).__name__}: {e}")
            failed.append(name)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_csv()  # save after every configuration, so a later failure loses nothing

    ref = rows["fp32"]
    print(f"\n{'config':15} " + " ".join(f"{k:>16}" for k in KEYS) + "   (% of FP32, validation)")
    for name, r in rows.items():
        pct = [100 * r[k] / max(ref[k], 1e-9) for k in KEYS]
        print(f"{name:15} " + " ".join(f"{r[k]:.3f} ({p:5.1f}%)".rjust(16) for k, p in zip(KEYS, pct)))
    if failed:
        print("failed to build or run: " + ", ".join(failed))
    print(f"\nwrote {args.out}")

if __name__ == "__main__":
    main()
