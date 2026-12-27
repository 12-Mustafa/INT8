"""Credibility check 1: 95% bootstrap confidence intervals for the accuracy results.

Each model is scored once on the 1,000 held-out test images and the per-image
results are cached. The test set is then resampled with replacement (the same
resamples for every model, i.e. a paired bootstrap), and each metric and each
model's ratio to FP32 is recomputed on every resample. The 2.5th and 97.5th
percentiles give the 95% interval. A ratio interval that lies entirely below
90% means the model misses the target; one that contains 100% means the
difference from FP32 is not significant.

    python bootstrap_ci.py
        -> runs/bootstrap_ci.csv           one row per (model, group, metric)
        -> runs/bootstrap_cache/<name>.pt  per-image results (reused on reruns)

Default models are the same as condition_eval.py: FP32, FP16 and INT8 QAT.
"""
import argparse
import csv
import os

import numpy as np
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from condition_eval import DEFAULT_MODELS, GROUPS, make_runner
from export import calibration_test_split, drop_shared_prefix
from metrics import DetMetric, compute_ap, nms

METRICS = ["mAP50", "AP50_pedestrian", "lane_IoU"]
REPORT_GROUPS = ["all", "no_shared_train", "no_shared_trainval", "day", "night", "clear", "adverse"]


def per_image_results(runner, ds, test_idx, device):
    """Per test image: detection stats tuple (as DetMetric stores it), lane tp/fp/fn, and its groups."""
    det = DetMetric(len(CLASS_NAMES), CLASS_NAMES)
    lane, groups = [], []
    for k, i in enumerate(test_idx):
        batch = collate_fn([ds[i]])
        out = runner(batch["images"].to(device))
        det.update(nms(out["det"].to(device)), batch["targets"].to(device))
        pred = out["lane"].to(device).sigmoid() > 0.5
        gt = batch["masks"].to(device) > 0.5
        lane.append((int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())))
        groups.append([g for g, test in GROUPS.items() if test(batch["meta"][0])])
        if k % 200 == 0:
            print(f"  scored {k}/{len(test_idx)}", flush=True)
    return {"det": det.stats, "lane": lane, "groups": groups}


def prepare(res):
    """Flatten per-image results into arrays sorted by confidence, so a resample is just a weight per image."""
    n = len(res["lane"])
    correct = [st[0][:, 0].numpy() for st in res["det"]]                      # TP at IoU 0.5
    conf = np.concatenate([st[1].numpy() for st in res["det"]])
    order = np.argsort(-conf, kind="stable")
    gt_counts = np.zeros((n, len(CLASS_NAMES)))
    for i, st in enumerate(res["det"]):
        for c in range(len(CLASS_NAMES)):
            gt_counts[i, c] = int((st[3] == c).sum())
    return {
        "correct": np.concatenate(correct).astype(float)[order],
        "pcls": np.concatenate([st[2].numpy() for st in res["det"]])[order],
        "img": np.concatenate([np.full(len(c), i) for i, c in enumerate(correct)])[order],
        "gt": gt_counts,
        "lane": np.array(res["lane"], dtype=float),
    }


def metrics_on(prep, weights):
    """mAP50, pedestrian AP50 and lane IoU with each image counted `weights[i]` times
    (all ones = the plain test set; bootstrap counts = one resample)."""
    w = weights[prep["img"]]
    ap50 = []
    for c in range(len(CLASS_NAMES)):
        sel = prep["pcls"] == c
        n_gt = (weights * prep["gt"][:, c]).sum()
        if n_gt == 0 or not sel.any():
            ap50.append(0.0)
            continue
        tp = np.cumsum(w[sel] * prep["correct"][sel])
        fp = np.cumsum(w[sel] * (1 - prep["correct"][sel]))
        ap50.append(compute_ap(tp / n_gt, tp / np.maximum(tp + fp, 1e-9)))
    tp, fp, fn = (weights[:, None] * prep["lane"]).sum(0)
    return [float(np.mean(ap50)), ap50[CLASS_NAMES.index("pedestrian")], tp / max(tp + fp + fn, 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, help="name=path pairs; the first is the reference")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test images (0 = all 1,000)")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.backend == "trt" else "cpu")
    cache_dir = os.path.join(args.out_dir, "bootstrap_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ds = None
    results = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        cache = os.path.join(cache_dir, f"{name}.pt")
        if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
            results[name] = torch.load(cache, weights_only=False)
            print(f"{name}: per-image results loaded from {cache}")
            continue
        if ds is None:
            ds = BDDMultiTask("test_calibration", args.root, args.image_root)
            _, test_idx = calibration_test_split(len(ds))
            test_idx = test_idx[:args.limit] if args.limit else test_idx
        print(f"\n=== scoring {name}: {path}")
        runner = make_runner(path, args.backend, device)
        results[name] = per_image_results(runner, ds, test_idx, device)
        torch.save(results[name], cache)
        del runner
        if device.type == "cuda":
            torch.cuda.empty_cache()

    names = list(results)
    ref = names[0]
    n = len(results[ref]["lane"])
    # robustness subsets: drop test images that share a recording drive (filename prefix) with training data
    _, all_idx = calibration_test_split(1500)
    all_idx = all_idx[:n]
    pos = {i: k for k, i in enumerate(all_idx)}
    subsets = {f"no_shared_{e}": {pos[i] for i in drop_shared_prefix(args.root, all_idx, e)} for e in ("train", "trainval")}
    if any(len(r["lane"]) != n for r in results.values()):
        raise SystemExit("cached results cover different numbers of images; delete runs/bootstrap_cache and rerun")
    rng = np.random.default_rng(args.seed)
    preps = {m: prepare(results[m]) for m in names}
    rows = []
    for g in REPORT_GROUPS:
        if g in subsets:
            members = np.array(sorted(subsets[g]))
        else:
            members = np.array([i for i in range(n) if g in results[ref]["groups"][i]])
        if len(members) == 0:
            continue
        print(f"\n--- {g} ({len(members)} images, {args.resamples} resamples)")
        base = np.zeros(n)
        base[members] = 1
        point = {m: metrics_on(preps[m], base) for m in names}
        boot = {m: [] for m in names}
        for _ in range(args.resamples):
            weights = np.bincount(rng.choice(members, size=len(members), replace=True), minlength=n).astype(float)
            for m in names:
                boot[m].append(metrics_on(preps[m], weights))
        boot = {m: np.array(v) for m, v in boot.items()}
        for m in names:
            for j, metric in enumerate(METRICS):
                lo, hi = np.percentile(boot[m][:, j], [2.5, 97.5])
                row = {"group": g, "images": len(members), "model": m, "metric": metric,
                       "value": round(point[m][j], 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
                if m != ref and point[ref][j] > 0:
                    ratio = boot[m][:, j] / np.maximum(boot[ref][:, j], 1e-9)
                    rlo, rhi = np.percentile(ratio, [2.5, 97.5])
                    row.update({f"pct_of_{ref}": round(100 * point[m][j] / max(point[ref][j], 1e-9), 1),
                                "pct_ci_low": round(100 * rlo, 1), "pct_ci_high": round(100 * rhi, 1)})
                rows.append(row)
                pct = (f"  {row[f'pct_of_{ref}']:5.1f}% of {ref} [{row['pct_ci_low']:.1f}, {row['pct_ci_high']:.1f}]"
                       if f"pct_of_{ref}" in row else "")
                print(f"{m:10} {metric:16} {row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]{pct}")

    out_csv = os.path.join(args.out_dir, "bootstrap_ci.csv")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
