"""Cost of training each RQ1 model: GPU memory, host RAM and time.

Accuracy alone does not show what a shared model costs or saves, so this
measures, for det_only, lane_only, mt_uncertainty and mt_equal, with the exact
training settings of train.py (batch 8, 2-step accumulation, AMP, AdamW, EMA):

  peak GPU memory   torch peak allocated and reserved, plus the whole process
                    as the driver sees it (incl. CUDA context; needs nvidia-ml-py)
  host RAM          peak resident memory of the main process and its data workers
  time              seconds per batch here, and the real epoch times and total
                    training hours from each run's results.csv

Each model is measured in its own fresh process so peaks do not mix.

    python cost_train.py                       # all 4 models, 120 batches each (~2 min per model)
    python cost_train.py --models mt_equal     # just one
        -> runs/cost_train.csv                 one row per model

Close other GPU apps first (browser, games) for clean memory numbers.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT

MODELS = {   # name: (tasks, weighting) exactly as trained
    "det_only": (["det"], "equal"),
    "lane_only": (["lane"], "equal"),
    "mt_uncertainty": (["det", "lane"], "uncertainty"),
    "mt_equal": (["det", "lane"], "equal"),
}


class HostRAM:
    """Samples resident memory of this process and its children (DataLoader workers)."""

    def __init__(self, every=0.2):
        import psutil
        self.proc, self.every = psutil.Process(), every
        self.peak_main = self.peak_total = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                main = self.proc.memory_info().rss
                kids = sum(c.memory_info().rss for c in self.proc.children(recursive=True))
            except Exception:
                main, kids = self.proc.memory_info().rss, 0
            self.peak_main, self.peak_total = max(self.peak_main, main), max(self.peak_total, main + kids)
            time.sleep(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def nvml_used_mb():
    """Memory used on the whole GPU per the driver (MB), or None without nvidia-ml-py."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:
        return None


def run_history(run_dir):
    """Real epoch times from a finished run's results.csv."""
    path = os.path.join(run_dir, "results.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["train_s"]) for r in rows if r.get("train_s")])
    return {"epochs": len(rows), "epoch_s_median": round(float(np.median(t)), 1),
            "train_h_total": round(float(t.sum()) / 3600, 2)}


def measure_one(name, args):
    """Train for --batches batches with train.py's settings; return one result row."""
    from losses import DetectionLoss, EqualWeighting, LaneLoss, UncertaintyWeighting
    from model import MultiTaskNet, count_params
    from train import ModelEMA, build_loader, build_optimizer

    tasks, weighting_name = MODELS[name]
    gpu_before = nvml_used_mb()             # before this process creates its CUDA context
    device = torch.device("cuda")
    torch.manual_seed(0)
    loader_args = argparse.Namespace(root=args.root, image_root=args.image_root, batch=args.batch,
                                     workers=args.workers)
    loader = build_loader("train", loader_args, train=True)

    with HostRAM() as ram:
        model = MultiTaskNet(nc=len(CLASS_NAMES), tasks=tasks, pretrained=False).to(device)
        multi = len(tasks) > 1
        weighting = (UncertaintyWeighting if multi and weighting_name == "uncertainty"
                     else EqualWeighting)(tasks).to(device)
        det_loss = DetectionLoss(len(CLASS_NAMES)) if "det" in tasks else None
        lane_loss = LaneLoss() if "lane" in tasks else None
        optimizer = build_optimizer(model, weighting, 1e-4, 0.05)
        scaler = torch.amp.GradScaler("cuda")
        ema = ModelEMA(model)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        times, gpu_peak = [], 0.0
        it = iter(loader)
        for i in range(args.warmup + args.batches):
            batch = next(it)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            images = batch["images"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(images)
            losses = {}
            if det_loss:
                losses["det"], _ = det_loss(out["det"], batch["targets"].to(device))
            if lane_loss:
                losses["lane"], _ = lane_loss(out["lane"], batch["masks"].to(device, non_blocking=True))
            scaler.scale(weighting(losses) / args.accum).backward()
            if (i + 1) % args.accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            torch.cuda.synchronize()
            if i >= args.warmup:
                times.append(time.perf_counter() - t0)
            if i % 20 == 0:
                used = nvml_used_mb()
                if used is not None:
                    gpu_peak = max(gpu_peak, used)
                print(f"  {name} batch {i}/{args.warmup + args.batches}", flush=True)
        used = nvml_used_mb()
        if used is not None:
            gpu_peak = max(gpu_peak, used)

    t = np.array(times)
    row = {"model": name, "tasks": "+".join(tasks), "weighting": weighting_name if multi else "-",
           "gpu": torch.cuda.get_device_name(), "batch": args.batch, "accum": args.accum,
           "params_M": round(count_params(model), 3),
           "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
           "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
           "gpu_process_GB": round((gpu_peak - gpu_before) / 1024, 3) if gpu_before is not None else "",
           "host_ram_main_GB": round(ram.peak_main / 2**30, 3),
           "host_ram_total_GB": round(ram.peak_total / 2**30, 3),
           "s_per_batch": round(float(np.median(t)), 4),
           "img_per_s": round(args.batch / float(np.median(t)), 1)}
    row.update(run_history(os.path.join(args.runs, name)))
    return row


def save_row(out_csv, row, key="model"):
    rows = []
    if os.path.exists(out_csv):
        with open(out_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r[key] != row[key]]
    rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20, help="untimed batches first")
    ap.add_argument("--batches", type=int, default=100, help="timed batches")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "cost_train.csv"))
    ap.add_argument("--one", help=argparse.SUPPRESS)       # internal: measure one model in this process
    args = ap.parse_args()

    if args.one:
        print("ROW " + json.dumps(measure_one(args.one, args)), flush=True)
        return
    if not torch.cuda.is_available():
        raise SystemExit("needs the NVIDIA GPU")
    for name in args.models:
        print(f"measuring {name} (fresh process)", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", name] + sys.argv[1:]
        res = subprocess.run(cmd, capture_output=True, text=True)
        rows = [l[4:] for l in res.stdout.splitlines() if l.startswith("ROW ")]
        if not rows:
            print(res.stdout[-2000:], res.stderr[-3000:])
            raise SystemExit(f"{name} failed")
        row = json.loads(rows[-1])
        save_row(args.out, row)
        print(f"  {name}: peak GPU {row['peak_reserved_GB']} GB reserved "
              f"({row['gpu_process_GB'] or '?'} GB whole process), host RAM {row['host_ram_total_GB']} GB, "
              f"{row['img_per_s']} img/s, real epoch {row.get('epoch_s_median', '?')} s", flush=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
