"""Train MultiTaskNet (or a single-task baseline) in FP32 with mixed precision.

Runs the same locally and in a Kaggle notebook; only --root / --image-root change.

    # multi-task on the local RTX 3060 (6 GB): batch 8, 2-step accumulation = effective 16
    python train.py --name mt_uncertainty

    # single-task baselines (e.g. on Kaggle)
    python train.py --tasks det  --name det_only  --root /kaggle/input/bdd100k-10k-multitask \
                    --image-root /kaggle/input/bdd100k-10k-multitask/images --out /kaggle/working/runs
    python train.py --tasks lane --name lane_only ...

    # continue an interrupted run (Kaggle sessions stop after 12 h)
    python train.py --name mt_uncertainty --resume

    # quick pipeline check: 2 epochs of 5 batches
    python train.py --name smoke --epochs 2 --max-batches 5

Output in <out>/<name>/: last.pt, best.pt (EMA weights, best validation fitness),
results.csv (one row per epoch) and args.json.
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn, seed_worker
from losses import DetectionLoss, EqualWeighting, LaneLoss, UncertaintyWeighting
from metrics import DetMetric, LaneMetric, nms
from model import MultiTaskNet


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["det", "lane"], choices=["det", "lane"])
    ap.add_argument("--weighting", default="uncertainty", choices=["uncertainty", "equal"],
                    help="how to combine task losses (multi-task only)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--name", default="exp")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (0 = all), for smoke tests")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/<name>/last.pt")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


class ModelEMA:
    """Exponential moving average of weights; evaluated and saved instead of the raw model."""

    def __init__(self, model, decay=0.9999, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def build_optimizer(model, weighting, lr, weight_decay):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)       # no decay on norms and biases
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay + list(weighting.parameters()), "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def build_loader(split, args, train):
    ds = BDDMultiTask(split, args.root, args.image_root)
    return DataLoader(ds, batch_size=args.batch, shuffle=train, drop_last=train,
                      num_workers=args.workers, collate_fn=collate_fn,
                      pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker if args.workers > 0 else None,
                      persistent_workers=args.workers > 0)


@torch.no_grad()
def validate(model, loader, tasks, device, amp, max_batches=0):
    model.eval()
    det_m, lane_m = DetMetric(len(CLASS_NAMES), CLASS_NAMES), LaneMetric()
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        images = batch["images"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(images)
        if "det" in tasks:
            det_m.update(nms(out["det"].float()), batch["targets"].to(device))
        if "lane" in tasks:
            lane_m.update(out["lane"].float(), batch["masks"].to(device))
    res = {}
    if "det" in tasks:
        res.update(det_m.compute())
    if "lane" in tasks:
        res.update(lane_m.compute())
    return res


def fitness(res, tasks):
    """Single number for picking best.pt: mean of the primary metric of each task."""
    keys = {"det": "mAP50", "lane": "lane_IoU"}
    return float(np.mean([res.get(keys[t], 0.0) for t in tasks]))


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    save_dir = os.path.join(args.out, args.name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader = build_loader("train", args, train=True)
    val_loader = build_loader("val", args, train=False)

    model = MultiTaskNet(nc=len(CLASS_NAMES), tasks=args.tasks, pretrained=not args.no_pretrained).to(device)
    multi = len(args.tasks) > 1
    weighting = (UncertaintyWeighting if multi and args.weighting == "uncertainty" else EqualWeighting)(args.tasks).to(device)
    det_loss = DetectionLoss(len(CLASS_NAMES)) if "det" in args.tasks else None
    lane_loss = LaneLoss() if "lane" in args.tasks else None

    optimizer = build_optimizer(model, weighting, args.lr, args.weight_decay)
    batches = min(len(train_loader), args.max_batches) if args.max_batches else len(train_loader)
    steps_per_epoch = max(1, batches // args.accum)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(args.warmup_epochs * steps_per_epoch))

    def lr_lambda(step):        # linear warmup, then cosine down to 1% of the peak
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    ema = ModelEMA(model)
    start_epoch, best = 0, -1.0

    last_path, best_path = os.path.join(save_dir, "last.pt"), os.path.join(save_dir, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        weighting.load_state_dict(ck["weighting"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {ck['epoch']} (best fitness {best:.4f})")

    print(f"device {device}, amp {amp}, tasks {args.tasks}, weighting {type(weighting).__name__}, "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images, "
          f"{steps_per_epoch} optimizer steps per epoch")
    csv_path = os.path.join(save_dir, "results.csv")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        sums, n = {}, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(images)
            losses, items = {}, {}
            if det_loss:
                losses["det"], parts = det_loss(out["det"], batch["targets"].to(device))
                items.update({f"det_{k}": v for k, v in parts.items()})
            if lane_loss:
                losses["lane"], parts = lane_loss(out["lane"], batch["masks"].to(device, non_blocking=True))
                items.update({f"lane_{k}": v for k, v in parts.items()})
            total = weighting(losses)
            if not torch.isfinite(total):
                print(f"non-finite loss at epoch {epoch} batch {i}, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(total / args.accum).backward()

            if (i + 1) % args.accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)

            for k, v in {"loss": total, **losses, **items}.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
            if i % 50 == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                print(f"epoch {epoch} batch {i}/{batches} loss {float(total):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} gpu_mem {mem:.2f} GB", flush=True)

        row = {"epoch": epoch, **{k: v / max(n, 1) for k, v in sums.items()},
               "lr": scheduler.get_last_lr()[0], "train_s": round(time.time() - t0, 1)}
        row.update({f"w_{t}": w for t, w in weighting.weights().items()})

        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            res = validate(ema.ema, val_loader, args.tasks, device, amp, args.max_batches)
            row.update(res)
            row["fitness"] = fitness(res, args.tasks)
            if row["fitness"] > best:
                best = row["fitness"]
                torch.save({"model": ema.ema.state_dict(), "tasks": args.tasks, "epoch": epoch,
                            "metrics": res}, best_path)

        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                    "weighting": weighting.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "tasks": args.tasks}, last_path)

        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)

    print(f"done, best fitness {best:.4f}, weights in {best_path}")


if __name__ == "__main__":
    main()
