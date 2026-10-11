"""Phase 3 step 5: quantization-aware training (QAT), the fallback when PTQ misses 90%.

PTQ only reached 90% of FP32 when backbone stages 0-1 stayed in FP16, which made
INT8 slower than plain FP16 (see sensitivity.py). QAT lets the network adapt
to INT8 rounding: ModelOpt inserts fake-quant (quantize -> dequantize) ops on
every Conv/Linear weight (per channel) and input (per tensor), calibrates their
ranges on the same 500 calibration images as PTQ, then fine-tunes the trained
model for a few epochs with a small learning rate while the rounding is simulated.

    python qat.py --weights runs/mt_equal/best.pt
        -> runs/mt_equal_qat/qat_best.pth         ModelOpt checkpoint (best val fitness)
        -> runs/mt_equal_qat/results.csv          per-epoch losses and val metrics
        -> runs/mt_equal_qat/model_int8_qat.onnx  Q/DQ ONNX, FP16 outside the INT8 layers

    python trt_eval.py --onnx runs/mt_equal_qat/model_int8_qat.onnx --name int8_qat

    # export again from an existing checkpoint without training
    python qat.py --weights runs/mt_equal/best.pt --export-only

    # QAT-tuned weights without fake-quant, for ONNX PTQ with the faster "full" Q/DQ placement
    python qat.py --weights runs/mt_equal/best.pt --export-plain
        -> runs/mt_equal_qat/model.onnx
    python quantize.py --onnx runs/mt_equal_qat/model.onnx --preset full --calib runs/mt_equal/calib.npy --tag qatw
    python trt_eval.py --onnx runs/mt_equal_qat/model_int8_entropy_qatw.onnx --name int8_qat_weights_full

The ONNX file has the same layout as quantize.py's output (INT8 Q/DQ on Conv/MatMul,
FP16 elsewhere, FP32 inputs and outputs), so trt_eval.py builds it the same way.
Q/DQ placement decides TensorRT speed: with Q/DQ only on Conv/MatMul inputs the
engine switches between INT8 and FP16 around every residual Add and Concat and
runs at about the same speed as PTQ convmm_only (6.7 ms), while ModelOpt ONNX's
default placement keeps those in INT8 too (5.4 ms). --export-plain lets the
fine-tuned weights go through that faster ONNX PTQ path.
The DFL decode conv has fixed, non-trainable weights, and LayerNorm gains nothing
from INT8 in TensorRT, so both stay unquantized.

Requires: pip install "nvidia-modelopt[torch,onnx]"
"""
import argparse
import copy
import csv
import math
import os
import random
import time

import numpy as np
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT
from export import load_model
from losses import DetectionLoss, LaneLoss
from model import ExportWrapper
from train import build_loader, fitness, validate


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="FP32 best.pt from train.py")
    ap.add_argument("--calib", default=None, help="default: calib.npy next to the weights")
    ap.add_argument("--out", default=None, help="default: <run dir>_qat")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4, help="peak LR, cosine down to 1%% (FP32 training used 1e-3)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (smoke tests)")
    ap.add_argument("--calib-images", type=int, default=0, help="use only the first N calibration images (0 = all)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="skip training, export qat_best.pth to ONNX")
    ap.add_argument("--export-plain", action="store_true",
                    help="export qat_best.pth with fake-quant disabled to model.onnx, for quantize.py")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def quant_config():
    import modelopt.torch.quantization as mtq
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)          # weights per channel, inputs per tensor, max calibration
    cfg["quant_cfg"] += [{"quantizer_name": "*dfl*", "enable": False},
                         {"quantizer_name": "*", "parent_class": "nn.LayerNorm", "enable": False}]
    return cfg


def quantize_model(model, calib, device, batch=8):
    """Insert fake-quant ops and calibrate their ranges on the calibration images."""
    import modelopt.torch.quantization as mtq

    def forward_loop(m):
        m.eval()
        with torch.no_grad():
            for i in range(0, len(calib), batch):
                m(torch.from_numpy(np.ascontiguousarray(calib[i:i + batch])).to(device))

    model = mtq.quantize(model, quant_config(), forward_loop)
    mtq.print_quant_summary(model)
    return model


def export_qat_onnx(model, path):
    """Q/DQ ONNX with FP32 I/O; layers between the Q/DQ pairs are cast to FP16 like quantize.py does."""
    import onnx
    from modelopt.onnx.autocast import convert_to_mixed_precision

    model = model.cpu().float().eval()
    fp32_path = path.replace(".onnx", "_fp32.onnx")
    x = torch.randn(1, 3, 384, 640)
    torch.onnx.export(ExportWrapper(model), x, fp32_path, opset_version=17, dynamo=False,
                      input_names=["images"], output_names=list(model.tasks))
    fp16 = convert_to_mixed_precision(onnx_path=fp32_path, low_precision_type="fp16", keep_io_types=True)
    onnx.save(fp16, path)
    ops = [n.op_type for n in fp16.graph.node]
    print(f"wrote {path}: {ops.count('QuantizeLinear')} QuantizeLinear / {ops.count('DequantizeLinear')} "
          f"DequantizeLinear nodes (FP32 Q/DQ version: {fp32_path})")


def main():
    args = parse_args()
    import modelopt.torch.opt as mto

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    run_dir = os.path.dirname(os.path.abspath(args.weights))
    save_dir = args.out or run_dir + "_qat"
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, "qat_best.pth")
    onnx_path = os.path.join(save_dir, "model_int8_qat.onnx")

    model = load_model(args.weights, device)
    tasks = list(model.tasks)

    if args.export_only:
        mto.restore(model, best_path)
        export_qat_onnx(model, onnx_path)
        return
    if args.export_plain:
        import modelopt.torch.quantization as mtq
        from export import export_onnx
        mto.restore(model, best_path)
        mtq.disable_quantizer(model, "*")
        plain_path = os.path.join(save_dir, "model.onnx")
        export_onnx(model.cpu().float().eval(), plain_path)
        print(f"wrote {plain_path} (QAT weights, no Q/DQ)")
        return

    calib = np.load(args.calib or os.path.join(run_dir, "calib.npy"), mmap_mode="r")
    if args.calib_images:
        calib = calib[:args.calib_images]
    print(f"calibrating fake-quant ranges on {len(calib)} images")
    model = quantize_model(model, calib, device, args.batch)

    train_loader = build_loader("train", args, train=True)
    val_loader = build_loader("val", args, train=False)
    det_loss = DetectionLoss(len(CLASS_NAMES)) if "det" in tasks else None
    lane_loss = LaneLoss() if "lane" in tasks else None

    # equal task weights, as in the mt_equal run being quantized
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    batches = min(len(train_loader), args.max_batches) if args.max_batches else len(train_loader)
    total_steps = max(1, args.epochs * (batches // args.accum))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    res = validate(model, val_loader, tasks, device, amp, args.max_batches)
    best = fitness(res, tasks)
    print(f"after calibration, before fine-tuning: {res} fitness {best:.4f}")
    mto.save(model, best_path)
    csv_path = os.path.join(save_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "lr", "train_s", *res.keys(), "fitness"])
        csv.writer(f).writerow([-1, "", "", "", *res.values(), best])

    for epoch in range(args.epochs):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(images)
            total = 0.0
            if det_loss:
                total = total + det_loss(out["det"], batch["targets"].to(device))[0]
            if lane_loss:
                total = total + lane_loss(out["lane"], batch["masks"].to(device, non_blocking=True))[0]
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
            loss_sum += float(total.detach())
            n += 1
            if i % 50 == 0:
                print(f"qat epoch {epoch} batch {i}/{batches} loss {float(total.detach()):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)

        res = validate(model, val_loader, tasks, device, amp, args.max_batches)
        fit = fitness(res, tasks)
        if fit > best:
            best = fit
            mto.save(model, best_path)
        row = [epoch, loss_sum / max(n, 1), scheduler.get_last_lr()[0], round(time.time() - t0, 1), *res.values(), fit]
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"qat epoch {epoch} | loss {row[1]:.4f} | " + " | ".join(f"{k} {v:.4f}" for k, v in res.items())
              + f" | fitness {fit:.4f} (best {best:.4f})", flush=True)

    print(f"done, best fitness {best:.4f}; exporting {best_path}")
    model = load_model(args.weights, "cpu")
    mto.restore(model, best_path)
    export_qat_onnx(model, onnx_path)


if __name__ == "__main__":
    main()
