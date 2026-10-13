"""Credibility check 2: where does each TensorRT engine spend its time?

Builds a profiling copy of each engine (*_profile.engine, same precision, but
with per-layer details kept), then times every engine layer with TensorRT's
IProfiler over many runs. Each layer is grouped by its engine layer type:
conversion (Reformat / Quantize / Cast layers, which only move data between
precisions or memory layouts), convolution, matmul, fused elementwise/norm
kernels, and other. This measures, rather than infers, how much
of the INT8 engines' time goes to switching precision.

    python trt_profile.py
        -> runs/profile/<name>_layers.csv   one row per engine layer
        -> runs/profile/summary.csv         time per category for each engine

Default engines: FP16, INT8 PTQ (all layers) and INT8 QAT.
Per-layer profiling adds overhead, so the totals are higher than the latency
from trt_eval.py; compare the shares, not the absolute sums.
"""
import argparse
import collections
import csv
import json
import os

import torch

from trt_eval import TRTRunner

DEFAULT_ENGINES = [
    "fp16=runs/mt_equal/model_fp16.onnx",
    "int8_ptq=runs/mt_equal/model_int8_entropy.onnx",
    "int8_qat=runs/mt_equal_qat/model_int8_qat.onnx",
]
# engine layer types -> category; matched on the LayerType the inspector reports, not on
# layer names (fused layers carry names like "Conv + ..._QuantizeLinear" but are convolutions)
CATEGORIES = {
    "conversion (Reformat/Quantize/Cast)": ("reformat", "quantize", "dequantize", "cast"),
    "convolution": ("convolution", "jitconv"),
    "matmul": ("gemm", "matrixmultiply"),
    "fused elementwise / norm (kgen, fusion)": ("kgen", "fusion", "pointwise", "elementwise", "normalization"),
    "zero-cost (NoOp, sync)": ("noop", "signal", "wait"),
}


def layer_info(runner):
    """{engine layer name: (layer type, output precision)} from the engine inspector."""
    trt = runner.trt
    inspector = runner.engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    out = {}
    for layer in info.get("Layers", []):
        if not isinstance(layer, dict):        # names only: engine was built without detailed verbosity
            continue
        outputs = layer.get("Outputs") or [{}]
        fmt = str(outputs[0].get("Format/Datatype", ""))
        prec = ("INT8" if "int8" in fmt.lower() else "FP16" if ("half" in fmt.lower() or "fp16" in fmt.lower())
                else "FP32" if ("float" in fmt.lower() or "fp32" in fmt.lower()) else (fmt or "?"))
        out[layer.get("Name", "")] = (layer.get("LayerType", "?"), prec)
    return out


def category(ltype):
    t = ltype.lower()
    for cat, keys in CATEGORIES.items():
        if any(k in t for k in keys):
            return cat
    return "other (resize, shuffle, softmax, ...)"


def profile(runner, runs):
    trt = runner.trt

    class LayerTimer(trt.IProfiler):
        def __init__(self):
            trt.IProfiler.__init__(self)
            self.ms = collections.defaultdict(float)

        def report_layer_time(self, layer_name, ms):
            self.ms[layer_name] += ms

    timer = LayerTimer()
    runner.inputs["images"].copy_(torch.randn(runner.inputs["images"].shape, device="cuda"))
    for _ in range(20):                         # warm-up without the profiler
        runner.run_only()
    runner.stream.synchronize()
    runner.context.profiler = timer
    for _ in range(runs):
        runner.run_only()
        runner.stream.synchronize()
    return {k: v / runs for k, v in timer.ms.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="*", default=DEFAULT_ENGINES, help="name=onnx path pairs")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--top", type=int, default=12, help="print the N slowest layers per engine")
    ap.add_argument("--out-dir", default="runs/profile")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("TensorRT profiling needs an NVIDIA GPU")
    os.makedirs(args.out_dir, exist_ok=True)

    summary = []
    for spec in args.engines:
        name, path = spec.split("=", 1)
        print(f"\n=== {name}: {path}")
        runner = TRTRunner(path, detailed=True)
        info = layer_info(runner)
        times = profile(runner, args.runs)
        total = sum(times.values())
        rows = []
        for lname, ms in sorted(times.items(), key=lambda kv: -kv[1]):
            ltype, prec = info.get(lname, ("?", "?"))
            rows.append({"layer": lname, "type": ltype, "precision": prec,
                         "category": category(ltype), "ms": round(ms, 4),
                         "share_pct": round(100 * ms / total, 2)})
        with open(os.path.join(args.out_dir, f"{name}_layers.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        cats = collections.defaultdict(lambda: [0.0, 0])
        for r in rows:
            cats[r["category"]][0] += r["ms"]
            cats[r["category"]][1] += 1
        print(f"{len(rows)} engine layers, {total:.2f} ms per run with profiling on")
        for c, (ms, n) in sorted(cats.items(), key=lambda kv: -kv[1][0]):
            print(f"  {c:40} {n:4d} layers {ms:7.3f} ms  {100 * ms / total:5.1f}%")
            summary.append({"engine": name, "category": c, "layers": n, "ms": round(ms, 4),
                            "share_pct": round(100 * ms / total, 2), "total_ms": round(total, 4)})
        print(f"  slowest {args.top} layers:")
        for r in rows[:args.top]:
            print(f"    {r['ms']:7.3f} ms  {r['type'][:22]:22} {r['layer'][:70]}")
        del runner
        torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {args.out_dir}/summary.csv and per-engine layer tables")


if __name__ == "__main__":
    main()
