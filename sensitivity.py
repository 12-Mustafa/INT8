"""Phase 3 step 4: which parts of the network lose accuracy under INT8?

For each variant below, quantize.py re-calibrates the model, trt_eval.py builds
the engine, times it and scores it on the 1,000 test images, and the row goes
into quant_results.csv as int8_<tag>.

Round 1 (preset "full", ModelOpt's default op set) kept one region in FP16 at a
time. None of them recovered accuracy, so the loss is not in the heads, neck or
transformers. A layer-by-layer FP32 vs INT8 comparison on real images showed the
error already at 15% after the first inverted-residual 1x1 conv and ~60% by
stage 1: BatchNorm folding leaves large biases that cancel most of W*x, so the
small per-tensor activation rounding error is amplified about 4x per block.
Round 2 therefore tests the backbone convs, and the mixed preset (only Conv/MatMul
quantized, no Q/DQ on residual Add, Concat, LayerNorm and Resize inputs).

    python sensitivity.py --onnx runs/mt_equal/model.onnx
    python sensitivity.py --onnx runs/mt_equal/model.onnx --round2
    python sensitivity.py --onnx runs/mt_equal/model.onnx --only lane_fp16 heads_fp16
    python sensitivity.py --onnx ... --backend ort --limit 50   # CPU check without TensorRT

Already-quantized ONNX files and built engines are reused, so an interrupted
sweep can simply be started again.
"""
import argparse
import os

import torch

from bdd_multitask import DEFAULT_IMAGE_ROOT, ROOT
from quantize import quantize_int8
from trt_eval import ORTRunner, TRTRunner, evaluate, measure_latency, save_row

# tag: (calibration method, preset, FP16 groups for the mixed preset, extra node regexes kept in FP16)
VARIANTS = {
    # round 1: ModelOpt default op set, one region in FP16
    "max":              ("max", "full", None, None),
    "lane_fp16":        ("entropy", "full", None, [r"/model/lane/.*"]),
    "det_fp16":         ("entropy", "full", None, [r"/model/det/.*"]),
    "heads_fp16":       ("entropy", "full", None, [r"/model/lane/.*", r"/model/det/.*"]),
    "det_out_fp16":     ("entropy", "full", None, [r"/model/det/(dfl|box\.\d/box\.\d\.2|cls\.\d/cls\.\d\.2)/.*"]),
    "neck_fp16":        ("entropy", "full", None, [r"/model/neck/.*"]),
    "transformer_fp16": ("entropy", "full", None, [r".*/transformer/.*"]),
    # round 2: backbone convs, and the mixed preset (only Conv/MatMul quantized)
    "stem_fp16":        ("entropy", "full", None, [r"/model/backbone/stem/.*"]),
    "early_fp16":       ("entropy", "full", None, [r"/model/backbone/(stem|stages_0|stages_1)/.*"]),
    "backbone_fp16":    ("entropy", "full", None, [r"/model/backbone/.*"]),
    "convmm_only":      ("entropy", "mixed", [], None),
    "mixed":            ("entropy", "mixed", None, None),
    "mixed_max":        ("max", "mixed", None, None),
    # round 3: intervention test of the bias-cancellation explanation (layerwise_diag.py).
    # The 1x1 expansion convs of stages 0-2 have bias norms 3-5x their output; if their
    # INT8 inputs cause the loss, keeping only them in FP16 should recover most accuracy,
    # while keeping the depthwise (low ratio) or projection convs in FP16 should not.
    "expand_fp16":      ("entropy", "full", None, [r"/model/backbone/stages_[0-2]/.*/conv1_1x1/.*"]),
    "dw_fp16":          ("entropy", "full", None, [r"/model/backbone/stages_[0-2]/.*/conv2_kxk/.*"]),
    "project_fp16":     ("entropy", "full", None, [r"/model/backbone/stages_[0-2]/.*/conv3_1x1/.*"]),
}
ROUND2 = ["stem_fp16", "early_fp16", "backbone_fp16", "convmm_only", "mixed", "mixed_max"]
ROUND3 = ["expand_fp16", "dw_fp16", "project_fp16"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="FP32 model.onnx from export.py")
    ap.add_argument("--only", nargs="*", choices=list(VARIANTS), help="run just these variants")
    ap.add_argument("--round2", action="store_true", help=f"run just {ROUND2}")
    ap.add_argument("--round3", action="store_true", help=f"run just {ROUND3}")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test images (0 = all 1,000)")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    out_csv = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), "quant_results.csv")
    cuda = torch.cuda.is_available() and args.backend == "trt"
    device = torch.device("cuda" if cuda else "cpu")

    for tag in args.only or (ROUND2 if args.round2 else ROUND3 if args.round3 else VARIANTS):
        method, preset, groups, exclude = VARIANTS[tag]
        print(f"\n=== {tag}: {method} calibration, preset {preset}, FP16 kept for "
              f"{(groups if groups is not None else 'all groups') if preset == 'mixed' else ''}{exclude or ''}")
        q_name = f"model_int8_{method}" + ("_mixed" if preset == "mixed" else "") + f"_{tag}.onnx"
        q_path = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), q_name)
        if not os.path.exists(q_path):
            q_path = quantize_int8(args.onnx, method=method, exclude_nodes=exclude, tag=tag,
                                   preset=preset, fp16_groups=groups)

        runner = TRTRunner(q_path) if args.backend == "trt" else ORTRunner(q_path)
        row = {"name": f"int8_{tag}" + ("_ort" if args.backend == "ort" else ""), "file": os.path.basename(q_path),
               "gpu": torch.cuda.get_device_name() if cuda else "cpu", "preset": preset,
               "fp16_layers": " ".join((["groups:" + ",".join(groups if groups is not None else ["all"])]
                                        if preset == "mixed" else []) + (exclude or []))}
        if isinstance(runner, TRTRunner):
            row["engine_mb"] = round(runner.engine_mb, 2)
            lat = measure_latency(runner, device, iters=args.iters)
            row.update({k: round(float(v), 3) for k, v in lat.items()})
            print(f"latency: mean {lat['lat_mean_ms']:.2f} ms ({lat['fps']:.0f} FPS)")
        res = evaluate(runner, args.root, args.image_root, device, args.limit)
        row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        print("accuracy:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        save_row(out_csv, row)
        del runner
        if cuda:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
