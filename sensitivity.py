"""Phase 3 step 4: which parts of the network lose accuracy under INT8?

For each variant below, quantize.py re-calibrates the model with one group of
layers left in FP16, trt_eval.py builds the engine, times it and scores it on
the 1,000 test images, and the row goes into quant_results.csv as int8_<tag>.
The group whose exclusion recovers the most accuracy for the least latency is
the one to keep in FP16 in the final mixed-precision model.

    python sensitivity.py --onnx runs/mt_equal/model.onnx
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

# tag: (calibration method, node-name regexes kept in FP16)
VARIANTS = {
    "max":              ("max", None),
    "lane_fp16":        ("entropy", [r"/model/lane/.*"]),
    "det_fp16":         ("entropy", [r"/model/det/.*"]),
    "heads_fp16":       ("entropy", [r"/model/lane/.*", r"/model/det/.*"]),
    "det_out_fp16":     ("entropy", [r"/model/det/(dfl|box\.\d/box\.\d\.2|cls\.\d/cls\.\d\.2)/.*"]),
    "neck_fp16":        ("entropy", [r"/model/neck/.*"]),
    "transformer_fp16": ("entropy", [r".*/transformer/.*"]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="FP32 model.onnx from export.py")
    ap.add_argument("--only", nargs="*", choices=list(VARIANTS), help="run just these variants")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test images (0 = all 1,000)")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    out_csv = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), "quant_results.csv")
    cuda = torch.cuda.is_available() and args.backend == "trt"
    device = torch.device("cuda" if cuda else "cpu")

    for tag in args.only or VARIANTS:
        method, exclude = VARIANTS[tag]
        print(f"\n=== {tag}: {method} calibration, FP16 kept for {exclude or 'nothing'}")
        q_path = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), f"model_int8_{method}_{tag}.onnx")
        if not os.path.exists(q_path):
            q_path = quantize_int8(args.onnx, method=method, exclude_nodes=exclude, tag=tag)

        runner = TRTRunner(q_path) if args.backend == "trt" else ORTRunner(q_path)
        row = {"name": f"int8_{tag}" + ("_ort" if args.backend == "ort" else ""), "file": os.path.basename(q_path),
               "gpu": torch.cuda.get_device_name() if cuda else "cpu", "fp16_layers": " ".join(exclude or [])}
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
