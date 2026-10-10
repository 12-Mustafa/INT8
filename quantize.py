"""Phase 3 step 2: make the FP16 and INT8 versions of the exported ONNX model.

    --mode fp16: ModelOpt AutoCast converts the graph to FP16, keeping any node whose
                 values would overflow FP16 in FP32 (inputs/outputs stay FP32).
    --mode int8: post-training quantization, described below.

Uses NVIDIA ModelOpt to calibrate on calib.npy (from export.py) and insert
Quantize/DequantizeLinear (Q/DQ) nodes. TensorRT then builds the INT8 engine
directly from those Q/DQ nodes (explicit quantization), which is NVIDIA's
current recommended path; the older implicit-calibrator API is deprecated.

--preset mixed (default) is the plan's mixed INT8/FP16 design: only Conv and
MatMul/Gemm (the convolutions and the transformer FFN/projection layers) get
Q/DQ nodes, and these precision-sensitive layers stay in FP16 as well:

    attn_matmul  Q.K^T and softmax.V inside every MobileViT attention block
    stem         the first conv, which sees raw normalised pixels
    det_out      the last 1x1 conv of each box/cls branch and the DFL conv,
                 which reads softmax probabilities to decode box edges
    lane_out     the lane prediction conv and the lane upsampling Resizes

Everything not quantized (Softmax, LayerNormalization, SiLU, ...) runs in FP16.
--preset full is ModelOpt's default op set, which also puts Q/DQ on
LayerNormalization, residual Add, Resize and Concat inputs; keep it only as the
"naive INT8" row of the comparison. --fp16-groups picks a subset of the groups
above, for the sensitivity study.

    python quantize.py --onnx runs/mt_uncertainty/model.onnx --mode fp16
        -> runs/mt_uncertainty/model_fp16.onnx
    python quantize.py --onnx runs/mt_uncertainty/model.onnx
        -> runs/mt_uncertainty/model_int8_entropy_mixed.onnx
    python quantize.py --onnx runs/mt_uncertainty/model.onnx --preset full
        -> runs/mt_uncertainty/model_int8_entropy.onnx

    # mixed preset, but only the det_out group kept in FP16
    python quantize.py --onnx ... --fp16-groups det_out --tag detout

    # keep layers in FP16 by node-name regex (for the sensitivity study)
    python quantize.py --onnx ... --exclude-nodes "/model/det/.*" --tag det_fp16

Requires: pip install "nvidia-modelopt[onnx]"
"""
import argparse
import os
import re

import numpy as np

QUANT_OPS = ["Conv", "MatMul", "Gemm"]

# node-name regexes (names come from the PyTorch module paths in model.py / timm)
FP16_GROUPS = {
    "attn_matmul": [r"/attn/MatMul(_\d+)?$"],
    "stem": [r"/backbone/stem/"],
    "det_out": [r"/det/(box|cls)\.\d/(box|cls)\.\d\.2/", r"/det/dfl/"],
    "lane_out": [r"/lane/pred/", r"/lane/Resize"],
}


def fp16_nodes(onnx_path, groups):
    """Names of the nodes matched by the chosen FP16_GROUPS, printed per group."""
    import onnx
    names = [n.name for n in onnx.load(onnx_path, load_external_data=False).graph.node]
    out = []
    for g in groups:
        hits = [n for n in names if any(re.search(p, n) for p in FP16_GROUPS[g])]
        if not hits:
            raise SystemExit(f"--fp16-groups {g}: no node matched {FP16_GROUPS[g]}; were node names changed?")
        print(f"  keep in FP16, {g}: {len(hits)} nodes")
        out += hits
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--mode", default="int8", choices=["int8", "fp16"])
    ap.add_argument("--calib", default=None, help="default: calib.npy next to the ONNX file")
    ap.add_argument("--method", default="entropy", choices=["entropy", "max"],
                    help="calibration method: entropy (KL divergence, TensorRT's classic default) or max (min/max)")
    ap.add_argument("--preset", default="mixed", choices=["mixed", "full"],
                    help="mixed: INT8 Conv/MatMul with sensitive layers in FP16; full: ModelOpt default op set")
    ap.add_argument("--fp16-groups", nargs="*", default=None, choices=sorted(FP16_GROUPS),
                    help="with --preset mixed: groups kept in FP16 (default: all)")
    ap.add_argument("--exclude-nodes", nargs="*", default=None, help="extra node-name regexes to leave un-quantized")
    ap.add_argument("--tag", default=None, help="extra suffix for the output file name")
    ap.add_argument("--calib-device", default="cpu", choices=["cpu", "cuda"],
                    help="where ONNX Runtime runs calibration (cuda needs onnxruntime-gpu)")
    args = ap.parse_args()

    if args.mode == "fp16":
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
        model = convert_to_mixed_precision(onnx_path=args.onnx, low_precision_type="fp16", keep_io_types=True)
        out_path = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), "model_fp16.onnx")
        onnx.save(model, out_path)
        print(f"wrote {out_path}")
        return

    quantize_int8(args.onnx, args.calib, args.method, args.exclude_nodes, args.tag, args.calib_device,
                  args.preset, args.fp16_groups)


def quantize_int8(onnx_path, calib_path=None, method="entropy", exclude_nodes=None, tag=None, calib_device="cpu",
                  preset="full", fp16_groups=None):
    """Write model_int8_<method>[_mixed][_<tag>].onnx next to onnx_path and return its path.

    preset "full" (ModelOpt's default op set) keeps the original file name, so
    results from before the mixed preset existed still line up."""
    import collections

    import onnx
    from modelopt.onnx.quantization import quantize

    out_dir = os.path.dirname(os.path.abspath(onnx_path))
    calib_path = calib_path or os.path.join(out_dir, "calib.npy")
    calib = np.load(calib_path, mmap_mode="r")
    name = f"model_int8_{method}" + ("_mixed" if preset == "mixed" else "") + (f"_{tag}" if tag else "") + ".onnx"
    out_path = os.path.join(out_dir, name)
    print(f"calibrating on {calib.shape[0]} images from {calib_path} with '{method}', preset '{preset}'"
          + (f", excluding {exclude_nodes}" if exclude_nodes else ""))

    exclude = list(exclude_nodes or [])
    op_types = None
    if preset == "mixed":
        op_types = QUANT_OPS
        groups = sorted(FP16_GROUPS) if fp16_groups is None else fp16_groups
        exclude += [re.escape(n) for n in fp16_nodes(onnx_path, groups)]

    quantize(
        onnx_path=onnx_path,
        quantize_mode="int8",
        calibration_data={"images": np.ascontiguousarray(calib)},
        calibration_method=method,
        calibration_eps=["cuda:0", "cpu"] if calib_device == "cuda" else ["cpu"],
        op_types_to_quantize=op_types,
        nodes_to_exclude=exclude or None,
        high_precision_dtype="fp16",
        output_path=out_path,
        log_level="WARNING",
    )

    graph = onnx.load(out_path).graph
    ops = collections.Counter(n.op_type for n in graph.node)
    dq_out = {o for n in graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    int8_ops = collections.Counter(n.op_type for n in graph.node
                                   if n.op_type not in ("QuantizeLinear", "DequantizeLinear")
                                   and any(i in dq_out for i in n.input))
    print(f"wrote {out_path}: {ops.get('QuantizeLinear', 0)} QuantizeLinear / "
          f"{ops.get('DequantizeLinear', 0)} DequantizeLinear nodes")
    print("ops reading INT8 (Q/DQ) inputs:", dict(int8_ops))
    return out_path


if __name__ == "__main__":
    main()
