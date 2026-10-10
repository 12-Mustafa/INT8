"""Phase 3 step 2: make the FP16 and INT8 versions of the exported ONNX model.

    --mode fp16: ModelOpt AutoCast converts the graph to FP16, keeping any node whose
                 values would overflow FP16 in FP32 (inputs/outputs stay FP32).
    --mode int8: post-training quantization, described below.

Uses NVIDIA ModelOpt to calibrate on calib.npy (from export.py) and insert
Quantize/DequantizeLinear (Q/DQ) nodes. TensorRT then builds the INT8 engine
directly from those Q/DQ nodes (explicit quantization), which is NVIDIA's
current recommended path; the older implicit-calibrator API is deprecated.

Only compute-heavy ops (Conv, MatMul, ...) get Q/DQ nodes. Softmax,
LayerNormalization and the SiLU activations stay un-quantized and run in FP16
when trt_eval.py builds with --precision int8, matching the plan's mixed
INT8/FP16 design.

    python quantize.py --onnx runs/mt_uncertainty/model.onnx --mode fp16
        -> runs/mt_uncertainty/model_fp16.onnx
    python quantize.py --onnx runs/mt_uncertainty/model.onnx
        -> runs/mt_uncertainty/model_int8_entropy.onnx

    # keep layers in FP16 by node-name regex (for the sensitivity study)
    python quantize.py --onnx ... --exclude-nodes "/model/det/.*" --tag det_fp16

Requires: pip install "nvidia-modelopt[onnx]"
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--mode", default="int8", choices=["int8", "fp16"])
    ap.add_argument("--calib", default=None, help="default: calib.npy next to the ONNX file")
    ap.add_argument("--method", default="entropy", choices=["entropy", "max"],
                    help="calibration method: entropy (KL divergence, TensorRT's classic default) or max (min/max)")
    ap.add_argument("--exclude-nodes", nargs="*", default=None, help="node-name regexes to leave un-quantized")
    ap.add_argument("--tag", default=None, help="extra suffix for the output file name")
    ap.add_argument("--calib-device", default="cpu", choices=["cpu", "cuda"],
                    help="where ONNX Runtime runs calibration (cuda needs onnxruntime-gpu)")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.onnx))
    if args.mode == "fp16":
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
        model = convert_to_mixed_precision(onnx_path=args.onnx, low_precision_type="fp16", keep_io_types=True)
        out_path = os.path.join(out_dir, "model_fp16.onnx")
        onnx.save(model, out_path)
        print(f"wrote {out_path}")
        return

    quantize_int8(args.onnx, args.calib, args.method, args.exclude_nodes, args.tag, args.calib_device)


def quantize_int8(onnx_path, calib_path=None, method="entropy", exclude_nodes=None, tag=None, calib_device="cpu"):
    """Write model_int8_<method>[_<tag>].onnx next to onnx_path and return its path."""
    import collections

    import onnx
    from modelopt.onnx.quantization import quantize

    out_dir = os.path.dirname(os.path.abspath(onnx_path))
    calib_path = calib_path or os.path.join(out_dir, "calib.npy")
    calib = np.load(calib_path, mmap_mode="r")
    name = f"model_int8_{method}" + (f"_{tag}" if tag else "") + ".onnx"
    out_path = os.path.join(out_dir, name)
    print(f"calibrating on {calib.shape[0]} images from {calib_path} with '{method}'"
          + (f", excluding {exclude_nodes}" if exclude_nodes else ""))

    quantize(
        onnx_path=onnx_path,
        quantize_mode="int8",
        calibration_data={"images": np.ascontiguousarray(calib)},
        calibration_method=method,
        calibration_eps=["cuda:0", "cpu"] if calib_device == "cuda" else ["cpu"],
        nodes_to_exclude=exclude_nodes,
        high_precision_dtype="fp16",
        output_path=out_path,
        log_level="WARNING",
    )

    ops = collections.Counter(n.op_type for n in onnx.load(out_path).graph.node)
    print(f"wrote {out_path}: {ops.get('QuantizeLinear', 0)} QuantizeLinear / "
          f"{ops.get('DequantizeLinear', 0)} DequantizeLinear nodes")
    return out_path

if __name__ == "__main__":
    main()
