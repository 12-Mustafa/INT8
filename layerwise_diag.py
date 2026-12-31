"""Layer-wise diagnosis of the INT8 PTQ error (Section 5.2.2 of the thesis).

Runs the FP32 ONNX model and the INT8 Q/DQ ONNX model side by side in ONNX Runtime
(CPU) on real test images and, for every convolution in graph order, reports:

    out_rel_err     ||y_int8 - y_fp32|| / ||y_fp32||   error of the conv output so far
                    (includes all error carried in from earlier layers)
    act_qerr        ||x - DQ(Q(x))|| / ||x||           rounding error of quantising the
                    conv input x with the scale the INT8 model uses (fresh error only)
    w_qerr          ||W - DQ(Q(W))|| / ||W||           per-output-channel INT8 weight error
    bias_to_out     ||b|| / ||y||   (b broadcast over H x W)  size of the bias against the output
    wx_to_out       ||W*x|| / ||y||                     size of the convolution product against
                                                       the output; values well above 1 mean that
                                                       W*x and b largely cancel

Values are averaged over the images. A summary per backbone stage follows.

    python layerwise_diag.py --fp32 runs/mt_equal/model.onnx \
        --int8 runs/mt_equal/model_int8_entropy.onnx --images 100
        -> runs/mt_equal/layerwise_diag.csv

Needs: onnx, onnxruntime (CPU is enough; the default 100 images take a few minutes).
"""
import argparse
import csv
import os
import re

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from bdd_multitask import DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from export import calibration_test_split


def init_map(model):
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def const_value(model, inits, name):
    """Value of an initializer or Constant node output (also through Identity nodes), else None."""
    for _ in range(4):
        if name in inits:
            return inits[name]
        n = next((n for n in model.graph.node if name in n.output), None)
        if n is None:
            return None
        if n.op_type == "Constant":
            return numpy_helper.to_array(n.attribute[0].t)
        if n.op_type != "Identity":
            return None
        name = n.input[0]
    return None


def producer_map(model):
    return {o: n for n in model.graph.node for o in n.output}


def strip_qdq(model, prod, name, inits):
    """Follow DequantizeLinear <- QuantizeLinear (and Cast) back to the float tensor.
    Returns (float_tensor_name, scale, zero_point, axis) of the last Q/DQ pair, or (name, None, None, None)."""
    scale = zp = axis = None
    seen = 0
    while name in prod and seen < 6:
        n = prod[name]
        seen += 1
        if n.op_type == "DequantizeLinear":
            scale = const_value(model, inits, n.input[1])
            zp = const_value(model, inits, n.input[2]) if len(n.input) > 2 and n.input[2] else 0
            axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
            name = n.input[0]
        elif n.op_type == "QuantizeLinear":
            name = n.input[0]
        elif n.op_type == "Cast":
            name = n.input[0]
        else:
            break
    return name, scale, zp, axis


def fake_quant(x, scale, zp, axis, lo=-128, hi=127):
    scale = np.asarray(scale, dtype=np.float32)
    zp = np.asarray(zp, dtype=np.float32)
    if scale.ndim == 1 and scale.size > 1:
        shape = [1] * x.ndim
        shape[axis] = -1
        scale, zp = scale.reshape(shape), zp.reshape(shape)
    return (np.clip(np.round(x / scale) + zp, lo, hi) - zp) * scale


def rel(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-12))


def with_outputs(model, names):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    for n in names:
        if n not in have:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    return m


def stage_of(name):
    m = re.search(r"(stem|stages[._]\d|neck|det|lane)", name)
    return m.group(1) if m else "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--ort-fuse", action="store_true",
                    help="let ONNX Runtime fuse Q/DQ into its INT8 CPU kernels (old behaviour; can saturate)")
    ap.add_argument("--images", type=int, default=100, help="number of test images (taken evenly from the 1,000)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    f32 = onnx.load(args.fp32)
    i8 = onnx.load(args.int8)
    f32_inits, i8_inits = init_map(f32), init_map(i8)
    i8_prod = producer_map(i8)

    # match convolutions by node name; the Q/DQ export keeps the PyTorch-derived names
    i8_convs = {n.name: n for n in i8.graph.node if n.op_type == "Conv"}
    rows = []
    for n in f32.graph.node:
        if n.op_type != "Conv" or n.name not in i8_convs:
            continue
        q = i8_convs[n.name]
        W = const_value(f32, f32_inits, n.input[1])
        b = const_value(f32, f32_inits, n.input[2]) if len(n.input) > 2 and n.input[2] else None
        if W is None:
            continue
        x_name, x_scale, x_zp, x_axis = strip_qdq(i8, i8_prod, q.input[0], i8_inits)
        _, w_scale, w_zp, w_axis = strip_qdq(i8, i8_prod, q.input[1], i8_inits)
        rows.append({"conv": n.name, "x32": n.input[0], "y32": n.output[0], "y8": q.output[0],
                     "x_scale": x_scale, "x_zp": x_zp, "x_axis": x_axis,
                     "w_qerr": rel(fake_quant(W, w_scale, w_zp, w_axis), W) if w_scale is not None else float("nan"),
                     "W": W, "b": b})
    if not rows:
        raise SystemExit("no convolutions matched by name between the two graphs")
    print(f"{len(rows)} convolutions matched")

    s32 = ort.InferenceSession(with_outputs(f32, sorted({r["x32"] for r in rows} | {r["y32"] for r in rows})).SerializeToString(),
                               providers=["CPUExecutionProvider"])
    # Graph optimisations off: ORT then runs every QuantizeLinear/DequantizeLinear pair as written
    # and the convolutions in FP32 on the dequantised values, i.e. an exact simulation of the INT8
    # rounding. With optimisations on, ORT CPU fuses Q/DQ into its own INT8 kernels, which on x86
    # can saturate for signed-int8 activations and add errors that TensorRT does not have.
    so8 = ort.SessionOptions()
    if not args.ort_fuse:
        so8.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s8 = ort.InferenceSession(with_outputs(i8, sorted({r["y8"] for r in rows})).SerializeToString(),
                              so8, providers=["CPUExecutionProvider"])
    in32, in8 = s32.get_inputs()[0].name, s8.get_inputs()[0].name
    out32 = [o.name for o in s32.get_outputs()]
    out8 = [o.name for o in s8.get_outputs()]

    ds = BDDMultiTask("test_calibration", args.root, args.image_root)
    _, test_idx = calibration_test_split(len(ds))
    step = max(1, len(test_idx) // args.images)
    use = test_idx[::step][:args.images]

    acc = {k: np.zeros(len(rows)) for k in ("out_rel_err", "act_qerr", "bias_to_out", "wx_to_out")}
    for k, i in enumerate(use):
        x = collate_fn([ds[i]])["images"].numpy().astype(np.float32)
        r32 = dict(zip(out32, s32.run(None, {in32: x})))
        r8 = dict(zip(out8, s8.run(None, {in8: x})))
        for j, r in enumerate(rows):
            y32 = r32[r["y32"]].astype(np.float32)
            y8 = r8[r["y8"]].astype(np.float32)
            acc["out_rel_err"][j] += rel(y8, y32)
            if r["x_scale"] is not None:
                xin = r32[r["x32"]].astype(np.float32)
                acc["act_qerr"][j] += rel(fake_quant(xin, r["x_scale"], r["x_zp"], r["x_axis"]), xin)
            else:
                acc["act_qerr"][j] = np.nan
            ynorm = max(np.linalg.norm(y32.ravel()), 1e-12)
            if r["b"] is not None:
                bb = np.broadcast_to(r["b"].reshape(1, -1, 1, 1), y32.shape)
                acc["bias_to_out"][j] += np.linalg.norm(bb.ravel()) / ynorm
                acc["wx_to_out"][j] += np.linalg.norm((y32 - bb).ravel()) / ynorm
            else:
                acc["bias_to_out"][j] = acc["wx_to_out"][j] = np.nan
        if k % 20 == 0:
            print(f"  image {k}/{len(use)}", flush=True)

    out_csv = args.out or os.path.join(os.path.dirname(os.path.abspath(args.int8)), "layerwise_diag.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "conv", "stage", "out_rel_err", "act_qerr", "w_qerr", "bias_to_out", "wx_to_out"])
        for j, r in enumerate(rows):
            vals = [acc[k][j] / len(use) for k in ("out_rel_err", "act_qerr")]
            w.writerow([j, r["conv"], stage_of(r["conv"]), *[round(v, 4) for v in vals], round(r["w_qerr"], 4),
                        *[round(acc[k][j] / len(use), 3) for k in ("bias_to_out", "wx_to_out")]])
    print(f"wrote {out_csv} ({len(use)} images)")

    print(f"\n{'idx':>3} {'out err':>8} {'act q':>6} {'w q':>6} {'b/y':>6} {'Wx/y':>6}  conv (first 25)")
    for j, r in enumerate(rows[:25]):
        print(f"{j:3d} {acc['out_rel_err'][j] / len(use):8.3f} {acc['act_qerr'][j] / len(use):6.3f} {r['w_qerr']:6.3f} "
              f"{acc['bias_to_out'][j] / len(use):6.2f} {acc['wx_to_out'][j] / len(use):6.2f}  {r['conv']}")
    print("\nper stage (mean over its convolutions): out err, act q, w q, b/y")
    for st in dict.fromkeys(stage_of(r["conv"]) for r in rows):
        js = [j for j, r in enumerate(rows) if stage_of(r["conv"]) == st]
        m = lambda k: np.nanmean([acc[k][j] / len(use) for j in js])
        print(f"  {st:10} {m('out_rel_err'):.3f}  {m('act_qerr'):.3f}  {np.nanmean([rows[j]['w_qerr'] for j in js]):.3f}  "
              f"{m('bias_to_out'):.2f}")


if __name__ == "__main__":
    main()
