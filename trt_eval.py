"""Phase 3 step 3: build TensorRT engines, measure latency, score accuracy.

Every precision is scored on the same 1,000 held-out test images (export.py's
calibration_test_split) and appended as one row to quant_results.csv next to the model.

    # PyTorch FP32 reference (accuracy + latency of the un-optimised model)
    python trt_eval.py --torch runs/mt_uncertainty/best.pt

    # TensorRT engines from the ONNX files made by export.py / quantize.py
    python trt_eval.py --onnx runs/mt_uncertainty/model.onnx              # FP32
    python trt_eval.py --onnx runs/mt_uncertainty/model_fp16.onnx         # FP16
    python trt_eval.py --onnx runs/mt_uncertainty/model_int8_entropy_mixed.onnx # INT8 (+FP16)

    # ONNX Runtime on CPU, to check an ONNX file without TensorRT
    python trt_eval.py --onnx ... --backend ort

Engines are built "strongly typed": TensorRT keeps exactly the precision written
in the ONNX graph (FP32, FP16, or INT8 Q/DQ with FP16 elsewhere), so what is
measured is what quantize.py produced. Latency is batch 1, measured with CUDA
events after warm-up; for stable numbers close other GPU apps and keep the
laptop on mains power.

Requires TensorRT for --backend trt:  pip install tensorrt-cu12
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask, collate_fn
from export import calibration_test_split, load_model, drop_shared_prefix
from metrics import DetMetric, LaneMetric, nms


class TRTRunner:
    def __init__(self, onnx_path, engine_path=None, workspace_gb=2, detailed=False):
        """detailed=True builds a separate *_profile.engine that keeps per-layer details for trt_profile.py."""
        import tensorrt as trt
        self.trt = trt
        self.detailed = detailed
        logger = trt.Logger(trt.Logger.WARNING)
        engine_path = engine_path or os.path.splitext(onnx_path)[0] + ("_profile" if detailed else "") + ".engine"
        if not os.path.exists(engine_path) or os.path.getmtime(engine_path) < os.path.getmtime(onnx_path):
            self._build(onnx_path, engine_path, logger, workspace_gb)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.engine_mb = os.path.getsize(engine_path) / 2**20
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int8: torch.int8,
                  trt.int32: torch.int32, trt.bool: torch.bool}
        self.inputs, self.outputs = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            t = torch.empty(tuple(self.engine.get_tensor_shape(name)),
                            dtype=dtypes[self.engine.get_tensor_dtype(name)], device="cuda")
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs)[name] = t
            self.context.set_tensor_address(name, t.data_ptr())
        self.tasks = [t for t in ("det", "lane") if t in self.outputs]

    def _build(self, onnx_path, engine_path, logger, workspace_gb):
        trt = self.trt
        print(f"building TensorRT engine from {onnx_path} (takes a few minutes the first time)")
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(onnx_path):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
        if self.detailed:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        t0 = time.time()
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT engine build failed (see log above)")
        with open(engine_path, "wb") as f:
            f.write(serialized)
        print(f"built {engine_path} in {time.time() - t0:.0f} s")

    def __call__(self, images):
        self.inputs["images"].copy_(images)
        torch.cuda.current_stream().synchronize()
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return {k: v.float() for k, v in self.outputs.items()}

    def run_only(self):
        """Inference without copies, for timing."""
        self.context.execute_async_v3(self.stream.cuda_stream)


class ORTRunner:
    def __init__(self, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        # Run Q/DQ as written (exact INT8 simulation); ORT's fused INT8 CPU kernels can saturate.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.tasks = [o.name for o in self.sess.get_outputs()]

    def __call__(self, images):
        out = self.sess.run(None, {"images": images.cpu().numpy().astype(np.float32)})
        return {k: torch.from_numpy(v).float() for k, v in zip(self.tasks, out)}


class TorchRunner:
    def __init__(self, weights, device):
        self.model = load_model(weights, device)
        self.tasks, self.device = list(self.model.tasks), device

    @torch.no_grad()
    def __call__(self, images):
        return {k: v.float() for k, v in self.model(images.to(self.device)).items()}


def measure_latency(runner, device, warmup=50, iters=500):
    """Per-frame latency in ms (batch 1) using CUDA events."""
    is_trt = isinstance(runner, TRTRunner)
    shape = runner.inputs["images"].shape if is_trt else (1, 3, 384, 640)   # engine's own input size
    x = torch.randn(*shape, device=device)
    if is_trt:
        runner.inputs["images"].copy_(x)
        torch.cuda.synchronize()
        stream = torch.cuda.ExternalStream(runner.stream.cuda_stream)
    else:
        stream = torch.cuda.current_stream()
    step = runner.run_only if is_trt else (lambda: runner(x))
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        step()
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end))
    t = np.array(times)
    return {"lat_mean_ms": t.mean(), "lat_median_ms": np.median(t), "lat_p99_ms": np.percentile(t, 99),
            "fps": 1000.0 / t.mean()}


def evaluate(runner, root, image_root, device, limit=0, exclude_shared="none"):
    ds = BDDMultiTask("test_calibration", root, image_root)
    _, test_idx = calibration_test_split(len(ds))
    test_idx = drop_shared_prefix(root, test_idx, exclude_shared)
    if limit:
        test_idx = test_idx[:limit]
    det_m, lane_m = DetMetric(len(CLASS_NAMES), CLASS_NAMES), LaneMetric()
    for k, i in enumerate(test_idx):
        batch = collate_fn([ds[i]])
        out = runner(batch["images"].to(device))
        if "det" in out:
            det_m.update(nms(out["det"].to(device)), batch["targets"].to(device))
        if "lane" in out:
            lane_m.update(out["lane"].to(device), batch["masks"].to(device))
        if k % 200 == 0:
            print(f"  scored {k}/{len(test_idx)}", flush=True)
    res = {"test_images": len(test_idx)}
    if runner.tasks and "det" in runner.tasks:
        res.update(det_m.compute())
    if "lane" in runner.tasks:
        res.update(lane_m.compute())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", help="ONNX model to build and evaluate")
    src.add_argument("--torch", help="PyTorch checkpoint (best.pt) to evaluate as the FP32 reference")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"], help="for --onnx")
    ap.add_argument("--name", default=None, help="row label in quant_results.csv (default: file name)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--iters", type=int, default=500, help="timed iterations")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test images (0 = all 1,000)")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--exclude-shared-prefix", default="none", choices=["none", "train", "trainval"],
                    help="drop test images whose filename prefix (recording drive) also occurs in train / train+val")
    args = ap.parse_args()

    path = args.onnx or args.torch
    name = args.name or os.path.splitext(os.path.basename(path))[0] + ("" if args.onnx else "_pytorch")
    if args.onnx and args.backend == "ort":
        name += "_ort"
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

    if args.torch:
        runner = TorchRunner(args.torch, device)
    elif args.backend == "trt":
        if not cuda:
            raise SystemExit("TensorRT needs an NVIDIA GPU")
        runner = TRTRunner(args.onnx)
    else:
        runner = ORTRunner(args.onnx)
        device = torch.device("cpu")

    row = {"name": name, "file": os.path.basename(path), "gpu": torch.cuda.get_device_name() if cuda else "cpu"}
    if isinstance(runner, TRTRunner):
        row["engine_mb"] = round(runner.engine_mb, 2)
    if cuda and device.type == "cuda":
        lat = measure_latency(runner, device, iters=args.iters)
        row.update({k: round(float(v), 3) for k, v in lat.items()})
        print(f"latency: mean {lat['lat_mean_ms']:.2f} ms, median {lat['lat_median_ms']:.2f} ms, "
              f"p99 {lat['lat_p99_ms']:.2f} ms ({lat['fps']:.0f} FPS)")
    if not args.skip_accuracy:
        res = evaluate(runner, args.root, args.image_root, device, args.limit, args.exclude_shared_prefix)
        row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        print("accuracy:", {k: v for k, v in res.items()})

    save_row(os.path.join(os.path.dirname(os.path.abspath(path)), "quant_results.csv"), row)


def save_row(out_csv, row):
    """Add one result row to the CSV; a row with the same name is replaced."""
    rows = []
    if os.path.exists(out_csv):
        with open(out_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != row["name"]]
    rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"saved row '{row['name']}' to {out_csv}")

if __name__ == "__main__":
    main()
