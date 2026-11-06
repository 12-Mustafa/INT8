"""Cost of running each model: size, GPU memory, host RAM, latency and power.

Two parts, each model or engine measured in its own fresh process:

  models    (RQ1) the four trained PyTorch models plus "det+lane", the two
            single-task models loaded and run one after the other, which is
            what you would deploy without a shared backbone.
            Columns: parameters, GFLOPs, weights MB (FP32), batch-1 latency,
            peak GPU memory, host RAM.
  engines   (RQ2/RQ3) the TensorRT engines FP32, FP16, INT8 PTQ, INT8 QAT.
            Columns: ONNX and engine size on disk, TensorRT activation memory,
            GPU memory the engine really takes (weights + activations + I/O),
            whole-process GPU memory incl. CUDA context, host RAM, latency,
            sustained FPS, average power and energy per frame.

    python cost_infer.py models     -> runs/cost_models.csv
    python cost_infer.py engines    -> runs/cost_engines.csv
    python cost_infer.py all

Whole-process GPU memory and power need nvidia-ml-py (pip install nvidia-ml-py);
without it those columns stay empty. Keep the laptop on mains power and close
other GPU apps. Engines are reused from trt_eval.py / latency_repeat.py.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from bdd_multitask import ROOT
from cost_train import nvml_used_mb, save_row

RUNS = os.path.join(ROOT, "runs")
MODELS = {
    "det_only": ["det_only"],
    "lane_only": ["lane_only"],
    "det+lane": ["det_only", "lane_only"],
    "mt_uncertainty": ["mt_uncertainty"],
    "mt_equal": ["mt_equal"],
}
ENGINES = {
    "fp32": "mt_equal/model.onnx",
    "fp16": "mt_equal/model_fp16.onnx",
    "int8_ptq": "mt_equal/model_int8_entropy.onnx",
    "int8_qat": "mt_equal_qat/model_int8_qat.onnx",
}


def host_rss_mb():
    import psutil
    mi = psutil.Process().memory_info()
    return mi.rss / 2**20, getattr(mi, "peak_wset", mi.rss) / 2**20      # peak_wset exists on Windows


class Power:
    """Average board power (W) from NVML, sampled every 20 ms while the GPU works."""

    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.nvml, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples, self._stop = [], threading.Event()

    def read(self):
        return self.nvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def _run(self):
        while not self._stop.is_set():
            self.samples.append(self.read())
            time.sleep(0.02)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def sustained(step, seconds, sync):
    """Run step() back to back for `seconds`; return frames per second and avg power (W) if available."""
    try:
        power = Power()
        time.sleep(2)                                        # let the GPU settle to idle
        idle = float(np.mean([power.read() for _ in range(20)]))
    except Exception:
        power, idle = None, None
    for _ in range(50):
        step()
    sync()
    n, t0 = 0, time.perf_counter()
    if power:
        power.__enter__()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            step()
        sync()
        n += 20
    dt = time.perf_counter() - t0
    if power:
        power.__exit__()
    fps = n / dt
    out = {"sustained_fps": round(fps, 1)}
    if power and power.samples:
        w = float(np.mean(power.samples[len(power.samples) // 5:]))    # skip ramp-up
        out.update({"idle_W": round(idle, 1), "avg_W": round(w, 1),
                    "energy_mJ_per_frame": round(1000 * w / fps, 2),
                    "energy_above_idle_mJ": round(1000 * (w - idle) / fps, 2)})
    return out


def measure_model(name, args):
    from export import load_model
    from model import count_params
    from torch.utils.flop_counter import FlopCounterMode
    from trt_eval import measure_latency

    gpu_before = nvml_used_mb()
    device = torch.device("cuda")
    torch.zeros(1, device=device)
    ctx_mb = nvml_used_mb()
    torch.cuda.reset_peak_memory_stats()
    models = [load_model(os.path.join(RUNS, run, "best.pt"), device) for run in MODELS[name]]
    weights_gpu = torch.cuda.memory_allocated() / 2**20
    x = torch.randn(1, 3, 384, 640, device=device)

    with torch.no_grad():
        flops = 0
        for m in models:
            with FlopCounterMode(display=False) as fc:
                m(x)
            flops += fc.get_total_flops()

        class Seq:                                 # det+lane: both models on the same frame
            def __call__(self, images):
                return [m(images) for m in models]

        torch.cuda.reset_peak_memory_stats()
        lat = measure_latency(Seq(), device, iters=args.iters)
        peak_alloc = torch.cuda.max_memory_allocated() / 2**20
        sus = sustained(lambda: Seq()(x), args.seconds, torch.cuda.synchronize)
    used = nvml_used_mb()
    rss, rss_peak = host_rss_mb()
    params = sum(count_params(m) for m in models)
    return {"model": name, "precision": "pytorch_fp32", "gpu": torch.cuda.get_device_name(),
            "params_M": round(params, 3), "GFLOPs": round(flops / 1e9, 2),
            "weights_MB": round(sum(sum(p.numel() * p.element_size() for p in m.state_dict().values())
                                    for m in models) / 2**20, 2),
            "lat_median_ms": round(float(lat["lat_median_ms"]), 3),
            "lat_p99_ms": round(float(lat["lat_p99_ms"]), 3),
            "gpu_weights_MB": round(weights_gpu, 1),
            "gpu_peak_alloc_MB": round(peak_alloc, 1),
            "gpu_process_MB": round(used - gpu_before, 1) if used is not None else "",
            "cuda_context_MB": round(ctx_mb - gpu_before, 1) if ctx_mb is not None else "",
            "host_ram_MB": round(rss, 1), "host_ram_peak_MB": round(rss_peak, 1), **sus}


def measure_engine(name, args):
    from trt_eval import TRTRunner, measure_latency

    onnx_path = os.path.join(RUNS, args.engine_paths[name])
    gpu_before = nvml_used_mb()
    device = torch.device("cuda")
    torch.zeros(1, device=device)
    torch.cuda.synchronize()
    ctx_mb = nvml_used_mb()
    free0 = torch.cuda.mem_get_info()[0]
    runner = TRTRunner(onnx_path)                            # deserialise engine + context + I/O buffers
    runner(torch.randn(*runner.inputs["images"].shape, device=device))
    free1 = torch.cuda.mem_get_info()[0]
    engine = runner.engine
    act = getattr(engine, "device_memory_size_v2", None) or getattr(engine, "device_memory_size", 0)
    lat = measure_latency(runner, device, iters=args.iters)
    stream = runner.stream
    sus = sustained(runner.run_only, args.seconds, stream.synchronize)
    used = nvml_used_mb()
    rss, rss_peak = host_rss_mb()
    engine_path = os.path.splitext(onnx_path)[0] + ".engine"
    return {"engine": name, "file": args.engine_paths[name], "gpu": torch.cuda.get_device_name(),
            "onnx_MB": round(os.path.getsize(onnx_path) / 2**20, 2),
            "engine_MB": round(os.path.getsize(engine_path) / 2**20, 2),
            "trt_activation_MB": round(act / 2**20, 1),
            "gpu_engine_MB": round((free0 - free1) / 2**20, 1),
            "gpu_process_MB": round(used - gpu_before, 1) if used is not None else "",
            "cuda_context_MB": round(ctx_mb - gpu_before, 1) if ctx_mb is not None else "",
            "host_ram_MB": round(rss, 1), "host_ram_peak_MB": round(rss_peak, 1),
            "lat_median_ms": round(float(lat["lat_median_ms"]), 3),
            "lat_p99_ms": round(float(lat["lat_p99_ms"]), 3), **sus}


def run_all(kind, names, args):
    out = os.path.join(RUNS, f"cost_{kind}.csv")
    for name in names:
        print(f"measuring {kind[:-1]} {name} (fresh process)", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), kind, "--one", name,
               "--iters", str(args.iters), "--seconds", str(args.seconds)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        rows = [l[4:] for l in res.stdout.splitlines() if l.startswith("ROW ")]
        if not rows:
            print(res.stdout[-2000:], res.stderr[-3000:])
            print(f"  {name} failed, skipped")
            continue
        row = json.loads(rows[-1])
        save_row(out, row, key="model" if kind == "models" else "engine")
        print("  " + ", ".join(f"{k} {v}" for k, v in row.items() if k not in ("gpu", "file")), flush=True)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["models", "engines", "all"])
    ap.add_argument("--only", nargs="+", help="subset of model / engine names")
    ap.add_argument("--iters", type=int, default=1000, help="timed batch-1 runs for latency")
    ap.add_argument("--seconds", type=float, default=15, help="sustained run for FPS and power")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.engine_paths = ENGINES

    if args.one:
        fn = measure_model if args.part == "models" else measure_engine
        print("ROW " + json.dumps(fn(args.one, args)), flush=True)
        return
    if not torch.cuda.is_available():
        raise SystemExit("needs the NVIDIA GPU")
    if args.part in ("models", "all"):
        run_all("models", [n for n in MODELS if not args.only or n in args.only], args)
    if args.part in ("engines", "all"):
        run_all("engines", [n for n in ENGINES if not args.only or n in args.only], args)


if __name__ == "__main__":
    main()
