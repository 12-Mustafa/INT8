"""Credibility check 3: latency repeated within and across sessions.

Times all engines in interleaved rounds (FP32, FP16, PTQ, QAT, FP32, FP16, ...),
so slow drifts in GPU clock or temperature hit every engine equally, and
appends every round to runs/latency_sessions.csv tagged with a session id.
Run it once per session (e.g. on three different days or after a reboot);
the summary then reports, per engine, the median over all rounds and the
spread between sessions.

    python latency_repeat.py                 # 5 rounds x 1,000 timed runs per engine
    python latency_repeat.py --summary-only  # just print the summary of earlier sessions

Keep the laptop on mains power and close other GPU apps; engines are reused.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from trt_eval import TRTRunner, measure_latency

DEFAULT_ENGINES = [
    "fp32=runs/mt_equal/model.onnx",
    "fp16=runs/mt_equal/model_fp16.onnx",
    "int8_ptq=runs/mt_equal/model_int8_entropy.onnx",
    "int8_qat=runs/mt_equal_qat/model_int8_qat.onnx",
]


def summarize(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    sessions = list(dict.fromkeys(r["session"] for r in rows))
    print(f"\n{len(sessions)} session(s) in {csv_path}")
    print(f"{'engine':10} {'median ms':>9} {'session medians (ms)':>40} {'spread':>8}")
    for e in engines:
        per_session = [float(np.median([float(r["median_ms"]) for r in rows if r["engine"] == e and r["session"] == s]))
                       for s in sessions if any(r["engine"] == e and r["session"] == s for r in rows)]
        allm = [float(r["median_ms"]) for r in rows if r["engine"] == e]
        spread = max(per_session) - min(per_session) if len(per_session) > 1 else 0.0
        print(f"{e:10} {np.median(allm):9.2f} {', '.join(f'{v:.2f}' for v in per_session):>40} {spread:8.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="*", default=DEFAULT_ENGINES, help="name=onnx path pairs")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", default="runs/latency_sessions.csv")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if not args.summary_only:
        if not torch.cuda.is_available():
            raise SystemExit("TensorRT needs an NVIDIA GPU")
        device = torch.device("cuda")
        session = time.strftime("%Y-%m-%d_%H%M")
        runners = {}
        for spec in args.engines:
            name, path = spec.split("=", 1)
            runners[name] = TRTRunner(path)
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["session", "round", "engine", "gpu", "median_ms", "mean_ms",
                                              "p99_ms"])
            if new:
                w.writeheader()
            for rnd in range(args.rounds):
                for name, runner in runners.items():
                    lat = measure_latency(runner, device, iters=args.iters)
                    w.writerow({"session": session, "round": rnd, "engine": name,
                                "gpu": torch.cuda.get_device_name(),
                                "median_ms": round(float(lat["lat_median_ms"]), 3),
                                "mean_ms": round(float(lat["lat_mean_ms"]), 3),
                                "p99_ms": round(float(lat["lat_p99_ms"]), 3)})
                    f.flush()
                    print(f"round {rnd} {name:10} median {lat['lat_median_ms']:.2f} ms", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
