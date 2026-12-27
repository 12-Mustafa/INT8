"""Phase 3 step 1: turn a trained checkpoint into an ONNX file plus INT8 calibration data.

    python export.py --weights runs/mt_uncertainty/best.pt
        -> runs/mt_uncertainty/model.onnx         static 1x3x384x640, opset 17, no NMS
        -> runs/mt_uncertainty/calib.npy      500 preprocessed images, float32 (500,3,384,640)

The 1,500 test_calibration images are split once, deterministically:
every 3rd image (500, same scenario mix as the whole split) is used only to
calibrate INT8, and the other 1,000 are the held-out test set for comparing
FP32 / FP16 / INT8. `calibration_test_split()` is the single source of that split.
"""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch

from bdd_multitask import CLASS_NAMES, DEFAULT_IMAGE_ROOT, ROOT, BDDMultiTask
from model import ExportWrapper, MultiTaskNet


def calibration_test_split(n_items):
    """Indices into test_calibration: (calibration, test)."""
    idx = list(range(n_items))
    return idx[::3], [i for i in idx if i % 3]


def drop_shared_prefix(root, test_idx, exclude):
    """Remove test images whose BDD100K filename prefix (the part before the hyphen) also
    occurs in training ("train") or in training or validation ("trainval"). Images with the
    same prefix are different videos that appear to come from the same recording drive."""
    if exclude in (None, "", "none"):
        return list(test_idx)
    import json
    with open(os.path.join(root, "bdd100k_10k_stratified_split.json")) as f:
        split = json.load(f)
    pre = lambda e: e["filename"].split("-")[0]
    seen = {pre(e) for e in split["train"]}
    if exclude == "trainval":
        seen |= {pre(e) for e in split["val"]}
    items = split["test_calibration"]
    return [i for i in test_idx if pre(items[i]) not in seen]


def load_model(weights, device="cpu"):
    ck = torch.load(weights, map_location=device, weights_only=False)
    model = MultiTaskNet(nc=len(CLASS_NAMES), tasks=ck["tasks"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def export_onnx(model, path, opset=17):
    wrapper = ExportWrapper(model)
    x = torch.randn(1, 3, 384, 640)
    torch.onnx.export(wrapper, x, path, opset_version=opset, dynamo=False,
                      input_names=["images"], output_names=list(model.tasks))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": x.numpy()})
    with torch.no_grad():
        ref = wrapper(x)
    for name, a, b in zip(model.tasks, got, ref):
        print(f"onnx {name}: {a.shape}, max abs diff vs PyTorch {np.abs(a - b.numpy()).max():.2e}")


def dump_calibration(path, root, image_root):
    ds = BDDMultiTask("test_calibration", root, image_root)      # val transforms: letterbox + normalise only
    calib_idx, _ = calibration_test_split(len(ds))
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(calib_idx), 3, 384, 640))
    for k, i in enumerate(calib_idx):
        arr[k] = ds[i]["image"].numpy()
    arr.flush()
    print(f"calibration: {len(calib_idx)} images -> {path} ({os.path.getsize(path) / 2**20:.0f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-calib", action="store_true", help="skip writing calibration data")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.weights))
    model = load_model(args.weights)
    onnx_path = os.path.join(out_dir, "model.onnx")
    export_onnx(model, onnx_path, args.opset)
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path) / 2**20:.1f} MB), outputs {list(model.tasks)}")
    if not args.no_calib:
        dump_calibration(os.path.join(out_dir, "calib.npy"), args.root, args.image_root)


if __name__ == "__main__":
    main()
