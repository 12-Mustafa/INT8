# MobileDrive-INT8

Master's thesis: INT8 post-training quantization of a MobileViT multi-task model
(vehicle/pedestrian detection + lane segmentation) for the Jetson Orin Nano.
Targets: under 33 ms per frame and at least 90% of FP32 accuracy.

## Data pipeline

| Step | Script | Output |
|---|---|---|
| 10k stratified split (7000 / 1500 / 1500) | `build_stratified_subset.py` | `bdd100k_10k_stratified_split.json` |
| Lane masks from BDD100K polylines | `build_lane_masks.py` | `bdd100k/lane_masks/*.png` (not in git) |
| Box labels for the 10k images | `prepare_det_labels.py` | `bdd100k/det_labels_10k.json` |
| Joint DataLoader (boxes + masks) | `bdd_multitask.py` | batches for training |
| Kaggle upload folder (10k images + masks + labels) | `build_kaggle_dataset.py` | `kaggle_dataset/` (not in git) |

Detection classes: `0 vehicle` (car, truck, bus, train), `1 pedestrian` (person, rider).
Lane masks: all BDD100K lane categories as one class, 8 px at 1280x720.

## Model

`model.py` builds `MultiTaskNet`: MobileViT-XS backbone (timm, ImageNet-pretrained),
a PAN neck with a YOLOv8-style anchor-free head for detection, and a SegFormer-style
MLP decoder for lanes. `tasks=("det",)` or `tasks=("lane",)` gives the single-task
baselines. At 640x384: 2.87 M parameters, 12.9 GFLOPs (PyTorch FlopCounterMode; the older 9.6 from thop missed the attention matrix products). Eval mode returns detections
as (B, 6, 5040) without NMS, so the ONNX graph stays static.

```
python model.py --onnx model.onnx   # prints shapes/sizes, exports and checks ONNX
```

## Training

`train.py` trains the multi-task model or a single-task baseline (`--tasks det` /
`--tasks lane`) with AMP, gradient accumulation, EMA weights and resume. Losses are in
`losses.py` (YOLOv8 det loss, BCE + Dice lane loss, Kendall uncertainty weighting) and
validation metrics in `metrics.py` (mAP50 / mAP50-95, lane IoU / F1).

```
python train.py --name mt_uncertainty                 # local GPU, batch 8 x 2 accumulation
python train.py --name mt_uncertainty --resume        # continue after an interruption
python train.py --tasks det --name det_only --root /kaggle/input/bdd100k-10k-multitask \
    --image-root /kaggle/input/bdd100k-10k-multitask/images --out /kaggle/working/runs
```

## Quantization (Phase 3)

| Step | Script | Output |
|---|---|---|
| ONNX export + calibration images | `export.py --weights runs/<run>/best.pt` | `model.onnx`, `calib.npy` |
| FP16 graph | `quantize.py --onnx runs/<run>/model.onnx --mode fp16` | `model_fp16.onnx` |
| INT8 PTQ, mixed INT8/FP16 (ModelOpt, entropy calibration) | `quantize.py --onnx runs/<run>/model.onnx` | `model_int8_entropy_mixed.onnx` |
| INT8 PTQ, ModelOpt default op set (naive baseline) | `quantize.py --onnx runs/<run>/model.onnx --preset full` | `model_int8_entropy.onnx` |
| Build TensorRT engine, time it, score it | `trt_eval.py --onnx <file>` or `--torch best.pt` | row in `quant_results.csv` |
| Layer sensitivity: INT8 with one group kept in FP16 | `sensitivity.py --onnx runs/<run>/model.onnx` | `int8_<group>` rows in `quant_results.csv` |
| Accuracy by time of day and weather (FP32, FP16, INT8 QAT) | `condition_eval.py` | `runs/condition_results.csv` |
| 95% bootstrap confidence intervals (paired, per condition) | `bootstrap_ci.py` | `runs/bootstrap_ci.csv` |
| Per-layer TensorRT time by precision and conversion layers | `trt_profile.py` | `runs/profile/summary.csv` |
| Latency repeated in interleaved rounds, once per session | `latency_repeat.py` | `runs/latency_sessions.csv` |
| Training cost per RQ1 model: peak GPU memory, host RAM, time | `cost_train.py` | `runs/cost_train.csv` |
| Inference cost: size, GPU memory, host RAM, latency, power (models and engines) | `cost_infer.py models` / `engines` | `runs/cost_models.csv`, `runs/cost_engines.csv` |
| INT8 QAT: calibrate, fine-tune with simulated INT8, export Q/DQ ONNX | `qat.py --weights runs/<run>/best.pt` | `runs/<run>_qat/model_int8_qat.onnx` |

The 1,500 `test_calibration` images are split once: every 3rd image (500) is for
calibration only, the other 1,000 are the held-out test set used by `trt_eval.py`.
Engines are built strongly typed, so TensorRT keeps the precision written in the ONNX file.
The mixed preset puts only Conv/MatMul in INT8 and keeps attention MatMuls, the stem conv,
the detection output convs + DFL and the lane output in FP16 (see `quantize.py`).

```
pip install "nvidia-modelopt[torch,onnx]" tensorrt-cu12
```

## Not in this repo

Images, per-image labels and lane masks are too large for GitHub. Expected layout:

```
bdd100k/100k/{train,val,test}/<name>.json   # BDD100K per-image labels
bdd100k/lane_masks/<name>.png               # from build_lane_masks.py
<image_root>/{train,val}/<scenario>/<name>.jpg
```

`image_root` defaults to the kagglehub cache of
`marquis03/bdd100k-scenario-classification`; override with `BDD_IMAGE_ROOT`.

## Setup

```
python -m venv venv
venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python bdd_multitask.py   # saves dataloader_check_train.jpg
```

The Edge Impulse scripts read the API key from the `EI_API_KEY` environment variable.

## Kaggle

`build_kaggle_dataset.py` builds `kaggle_dataset/` (about 650 MB). Upload it as a private dataset with
`kaggle datasets create -p kaggle_dataset --dir-mode zip`. In a notebook, use
`BDDMultiTask(split, root="/kaggle/input/bdd100k-10k-multitask", image_root="/kaggle/input/bdd100k-10k-multitask/images")`.
