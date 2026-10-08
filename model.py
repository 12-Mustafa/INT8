"""MobileViT-XS multi-task network: vehicle/pedestrian detection + lane segmentation.

    image (B,3,384,640)
      -> MobileViT-XS backbone (timm, ImageNet-pretrained), features at stride 4/8/16/32
      -> det:  PAN neck on stride 8/16/32 + YOLOv8-style anchor-free head (DFL boxes)
      -> lane: SegFormer-style all-MLP decoder on stride 4/8/16/32, upsampled to input size

`tasks` selects the heads, so the same file builds the multi-task model and the
two single-task baselines (tasks=("det",) or tasks=("lane",)).

Outputs
    train mode: {"det": [3 raw maps (B, 4*REG_MAX+nc, H, W)], "lane": logits (B,1,384,640)}
    eval mode:  "det" becomes (B, 4+nc, N) = [cx, cy, w, h] in input pixels + class
                scores after sigmoid, N = 5040 anchors (3840+960+240). NMS is left out on purpose so
                the ONNX/TensorRT graph stays static; run it on the host.
Lane logits are always raw (apply sigmoid for probabilities).

Requires: torch, timm.  Quick check:  python model.py [--onnx model.onnx]
"""
import argparse
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

REG_MAX = 16
STRIDES = (8, 16, 32)


class ConvBNAct(nn.Sequential):
    def __init__(self, c_in, c_out, k=1, s=1):
        super().__init__(nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        self.cv1, self.cv2 = ConvBNAct(c, c, 3), ConvBNAct(c, c, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f(nn.Module):
    """YOLOv8 CSP block: split, n bottlenecks, concat every intermediate output."""

    def __init__(self, c_in, c_out, n=1, shortcut=False):
        super().__init__()
        self.c = c_out // 2
        self.cv1 = ConvBNAct(c_in, 2 * self.c)
        self.cv2 = ConvBNAct((2 + n) * self.c, c_out)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class PANNeck(nn.Module):
    """Top-down then bottom-up fusion of stride 8/16/32 features (YOLOv8 layout)."""

    def __init__(self, ch, width=64):
        super().__init__()
        c3, c4, c5 = ch
        self.reduce5 = ConvBNAct(c5, width * 2)            # 384 -> 128, P5 is very wide
        self.td4 = C2f(width * 2 + c4, width)
        self.td3 = C2f(width + c3, width)
        self.down3 = ConvBNAct(width, width, 3, 2)
        self.bu4 = C2f(width * 2, width)
        self.down4 = ConvBNAct(width, width, 3, 2)
        self.bu5 = C2f(width * 3, width * 2)
        self.out_channels = (width, width, width * 2)

    def forward(self, p3, p4, p5):
        p5 = self.reduce5(p5)
        t4 = self.td4(torch.cat([F.interpolate(p5, scale_factor=2.0, mode="nearest"), p4], 1))
        n3 = self.td3(torch.cat([F.interpolate(t4, scale_factor=2.0, mode="nearest"), p3], 1))
        n4 = self.bu4(torch.cat([self.down3(n3), t4], 1))
        n5 = self.bu5(torch.cat([self.down4(n4), p5], 1))
        return n3, n4, n5


def make_anchors(feats, strides, offset=0.5):
    """Anchor centres (N, 2) in grid units and matching strides (N, 1)."""
    points, stride_t = [], []
    for f, s in zip(feats, strides):
        h, w = f.shape[2:]
        sy, sx = torch.meshgrid(torch.arange(h, device=f.device, dtype=f.dtype) + offset,
                                torch.arange(w, device=f.device, dtype=f.dtype) + offset, indexing="ij")
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_t.append(torch.full((h * w, 1), s, device=f.device, dtype=f.dtype))
    return torch.cat(points), torch.cat(stride_t)


class DFL(nn.Module):
    """Distribution focal loss decoder: expected value over REG_MAX bins, as a fixed 1x1 conv."""

    def __init__(self, c1=REG_MAX):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = torch.arange(c1, dtype=torch.float).view(1, c1, 1, 1)
        self.c1 = c1

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class DetectHead(nn.Module):
    """YOLOv8 decoupled anchor-free head."""

    def __init__(self, nc, ch):
        super().__init__()
        self.nc, self.no = nc, nc + 4 * REG_MAX
        c2 = max(16, ch[0] // 4, 4 * REG_MAX)
        c3 = max(ch[0], min(nc, 100))
        self.box = nn.ModuleList(nn.Sequential(ConvBNAct(c, c2, 3), ConvBNAct(c2, c2, 3),
                                               nn.Conv2d(c2, 4 * REG_MAX, 1)) for c in ch)
        self.cls = nn.ModuleList(nn.Sequential(ConvBNAct(c, c3, 3), ConvBNAct(c3, c3, 3),
                                               nn.Conv2d(c3, nc, 1)) for c in ch)
        self.dfl = DFL()
        self.stride = torch.tensor(STRIDES, dtype=torch.float)
        self._init_bias()

    def _init_bias(self, img_area=640 * 384):
        for b, c, s in zip(self.box, self.cls, STRIDES):
            b[-1].bias.data[:] = 1.0
            # prior: ~5 objects per image spread over the anchors of this level
            c[-1].bias.data[:] = math.log(5 / self.nc / (img_area / s ** 2))

    def forward(self, feats):
        x = [torch.cat((b(f), c(f)), 1) for f, b, c in zip(feats, self.box, self.cls)]
        if self.training:
            return x
        return self.decode(x)

    def decode(self, x):
        anchors, strides = make_anchors(x, STRIDES)
        y = torch.cat([xi.flatten(2) for xi in x], 2)          # (B, no, N)
        box, cls = y.split((4 * REG_MAX, self.nc), 1)
        lt, rb = self.dfl(box).chunk(2, 1)
        a = anchors.t().unsqueeze(0)
        x1y1, x2y2 = a - lt, a + rb
        xywh = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1) * strides.t()
        return torch.cat((xywh, cls.sigmoid()), 1)


class LaneHead(nn.Module):
    """SegFormer all-MLP decoder: project each scale, upsample to stride 4, fuse, predict."""

    def __init__(self, ch, embed=64, out_scale=4):
        super().__init__()
        self.proj = nn.ModuleList(ConvBNAct(c, embed) for c in ch)
        self.fuse = ConvBNAct(embed * len(ch), embed)
        self.drop = nn.Dropout2d(0.1)
        self.pred = nn.Conv2d(embed, 1, 1)
        self.out_scale = out_scale
        # start near the 2% lane prior so early training is not swamped by background
        self.pred.bias.data[:] = math.log(0.02 / 0.98)

    def forward(self, feats):
        size = feats[0].shape[2:]
        x = [p(f) if i == 0 else F.interpolate(p(f), size=size, mode="bilinear", align_corners=False)
             for i, (p, f) in enumerate(zip(self.proj, feats))]
        x = self.pred(self.drop(self.fuse(torch.cat(x, 1))))
        return F.interpolate(x, scale_factor=float(self.out_scale), mode="bilinear", align_corners=False)


class MultiTaskNet(nn.Module):
    def __init__(self, nc=2, tasks=("det", "lane"), pretrained=True, neck_width=64, lane_embed=64):
        super().__init__()
        self.tasks = tuple(tasks)
        # out_indices 1..4 = strides 4, 8, 16, 32 with 48, 64, 80, 384 channels
        self.backbone = timm.create_model("mobilevit_xs.cvnets_in1k", pretrained=pretrained,
                                          features_only=True, out_indices=(1, 2, 3, 4))
        ch = self.backbone.feature_info.channels()
        if "det" in self.tasks:
            self.neck = PANNeck(ch[1:], neck_width)
            self.det = DetectHead(nc, self.neck.out_channels)
        if "lane" in self.tasks:
            self.lane = LaneHead(ch, lane_embed)

    def forward(self, x):
        feats = self.backbone(x)
        out = {}
        if "det" in self.tasks:
            out["det"] = self.det(self.neck(*feats[1:]))
        if "lane" in self.tasks:
            out["lane"] = self.lane(feats)
        return out


class ExportWrapper(nn.Module):
    """Tuple outputs for ONNX: det (B, 4+nc, N) and lane logits (B, 1, H, W)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.eval()

    def forward(self, x):
        out = self.model(x)
        return tuple(out[t] for t in self.model.tasks)


def count_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the model, print sizes, optionally export ONNX.")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--onnx", default=None, help="write an ONNX file here and check it with onnxruntime")
    args = ap.parse_args()

    model = MultiTaskNet(pretrained=not args.no_pretrained)
    x = torch.randn(2, 3, 384, 640)

    model.train()
    out = model(x)
    print("train det :", [tuple(t.shape) for t in out["det"]])
    print("train lane:", tuple(out["lane"].shape))
    model.eval()
    with torch.no_grad():
        out = model(x)
    print("eval det  :", tuple(out["det"].shape), "(B, 4+nc, anchors)")

    parts = {"backbone": model.backbone, "neck": model.neck, "det head": model.det, "lane head": model.lane}
    for k, m in parts.items():
        print(f"params {k:10s} {count_params(m):6.3f} M")
    print(f"params total      {count_params(model):6.3f} M")

    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x[:1])
    print(f"GFLOPs (1 image, MACs*2): {fc.get_total_flops() / 1e9:.2f}")

    if args.onnx:
        import numpy as np
        import onnxruntime as ort
        wrapper = ExportWrapper(model)
        torch.onnx.export(wrapper, x[:1], args.onnx, opset_version=17, dynamo=False,
                          input_names=["images"], output_names=list(model.tasks))
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {"images": x[:1].numpy()})
        with torch.no_grad():
            ref = wrapper.eval()(x[:1])
        for name, a, b in zip(model.tasks, onnx_out, ref):
            print(f"onnx {name}: shape {a.shape}, max abs diff vs torch {np.abs(a - b.numpy()).max():.2e}")
