"""Validation metrics.

    det:  mAP@0.5 and mAP@0.5:0.95 (101-point interpolated, COCO style) per class,
          after confidence filtering and class-aware NMS on the decoded head output.
    lane: pixel IoU and F1 of the binary lane mask at a 0.5 probability threshold.

Boxes are compared in the 640x384 letterboxed frame, which is the same for FP32,
FP16 and INT8 engines, so the numbers are directly comparable across precisions.
"""
import numpy as np
import torch
import torchvision

IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)


def xywh2xyxy(x):
    y = x.clone()
    y[..., :2] = x[..., :2] - x[..., 2:] / 2
    y[..., 2:] = x[..., :2] + x[..., 2:] / 2
    return y


def nms(det, conf_thres=0.001, iou_thres=0.7, max_det=300):
    """det (B, 4+nc, N) from DetectHead in eval mode -> list of (K, 6) [x1, y1, x2, y2, conf, cls]."""
    out = []
    for d in det.transpose(1, 2):                     # (N, 4+nc)
        conf, cls = d[:, 4:].max(1)
        keep = conf > conf_thres
        boxes, conf, cls = xywh2xyxy(d[keep, :4]), conf[keep], cls[keep]
        if boxes.shape[0] > 30000:                    # cap before NMS on very noisy early epochs
            top = conf.topk(30000).indices
            boxes, conf, cls = boxes[top], conf[top], cls[top]
        i = torchvision.ops.batched_nms(boxes, conf, cls, iou_thres)[:max_det]
        out.append(torch.cat((boxes[i], conf[i, None], cls[i, None].float()), 1))
    return out


def targets_to_boxes(targets, b, img_hw=(384, 640)):
    """Ground truth of image b as (G, 5) [cls, x1, y1, x2, y2] in pixels."""
    H, W = img_hw
    t = targets[targets[:, 0] == b]
    xyxy = xywh2xyxy(t[:, 2:6]) * torch.tensor([W, H, W, H], device=t.device)
    return torch.cat((t[:, 1:2], xyxy), 1)


def match_predictions(pred, gt, iouv=IOU_THRESHOLDS):
    """Boolean (K, 10): is each prediction a true positive at each IoU threshold."""
    correct = torch.zeros(pred.shape[0], len(iouv), dtype=torch.bool)
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return correct
    iou = torchvision.ops.box_iou(gt[:, 1:], pred[:, :4]).cpu()
    same_cls = (gt[:, :1].cpu() == pred[:, 5].cpu()[None])
    for i, t in enumerate(iouv):
        g, p = torch.nonzero((iou >= t) & same_cls, as_tuple=True)
        if g.numel() == 0:
            continue
        m = torch.stack((g, p, iou[g, p]), 1).numpy()
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 1], return_index=True)[1]]
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 0], return_index=True)[1]]
        correct[m[:, 1].astype(int), i] = True
    return correct


def compute_ap(recall, precision):
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([1.0], precision, [0.0]))
    p = np.flip(np.maximum.accumulate(np.flip(p)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz
    return trapz(np.interp(x, r, p), x)


class DetMetric:
    def __init__(self, nc, class_names=None):
        self.nc = nc
        self.names = class_names or [str(i) for i in range(nc)]
        self.stats = []                                 # (correct, conf, pred_cls, gt_cls) per image

    def update(self, preds, targets, img_hw=(384, 640)):
        for b, p in enumerate(preds):
            gt = targets_to_boxes(targets, b, img_hw)
            self.stats.append((match_predictions(p, gt), p[:, 4].cpu(), p[:, 5].cpu(), gt[:, 0].cpu()))

    def compute(self):
        if not self.stats:
            return {}
        correct, conf, pcls, gcls = (torch.cat(x).numpy() for x in zip(*self.stats))
        order = np.argsort(-conf)
        correct, pcls = correct[order], pcls[order]
        ap = np.zeros((self.nc, correct.shape[1]))
        for c in range(self.nc):
            sel = pcls == c
            n_gt = int((gcls == c).sum())
            if n_gt == 0 or sel.sum() == 0:
                continue
            tp = correct[sel].cumsum(0)
            fp = (1 - correct[sel]).cumsum(0)
            recall = tp / n_gt
            precision = tp / (tp + fp)
            for j in range(correct.shape[1]):
                ap[c, j] = compute_ap(recall[:, j], precision[:, j])
        out = {"mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean())}
        for c in range(self.nc):
            out[f"AP50_{self.names[c]}"] = float(ap[c, 0])
        return out


class LaneMetric:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.tp = self.fp = self.fn = 0

    def update(self, logits, masks):
        pred = logits.sigmoid() > self.threshold
        gt = masks > 0.5
        self.tp += int((pred & gt).sum())
        self.fp += int((pred & ~gt).sum())
        self.fn += int((~pred & gt).sum())

    def compute(self):
        iou = self.tp / max(self.tp + self.fp + self.fn, 1)
        f1 = 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)
        return {"lane_IoU": iou, "lane_F1": f1}
