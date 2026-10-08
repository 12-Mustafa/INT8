"""Training losses for MultiTaskNet.

    det:  YOLOv8 recipe. Task-aligned assigner picks positive anchors, then
          BCE on class scores + CIoU on boxes + distribution focal loss (DFL).
    lane: BCE + soft Dice on the full-resolution logits. Dice offsets the ~2%
          lane-pixel imbalance that plain BCE would ignore.
    multi-task: Kendall & Gal (2018) homoscedastic uncertainty weighting,
          total = sum_i exp(-s_i) * L_i + s_i, with one learnable s_i per task.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import REG_MAX, STRIDES, make_anchors


def bbox_iou(b1, b2, ciou=True, eps=1e-7):
    """IoU (or CIoU) of matching xyxy boxes, broadcast over leading dims. Returns (..., 1)."""
    x1, y1, x2, y2 = b1.chunk(4, -1)
    X1, Y1, X2, Y2 = b2.chunk(4, -1)
    w1, h1 = x2 - x1, (y2 - y1).clamp(eps)
    w2, h2 = X2 - X1, (Y2 - Y1).clamp(eps)
    inter = (torch.min(x2, X2) - torch.max(x1, X1)).clamp(0) * (torch.min(y2, Y2) - torch.max(y1, Y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    if not ciou:
        return iou
    cw = torch.max(x2, X2) - torch.min(x1, X1)
    ch = torch.max(y2, Y2) - torch.min(y1, Y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((X1 + X2 - x1 - x2) ** 2 + (Y1 + Y2 - y1 - y2) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


def dist2bbox(dist, anchors):
    lt, rb = dist.chunk(2, -1)
    return torch.cat((anchors - lt, anchors + rb), -1)


def bbox2dist(anchors, bbox, max_dist):
    x1y1, x2y2 = bbox.chunk(2, -1)
    return torch.cat((anchors - x1y1, x2y2 - anchors), -1).clamp_(0, max_dist)


class TaskAlignedAssigner:
    """Each ground-truth box takes the top-k anchors inside it ranked by
    score^alpha * IoU^beta; an anchor claimed by several boxes keeps the one it overlaps most."""

    def __init__(self, nc, topk=10, alpha=0.5, beta=6.0, eps=1e-9):
        self.nc, self.topk, self.alpha, self.beta, self.eps = nc, topk, alpha, beta, eps

    @torch.no_grad()
    def __call__(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """pd_scores (B,N,C) sigmoid, pd_bboxes (B,N,4) xyxy px, anc_points (N,2) px,
        gt_labels (B,M,1), gt_bboxes (B,M,4) xyxy px, mask_gt (B,M,1).
        Returns target_bboxes (B,N,4), target_scores (B,N,C), fg_mask (B,N)."""
        B, N, _ = pd_scores.shape
        M = gt_bboxes.shape[1]
        if M == 0:
            return (torch.zeros_like(pd_bboxes), torch.zeros_like(pd_scores),
                    torch.zeros(B, N, dtype=torch.bool, device=pd_scores.device))

        # anchors whose centre lies inside each gt box
        lt = anc_points[None, None] - gt_bboxes[:, :, None, :2]
        rb = gt_bboxes[:, :, None, 2:] - anc_points[None, None]
        mask_in = (torch.cat((lt, rb), -1).amin(-1) > self.eps) & mask_gt.bool()      # (B,M,N)

        labels = gt_labels.long().squeeze(-1)                                          # (B,M)
        scores = pd_scores.permute(0, 2, 1)[torch.arange(B, device=labels.device)[:, None], labels]  # (B,M,N)
        overlaps = bbox_iou(gt_bboxes[:, :, None], pd_bboxes[:, None]).squeeze(-1).clamp_(0)
        overlaps = overlaps * mask_in
        align = scores.pow(self.alpha) * overlaps.pow(self.beta) * mask_in

        topk_idx = align.topk(min(self.topk, N), dim=-1).indices
        mask_pos = torch.zeros_like(align).scatter_(-1, topk_idx, 1.0) * mask_in

        fg = mask_pos.sum(1)                                                           # (B,N)
        if fg.max() > 1:
            multi = (fg > 1).unsqueeze(1).expand(-1, M, -1)
            best = F.one_hot(overlaps.argmax(1), M).permute(0, 2, 1).to(mask_pos.dtype)
            mask_pos = torch.where(multi, best, mask_pos)
            fg = mask_pos.sum(1)
        gt_idx = mask_pos.argmax(1)                                                    # (B,N)
        fg_mask = fg > 0

        bi = torch.arange(B, device=labels.device)[:, None]
        target_labels = labels[bi, gt_idx]
        target_bboxes = gt_bboxes[bi, gt_idx]
        target_scores = F.one_hot(target_labels.clamp(0), self.nc).to(pd_scores.dtype) * fg_mask[..., None]

        # soft targets: alignment metric rescaled so each gt's best anchor gets its IoU
        align = align * mask_pos
        pos_align = align.amax(-1, keepdim=True)
        pos_ov = (overlaps * mask_pos).amax(-1, keepdim=True)
        norm = (align * pos_ov / (pos_align + self.eps)).amax(1)                       # (B,N)
        return target_bboxes, target_scores * norm[..., None], fg_mask


class DetectionLoss:
    def __init__(self, nc, box_gain=7.5, cls_gain=0.5, dfl_gain=1.5, img_hw=(384, 640)):
        self.nc = nc
        self.gains = (box_gain, cls_gain, dfl_gain)
        self.assigner = TaskAlignedAssigner(nc)
        self.img_hw = img_hw

    def _targets(self, targets, B, device):
        """(M,6) [bidx, cls, cx, cy, w, h] normalised -> (B, Mmax, 5) [cls, x1, y1, x2, y2] px, zero padded."""
        H, W = self.img_hw
        if targets.shape[0] == 0:
            return torch.zeros(B, 0, 5, device=device)
        idx = targets[:, 0].long()
        counts = torch.bincount(idx, minlength=B)
        out = torch.zeros(B, int(counts.max()), 5, device=device)
        xy, wh = targets[:, 2:4], targets[:, 4:6]
        boxes = torch.cat((xy - wh / 2, xy + wh / 2), 1) * torch.tensor([W, H, W, H], device=device)
        for b in range(B):
            sel = idx == b
            n = int(sel.sum())
            if n:
                out[b, :n, 0] = targets[sel, 1]
                out[b, :n, 1:] = boxes[sel]
        return out

    def __call__(self, feats, targets):
        feats = [f.float() for f in feats]
        B, device = feats[0].shape[0], feats[0].device
        pred = torch.cat([f.flatten(2) for f in feats], 2)                         # (B, no, N)
        pred_dist, pred_cls = pred.split((4 * REG_MAX, self.nc), 1)
        pred_dist, pred_cls = pred_dist.permute(0, 2, 1), pred_cls.permute(0, 2, 1)  # (B,N,4R), (B,N,C)

        anchors, strides = make_anchors(feats, STRIDES)                              # grid units
        proj = torch.arange(REG_MAX, device=device, dtype=pred_dist.dtype)
        N = anchors.shape[0]
        pd_bboxes = dist2bbox(pred_dist.view(B, N, 4, REG_MAX).softmax(-1) @ proj, anchors)  # grid units

        gt = self._targets(targets.to(device), B, device)
        gt_labels, gt_bboxes = gt.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True) > 0

        t_bboxes, t_scores, fg = self.assigner(
            pred_cls.detach().sigmoid(), pd_bboxes.detach() * strides, anchors * strides,
            gt_labels, gt_bboxes, mask_gt)
        t_sum = t_scores.sum().clamp(min=1)

        loss_cls = F.binary_cross_entropy_with_logits(pred_cls, t_scores, reduction="sum") / t_sum
        loss_box = loss_dfl = torch.zeros((), device=device)
        if fg.any():
            t_bboxes = t_bboxes / strides
            weight = t_scores.sum(-1)[fg].unsqueeze(-1)
            iou = bbox_iou(pd_bboxes[fg], t_bboxes[fg])
            loss_box = ((1.0 - iou) * weight).sum() / t_sum
            t_ltrb = bbox2dist(anchors, t_bboxes, REG_MAX - 1 - 0.01)[fg]               # (P,4)
            loss_dfl = (self._dfl(pred_dist[fg].view(-1, REG_MAX), t_ltrb) * weight).sum() / t_sum

        g_box, g_cls, g_dfl = self.gains
        total = g_box * loss_box + g_cls * loss_cls + g_dfl * loss_dfl
        return total, {"box": loss_box.detach(), "cls": loss_cls.detach(), "dfl": loss_dfl.detach()}

    @staticmethod
    def _dfl(pred, target):
        """Cross-entropy towards the two bins around each continuous target distance."""
        tl = target.long()
        tr = tl + 1
        wl = tr - target
        wr = 1 - wl
        loss = (F.cross_entropy(pred, tl.view(-1), reduction="none").view(tl.shape) * wl
                + F.cross_entropy(pred, tr.view(-1), reduction="none").view(tl.shape) * wr)
        return loss.mean(-1, keepdim=True)


class LaneLoss:
    def __init__(self, bce_gain=1.0, dice_gain=1.0, smooth=1.0):
        self.bce_gain, self.dice_gain, self.smooth = bce_gain, dice_gain, smooth

    def __call__(self, logits, masks):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, masks)
        p = logits.sigmoid()
        inter = (p * masks).sum()
        dice = 1 - (2 * inter + self.smooth) / (p.sum() + masks.sum() + self.smooth)
        total = self.bce_gain * bce + self.dice_gain * dice
        return total, {"bce": bce.detach(), "dice": dice.detach()}


class UncertaintyWeighting(nn.Module):
    """Kendall, Gal & Cipolla (2018): learn one log-variance s_i per task."""

    def __init__(self, tasks):
        super().__init__()
        self.tasks = list(tasks)
        self.log_vars = nn.Parameter(torch.zeros(len(self.tasks)))

    def forward(self, losses):
        total = 0.0
        for i, t in enumerate(self.tasks):
            total = total + torch.exp(-self.log_vars[i]) * losses[t] + self.log_vars[i]
        return total

    def weights(self):
        return {t: float(torch.exp(-s)) for t, s in zip(self.tasks, self.log_vars.detach())}


class EqualWeighting(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.tasks = list(tasks)

    def forward(self, losses):
        return sum(losses[t] for t in self.tasks)

    def weights(self):
        return {t: 1.0 for t in self.tasks}
