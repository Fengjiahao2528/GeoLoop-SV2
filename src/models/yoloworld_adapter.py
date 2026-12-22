#!/usr/bin/env python3
"""
Differentiable Adapter for YOLO-World-v2 (Ultralytics WorldModel)
Supporting All 5 TTA Methods (ZeroShot, VLOD-TTA, RGSE, DESA-TTA, GeoLoop-TTA):
  - Letterbox preprocessing + exact inverse coordinate mapping to normalized [0, 1] image coords
  - Differentiable forward returning:
      * boxes_cxcywh: (B, 8400, 4) normalized to [0, 1] letterbox frame
      * cls_logits  : (B, 8400, C) raw pre-sigmoid logits from WorldDetect
      * vis_embeds  : (B, 8400, 512) post-BNContrastiveHead.norm embeddings aligned with CLIP text space
      * txt_feats   : (C, 512) L2-normalized CLIP class embeddings
  - Batch-size-1 safe normalization parameter selection (freezes BN running stats in eval(), adapts affine gamma/beta)
  - Dense-anchor tri-zone detection loss and optional visual-embedding projection loss
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def letterbox_pil(img_pil: Image.Image, imgsz: int = 640) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    """
    Standard YOLO letterbox resize -> float32 tensor (3, imgsz, imgsz) in [0, 1].
    Returns (tensor, (scale, pad_x, pad_y)) where original (w, h) maps to letterbox via:
      x_lb = x_orig * scale + pad_x,  y_lb = y_orig * scale + pad_y.
    """
    rgb = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = min(imgsz / float(w), imgsz / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (imgsz - nw) / 2.0
    pad_y = (imgsz - nh) / 2.0
    left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    right, bottom = imgsz - nw - left, imgsz - nh - top
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    ten = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float() / 255.0
    return ten, (scale, float(left), float(top))


def letterbox_xyxy_norm_to_orig_norm(
    boxes_xyxy_norm: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    meta: Tuple[float, float, float],
) -> np.ndarray:
    """Convert normalized [0, 1] xyxy in letterbox frame back to normalized [0, 1] xyxy in original image."""
    if len(boxes_xyxy_norm) == 0:
        return boxes_xyxy_norm
    scale, left, top = meta
    b = boxes_xyxy_norm.copy() * float(imgsz)
    b[:, [0, 2]] = (b[:, [0, 2]] - left) / max(scale, 1e-6) / max(float(orig_w), 1.0)
    b[:, [1, 3]] = (b[:, [1, 3]] - top) / max(scale, 1e-6) / max(float(orig_h), 1.0)
    return np.clip(b, 0.0, 1.0)


def cxcywh_to_xyxy_torch(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_iou_giou_torch(b1: torch.Tensor, b2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pairwise IoU and GIoU between (N, 4) and (M, 4) xyxy tensors."""
    area1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    enc_lt = torch.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = torch.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = (enc_wh[:, :, 0] * enc_wh[:, :, 1]).clamp(min=1e-6)
    giou = iou - (enc_area - union) / enc_area
    return iou, giou


class YOLOWorldTTAWrapper:
    """
    Wraps Ultralytics WorldModel for clean, differentiable, offline-capable TTA.
    Keeps BatchNorm running stats frozen (eval mode) while adapting affine gamma/beta
    for batch_size=1 stability, and hooks BNContrastiveHead.norm to expose 512-d
    CLIP-aligned visual embeddings for feature-level regularization and text-evolution baselines.
    """

    def __init__(self, weights_path: str, imgsz: int = 640):
        from ultralytics import YOLOWorld
        self.weights_path = weights_path
        self.imgsz = imgsz
        self._yw = YOLOWorld(weights_path)
        self.base_model: nn.Module = self._yw.model.cpu().eval()
        self._class_cache: Dict[Tuple[str, ...], torch.Tensor] = {}

    def get_text_features(self, class_names: List[str], device: torch.device) -> torch.Tensor:
        """Compute (and cache) L2-normalized CLIP text embeddings (1, C, 512)."""
        key = tuple(class_names)
        if key not in self._class_cache:
            # Compute on CPU once via Ultralytics' cached CLIP ViT-B/32 model
            self._yw.model.cpu()
            self._yw.set_classes(list(class_names))
            tf = self._yw.model.txt_feats.detach().float().cpu().clone()
            self._class_cache[key] = tf
        return self._class_cache[key].to(device)

    @staticmethod
    def configure_norm_params(model: nn.Module) -> Tuple[List[str], List[nn.Parameter], Dict[str, torch.Tensor]]:
        """Freeze all weights except BatchNorm2d / LayerNorm / GroupNorm affine parameters (~0.024M)."""
        for p in model.parameters():
            p.requires_grad_(False)
        names, params, source_state = [], [], {}
        for mname, mod in model.named_modules():
            if isinstance(mod, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for pname, p in mod.named_parameters(recurse=False):
                    full = f"{mname}.{pname}" if mname else pname
                    p.requires_grad_(True)
                    names.append(full)
                    params.append(p)
                    source_state[full] = p.detach().clone()
        return names, params, source_state

    @staticmethod
    def forward_dense(
        model: nn.Module,
        img_batch: torch.Tensor,
        txt_feats: torch.Tensor,
        imgsz: int = 640,
        capture_vis: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Differentiable dense forward pass in eval() mode (BatchNorm running stats frozen, affine grads intact!).
        Args:
            img_batch: (B, 3, imgsz, imgsz) in [0, 1]
            txt_feats: (1, C, 512) or (B, C, 512)
        Returns:
            boxes_cxcywh_norm: (B, N_anc, 4) in [0, 1] letterbox frame
            cls_logits       : (B, N_anc, C) raw pre-sigmoid logits
            vis_embeds       : (B, N_anc, 512) if capture_vis else None
        """
        B = img_batch.shape[0]
        if txt_feats.shape[0] == 1 and B > 1:
            txt_in = txt_feats.expand(B, -1, -1).contiguous()
        else:
            txt_in = txt_feats

        # Ensure WorldModel uses exact current txt_feats and class count C
        C = txt_in.shape[1]
        model.txt_feats = txt_in
        detect_head = model.model[-1]
        detect_head.nc = C

        vis_chunks: List[torch.Tensor] = []
        hooks = []
        if capture_vis and hasattr(detect_head, "cv4"):
            for head_i in detect_head.cv4:
                if hasattr(head_i, "norm"):
                    def _hook(_mod, _inp, out):
                        # out: (B, 512, H_l, W_l) -> (B, H_l*W_l, 512)
                        vis_chunks.append(out.flatten(2).transpose(1, 2))
                    hooks.append(head_i.norm.register_forward_hook(_hook))

        try:
            model.eval()
            y, preds = model(img_batch)
        finally:
            for h in hooks:
                h.remove()

        # y: (B, 4 + C, N_anc); boxes are decoded cxcywh in [0, imgsz] pixels!
        boxes_cxcywh = y[:, :4, :].transpose(1, 2) / float(imgsz)  # (B, N_anc, 4)
        cls_logits = preds["scores"].transpose(1, 2)               # (B, N_anc, C)
        vis_embeds = torch.cat(vis_chunks, dim=1) if (capture_vis and vis_chunks) else None
        return boxes_cxcywh, cls_logits, vis_embeds


def dense_trizone_detection_loss(
    pred_logits: torch.Tensor,            # (N_anc, C) raw logits
    pred_boxes_cxcywh: torch.Tensor,      # (N_anc, 4) in [0, 1]
    pos_boxes_cxcywh: np.ndarray,         # (M, 4) in [0, 1]
    pos_cls: np.ndarray,                  # (M,)
    pos_weights: np.ndarray,              # (M,)
    ign_boxes_xyxy: Optional[np.ndarray] = None,
    ign_cls: Optional[np.ndarray] = None,
    neg_boxes_xyxy: Optional[np.ndarray] = None,
    neg_cls: Optional[np.ndarray] = None,
    neg_boost: Optional[np.ndarray] = None,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    topk_per_obj: int = 5,
) -> torch.Tensor:
    """
    Dense-anchor-aware Tri-Zone GDTS Loss (Theorem 1) for anchor-free detectors (YOLO-World-v2).
    Matches top-K overlapping anchors (IoU >= 0.45, or best-3 fallback) to each Anchor/Rescued
    Positive pseudo box, masks out Twilight Ignore anchors so zero false-negative gradient leaks,
    and boosts repulsion on single-view unstable false positives.
    """
    device = pred_logits.device
    N, C = pred_logits.shape
    pred_logits_f = pred_logits.float()
    pred_boxes_f = pred_boxes_cxcywh.float()
    pred_xyxy = cxcywh_to_xyxy_torch(pred_boxes_f)

    M = len(pos_cls)
    if M == 0:
        return pred_logits_f.sum() * 0.0

    tgt_boxes_cxcywh = torch.as_tensor(pos_boxes_cxcywh, dtype=torch.float32, device=device)
    tgt_boxes_xyxy = cxcywh_to_xyxy_torch(tgt_boxes_cxcywh)
    tgt_cls = torch.as_tensor(pos_cls, dtype=torch.long, device=device)
    tgt_w = torch.as_tensor(pos_weights, dtype=torch.float32, device=device)

    with torch.no_grad():
        iou_mat, _ = box_iou_giou_torch(pred_xyxy.detach(), tgt_boxes_xyxy)  # (N, M)
        probs = pred_logits_f.detach().sigmoid()                             # (N, C)
        cls_p = probs[:, tgt_cls]                                            # (N, M)
        # Task-aligned matching score (TAL-style): IoU^0.75 * p^0.25
        align_metric = (iou_mat.clamp(min=0.0) ** 0.75) * (cls_p.clamp(min=1e-4) ** 0.25)

        pos_anc_list, pos_tgt_list = [], []
        for j in range(M):
            scores_j = align_metric[:, j]
            k = min(topk_per_obj, N)
            top_v, top_i = torch.topk(scores_j, k=k)
            valid = iou_mat[top_i, j] >= 0.35
            chosen = top_i[valid] if valid.any() else top_i[:2]
            pos_anc_list.append(chosen)
            pos_tgt_list.append(torch.full_like(chosen, j))

        pos_anc = torch.cat(pos_anc_list, dim=0)
        pos_tgt = torch.cat(pos_tgt_list, dim=0)

        # Deduplicate anchors assigned to multiple objects (keep highest alignment)
        best_score_for_anc = torch.full((N,), -1.0, device=device)
        best_tgt_for_anc = torch.full((N,), -1, dtype=torch.long, device=device)
        for a_idx, t_idx in zip(pos_anc.tolist(), pos_tgt.tolist()):
            sc = float(align_metric[a_idx, t_idx].item())
            if sc > best_score_for_anc[a_idx]:
                best_score_for_anc[a_idx] = sc
                best_tgt_for_anc[a_idx] = t_idx

        matched_anc = torch.where(best_tgt_for_anc >= 0)[0]
        matched_tgt = best_tgt_for_anc[matched_anc]

    if len(matched_anc) == 0:
        return pred_logits_f.sum() * 0.0

    # Classification targets & Tri-Zone per-(anchor, class) loss weight mask
    cls_target = torch.zeros((N, C), dtype=torch.float32, device=device)
    cls_weight = torch.ones((N, C), dtype=torch.float32, device=device)

    m_cls = tgt_cls[matched_tgt]
    m_w = tgt_w[matched_tgt]
    cls_target[matched_anc, m_cls] = 1.0
    cls_weight[matched_anc, m_cls] = m_w

    # Mask non-assigned overlapping anchors around positives (IoU >= 0.50) so dense neighbors aren't punished
    with torch.no_grad():
        for j in range(M):
            near = (iou_mat[:, j] >= 0.50)
            cj = int(tgt_cls[j].item())
            near_neg = near & (cls_target[:, cj] < 0.5)
            cls_weight[near_neg, cj] = 0.0

        # Zone 2 (Theorem 1 Twilight Ignore): mask ALL anchors overlapping twilight boxes!
        if ign_boxes_xyxy is not None and len(ign_boxes_xyxy) > 0:
            ib = torch.as_tensor(ign_boxes_xyxy, dtype=torch.float32, device=device)
            ic = torch.as_tensor(ign_cls, dtype=torch.long, device=device)
            iou_ign, _ = box_iou_giou_torch(pred_xyxy.detach(), ib)
            for j in range(len(ic)):
                m_ign = (iou_ign[:, j] >= 0.40) & (cls_target[:, ic[j]] < 0.5)
                cls_weight[m_ign, ic[j]] = 0.0

        # Zone 3 (Unstable single-view hallucinations): boost negative repulsion
        if neg_boxes_xyxy is not None and len(neg_boxes_xyxy) > 0:
            nb = torch.as_tensor(neg_boxes_xyxy, dtype=torch.float32, device=device)
            nc = torch.as_tensor(neg_cls, dtype=torch.long, device=device)
            nw = torch.as_tensor(neg_boost, dtype=torch.float32, device=device)
            iou_neg, _ = box_iou_giou_torch(pred_xyxy.detach(), nb)
            for j in range(len(nc)):
                m_neg = (iou_neg[:, j] >= 0.45) & (cls_target[:, nc[j]] < 0.5)
                cls_weight[m_neg, nc[j]] = torch.maximum(cls_weight[m_neg, nc[j]], nw[j])

    # Sigmoid Focal Loss normalized by total positive weight
    p_sig = pred_logits_f.sigmoid()
    bce = F.binary_cross_entropy_with_logits(pred_logits_f, cls_target, reduction="none")
    pt = cls_target * p_sig + (1.0 - cls_target) * (1.0 - p_sig)
    alpha_t = cls_target * focal_alpha + (1.0 - cls_target) * (1.0 - focal_alpha)
    focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** focal_gamma) * bce
    denom = float(m_w.sum().item()) + 1e-4
    loss_cls = (focal * cls_weight).sum() / denom

    # Box L1 + GIoU loss on matched positive anchors
    p_box = pred_boxes_f[matched_anc]
    t_box = tgt_boxes_cxcywh[matched_tgt]
    loss_l1 = (F.l1_loss(p_box, t_box, reduction="none").sum(dim=-1) * m_w).sum() / denom
    _, giou_diag = box_iou_giou_torch(cxcywh_to_xyxy_torch(p_box), cxcywh_to_xyxy_torch(t_box))
    loss_giou = ((1.0 - giou_diag.diag()) * m_w).sum() / denom

    return 2.0 * loss_cls + 4.0 * loss_l1 + 2.0 * loss_giou
