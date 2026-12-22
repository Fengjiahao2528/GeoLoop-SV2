#!/usr/bin/env python3
"""
Online Continual Test-Time Adaptation Engine for Open-Vocabulary Object Detection
(Grounding DINO Swin-T and YOLO-World-v2).

Supported methods and controlled ablations:
  - ZeroShot
  - VLOD_TTA  (episodic IoU-weighted entropy adaptation on normalization layers)
  - RGSE      (training-free Gaussian text embedding evolution)
  - DESA_TTA  (hard pseudo-label threshold with drift-scheduled EMA and anchoring, plus Matched-EMA controls)
  - GeoLoop_TTA (GeoLoop-SV2 single-view collapse-gated tri-zone supervision with squared EMA,
                 single-view/two-view factorial ablations, and skip-compensated hard-threshold controls)
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.optimize import linear_sum_assignment

from datasets.corruptions import apply_corruption
from models.yoloworld_adapter import (
    YOLOWorldTTAWrapper,
    box_iou_giou_torch,
    cxcywh_to_xyxy_torch,
    dense_trizone_detection_loss,
    letterbox_pil,
    letterbox_xyxy_norm_to_orig_norm,
)


@dataclass
class GeoLoopConfig:
    # Default hyperparameters for Grounding DINO Swin-T and YOLO-World-v2
    # Learning rate and anchoring floor are paired per detector family
    lr: float = 3e-4                  # 3e-4 for Grounding DINO LayerNorm; 6e-3 for YOLO-World BatchNorm
    tau_hi: float = 0.40              # High-confidence anchor positive threshold (matched to DESA-TTA)
    tau_lo: float = 0.12              # Minimum twilight lower bound under severe collapse
    tau_geo: float = 0.72             # Cross-view IoU threshold (relaxes to 0.65 at full collapse)
    tau_score_rescue: float = 0.18    # Minimum score floor for geometric rescue under full collapse (rho=1)
    tau_instab: float = 0.25          # Cross-view IoU below which single-view peak is unstable FP
    max_rescue_per_img: int = 4       # Per-image rescued soft-positive cap (prevents background flood)
    max_ign_per_img: int = 6          # Per-image twilight-mask cap (scaled smoothly by collapse rho)
    lambda_orth: float = 0.25         # Optional orthogonal visual-subspace weight (disabled in main runs: 0.0)
    alpha_base: float = 0.002         # Baseline post-step source contraction floor
    alpha_drift: float = 0.032        # Nonlinear parameter-drift restoring coefficient
    alpha_cons: float = 0.0           # Unused (kept for JSON compatibility)
    alpha_shift: float = 0.15         # Transient shift-triggered source contraction
    shift_student_pull: float = 0.25  # Student contraction on shift (used when resync_student_on_shift=False)
    shift_teacher_pull: float = 0.15  # Teacher contraction on domain switch
    resync_student_on_shift: bool = False  # If True (high-lr CNN), resync student<-teacher & clear AdamW state
    empty_starvation_rho: float = 0.65 # Local starvation fallback rho on 0-anchor DETR frames (0.0 for dense CNN)
    m_lo: float = 0.9930              # Fast initial EMA at fresh domain (d_t ~ 0)
    m_hi: float = 0.9990              # High steady-state EMA after long-horizon drift
    m_floor: float = 0.930            # Lower teacher EMA momentum floor
    m_ceil: float = 0.9996            # Upper EMA ceiling (0.99985 for high-lr eta-invariant CNN)
    d0_t: float = 0.030               # Teacher Lyapunov drift transition scale
    tau_cal: float = 0.56             # Detector-calibrated collapse gate ceiling (0.56 DETR; 0.90 CLIP-head)
    use_amp: bool = True              # FP16 AMP for memory-heavy GDINO; False (pure FP32) for deterministic YW
    dm_cons: float = 0.0015           # Cautious EMA damping on low-geometric-health frames
    dm_shift: float = 0.055           # Transient EMA opening scaled inversely with lr: dm_shift * lr ~ 1.5e-5
    tau_z: float = 2.35               # Scale-invariant dual-window shift detection threshold
    cooldown: int = 55
    persist_k: int = 4
    # Ablation switches (all True for full GeoLoop_TTA)
    use_twilight_ignore: bool = True
    use_soft_rescue: bool = True
    use_unstable_repulsion: bool = True
    use_collapse_gate: bool = True
    use_sovp: bool = True
    use_cliss_shift: bool = True
    # Optional GeoLoop-Fast selective dual-view controls (defaults 0.0 / 1 = exact unchanged full GeoLoop_TTA)
    fast_skip_flip_rho: float = 0.0
    fast_flip_stride: int = 1
    # Density-aware collapse score aggregation (1 = peak max_score [default]; >1 = top-k mean for dense scenes)
    collapse_top_k: int = 1
    # Explicit ablation toggle for true unanchored Naive Mean-Teacher (alpha_t = 0.0)
    disable_anchoring: bool = False
    # Spatial-IoU matched SOVP for two-stage DETR query permutation invariance + optional frozen source reference
    sovp_spatial_match: bool = False
    sovp_use_source_ref: bool = False
    sovp_source_stride: int = 2
    sovp_full_feature_distill: bool = False  # Ablation toggle: paired reference without orthogonal projection
    # Single-view, dual-view, and teacher-clock ablation toggles
    require_anchor_geo_filter: bool = True   # False -> pure hard-threshold + dual-view fusion control
    disable_dual_view: bool = False          # True -> strictly 1-view hard-threshold + CL-ISS control (no flip)
    rescue_box_mode: str = "shared"
    balance_background: bool = False
    teacher_clock: str = "updates"
    conf_only_trizone: bool = False          # True -> confidence-only tri-zone (same thresholds/gate, no Geo-IoU)
    max_updates: int = 0                     # >0 -> hard cap on student gradient updates (matched-update budget control)
    oracle_shift_steps: Tuple[int, ...] = () # Non-empty -> fire exact shift_gate=1.0 at oracle 1-based steps
    desa_use_candidate_count: bool = False
    # Optional DESA Eq. 4 asymptotes for momentum-matched ablation control (defaults = exact official Eq. 4)
    desa_m_min_asym: float = 0.9990
    desa_m_max_asym: float = 0.9996
    # Classic CTTA baselines (Stage-3D: Tent_Norm, MT_Fixed, CoTTA_Lite)
    tent_lr: float = 1e-4
    mt_fixed_ema: float = 0.999
    cotta_restore_p: float = 0.01
    # Optional custom variant tag for logging
    tag: str = "GeoLoop_TTA"

    def to_dict(self) -> dict:
        return asdict(self)


# -----------------------------
# 1. Geometry & NMS Primitives
# -----------------------------
def cxcywh_to_xyxy_np(boxes: np.ndarray) -> np.ndarray:
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)


def xyxy_to_cxcywh_np(boxes: np.ndarray) -> np.ndarray:
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-5)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-5)
    return np.stack([boxes[:, 0] + 0.5 * w, boxes[:, 1] + 0.5 * h, w, h], axis=1)


def box_iou_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)


def per_class_nms_np(
    boxes_xyxy: np.ndarray,
    cls_ids: np.ndarray,
    scores: np.ndarray,
    score_thresh: float = 0.05,
    iou_thresh: float = 0.50,
    max_dets: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keep_mask = scores >= score_thresh
    if not np.any(keep_mask):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    orig_idx = np.where(keep_mask)[0]
    b, c, s = boxes_xyxy[orig_idx], cls_ids[orig_idx], scores[orig_idx]
    kept = []
    for cid in np.unique(c):
        m = np.where(c == cid)[0]
        order = m[np.argsort(-s[m])]
        while len(order) > 0:
            i = order[0]
            kept.append(i)
            if len(order) == 1:
                break
            ious = box_iou_np(b[i : i + 1], b[order[1:]])[0]
            order = order[1:][ious <= iou_thresh]
    kept = np.array(kept, dtype=np.int64)
    if len(kept) > max_dets:
        kept = kept[np.argsort(-s[kept])[:max_dets]]
    return b[kept], c[kept], s[kept], orig_idx[kept]


def strong_photometric_aug(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    out = img.copy()
    out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.78, 1.25)))
    out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.75, 1.30)))
    out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.75, 1.25)))
    arr = np.asarray(out, dtype=np.float32)
    h, w, _ = arr.shape
    for _ in range(rng.randint(1, 3)):
        eh = rng.randint(max(8, h // 18), max(12, h // 8))
        ew = rng.randint(max(8, w // 18), max(12, w // 8))
        y0 = rng.randint(0, max(1, h - eh))
        x0 = rng.randint(0, max(1, w - ew))
        arr[y0 : y0 + eh, x0 : x0 + ew] = arr.mean(axis=(0, 1), keepdims=True)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def append_coco_dets(
    det_list: list,
    img_id: int,
    w: int,
    h: int,
    boxes_xyxy_norm: np.ndarray,
    cls_idx: np.ndarray,
    scores: np.ndarray,
    cat_ids: List[int],
    step_idx: int = -1,
):
    if len(boxes_xyxy_norm) == 0:
        return
    for i in range(len(boxes_xyxy_norm)):
        x1 = float(boxes_xyxy_norm[i, 0] * w)
        y1 = float(boxes_xyxy_norm[i, 1] * h)
        x2 = float(boxes_xyxy_norm[i, 2] * w)
        y2 = float(boxes_xyxy_norm[i, 3] * h)
        rec = {
            "image_id": int(img_id),
            "category_id": int(cat_ids[int(cls_idx[i])]),
            "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
            "score": float(scores[i]),
        }
        if step_idx >= 0:
            rec["_step"] = int(step_idx)
        det_list.append(rec)


# -----------------------------
# 2. Pseudo-Label Partitioning, Shift Monitoring, and EMA Scheduling
# -----------------------------
def _collapse_score(scores: np.ndarray, top_k: int = 1) -> float:
    if len(scores) == 0:
        return 0.0
    if top_k <= 1:
        return float(scores.max())
    k = min(int(top_k), len(scores))
    return float(np.mean(np.sort(scores)[-k:]))


def cross_view_nms_trizone(
    boxes_w_cxcywh: np.ndarray,
    scores_w: np.ndarray,
    boxes_f_cxcywh: np.ndarray,
    scores_f: np.ndarray,
    cfg: GeoLoopConfig,
    collapse_rho: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Two-view geometric consistency and collapse-gated tri-zone partitioning:
    1) Post-NMS cross-view matching with weighted box fusion on consistent detections.
    2) Two-pass partition with class-agnostic non-overlap guard (prevents rescuing secondary-class
       or part duplicates on top of already-confident anchors).
    3) Online semantic collapse gate rho in [0, 1]: smoothly tightens rescue/twilight thresholds
       on uncollapsed domains (preserving high Prec25 on easy/long streams) while activating full
       low-score geometric rescue under severe score collapse.
    """
    bw_xyxy = cxcywh_to_xyxy_np(boxes_w_cxcywh)
    cw = scores_w.argmax(axis=1)
    sw = scores_w.max(axis=1)
    b_w, c_w, s_w, idx_w = per_class_nms_np(bw_xyxy, cw, sw, score_thresh=0.05, iou_thresh=0.50, max_dets=300)

    bf_unflip = boxes_f_cxcywh.copy()
    bf_unflip[:, 0] = 1.0 - bf_unflip[:, 0]
    bf_xyxy = cxcywh_to_xyxy_np(bf_unflip)
    cf = scores_f.argmax(axis=1)
    sf = scores_f.max(axis=1)
    b_f, c_f, s_f, _ = per_class_nms_np(bf_xyxy, cf, sf, score_thresh=0.05, iou_thresh=0.50, max_dets=300)

    if len(b_w) == 0:
        empty_b = np.zeros((0, 4), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int64)
        empty_f = np.zeros((0,), dtype=np.float32)
        return {
            "infer_boxes_xyxy": empty_b, "infer_cls": empty_i, "infer_scores": empty_f,
            "pos_boxes_cxcywh": empty_b, "pos_cls": empty_i, "pos_weights": empty_f, "pos_qidx": empty_i,
            "ign_boxes_xyxy": empty_b, "ign_cls": empty_i,
            "neg_boxes_xyxy": empty_b, "neg_cls": empty_i, "neg_boost": empty_f,
            "mean_geo_health": 0.0, "max_score": 0.0,
        }

    max_score = _collapse_score(s_w, cfg.collapse_top_k)

    geo_iou = np.zeros(len(b_w), dtype=np.float32)
    matched_sf = np.zeros(len(b_w), dtype=np.float32)
    fused_xyxy = b_w.copy()
    if len(b_f) > 0:
        iou_mat = box_iou_np(b_w, b_f)
        same_cls = (c_w[:, None] == c_f[None, :]).astype(np.float32)
        iou_cls = iou_mat * same_cls
        best_j = iou_cls.argmax(axis=1)
        best_iou = iou_cls[np.arange(len(b_w)), best_j]
        geo_iou = best_iou
        matched_sf = np.where(best_iou > 0.0, s_f[best_j], 0.0)
        for i in range(len(b_w)):
            if best_iou[i] >= 0.50:
                wa = float(s_w[i])
                wb = float(s_f[best_j[i]])
                fused_xyxy[i] = (wa * b_w[i] + wb * b_f[best_j[i]]) / max(wa + wb, 1e-6)

    rho = float(np.clip(collapse_rho, 0.0, 1.0)) if cfg.use_collapse_gate else 1.0

    pos_b, pos_c, pos_w, pos_q = [], [], [], []
    neg_b, neg_c, neg_w = [], [], []
    health_vals = []
    anchor_boxes = []

    # Pass 1: High-confidence geometrically verified Anchor Positives & Unstable Single-View FPs
    rem_indices = []
    for i in range(len(b_w)):
        si = float(s_w[i])
        gi = float(geo_iou[i])
        if si >= cfg.tau_hi and (gi >= cfg.tau_instab or not cfg.require_anchor_geo_filter):
            pos_b.append(fused_xyxy[i])
            pos_c.append(int(c_w[i]))
            pos_w.append(1.0)
            pos_q.append(int(idx_w[i]))
            anchor_boxes.append(fused_xyxy[i])
            health_vals.append(gi)
        elif cfg.use_unstable_repulsion and si >= 0.30 and gi < cfg.tau_instab:
            neg_b.append(b_w[i])
            neg_c.append(int(c_w[i]))
            neg_w.append(1.0 + 0.8 * (1.0 - gi))
        else:
            rem_indices.append(i)

    anchor_arr = np.array(anchor_boxes, dtype=np.float32) if anchor_boxes else np.zeros((0, 4), dtype=np.float32)

    # Effective collapse gate: optional local starvation rescue on 0-anchor frames (DETR)
    if cfg.use_collapse_gate:
        eff_rho = max(rho, cfg.empty_starvation_rho) if (len(anchor_arr) == 0 and cfg.empty_starvation_rho > 0) else rho
    else:
        eff_rho = 1.0
    eff_tau_rescue = cfg.tau_hi - (cfg.tau_hi - cfg.tau_score_rescue) * eff_rho
    eff_tau_geo = cfg.tau_geo - 0.07 * eff_rho
    eff_tau_lo = 0.28 - (0.28 - cfg.tau_lo) * eff_rho
    eff_ign_geo = 0.72 - 0.20 * eff_rho

    # Pass 2: Collapse-Gated Soft Rescue & Twilight Ignore with Class-Agnostic Non-Overlap Guard & Caps
    resc_cands = []
    ign_cands = []
    if eff_rho >= 0.10:
        for i in rem_indices:
            si = float(s_w[i])
            gi = float(geo_iou[i])
            sfi = float(matched_sf[i])
            if si < eff_tau_lo:
                continue
            # Class-agnostic non-overlap guard: never rescue/mask duplicate class or part on top of an anchor
            if len(anchor_arr) > 0:
                if float(box_iou_np(b_w[i : i + 1], anchor_arr).max()) >= 0.45:
                    continue
            if (
                cfg.use_soft_rescue
                and si >= eff_tau_rescue
                and sfi >= eff_tau_rescue * 0.80
                and gi >= eff_tau_geo
            ):
                w_soft = float(np.clip(0.35 + 0.45 * eff_rho * ((gi - eff_tau_geo) / max(1.0 - eff_tau_geo, 1e-4)), 0.35, 0.80))
                resc_cands.append((si * gi, i, w_soft))
            elif cfg.use_twilight_ignore and gi >= eff_ign_geo and sfi >= eff_tau_lo * 0.80:
                ign_cands.append((si * gi, i))

    resc_cands.sort(key=lambda x: x[0], reverse=True)
    for _, i, w_soft in resc_cands[: cfg.max_rescue_per_img]:
        pos_b.append(fused_xyxy[i])
        pos_c.append(int(c_w[i]))
        pos_w.append(w_soft)
        pos_q.append(int(idx_w[i]))
        health_vals.append(float(geo_iou[i]))

    ign_cands.sort(key=lambda x: x[0], reverse=True)
    ign_cap = int(round(cfg.max_ign_per_img * eff_rho)) if eff_rho >= 0.10 else 0
    ign_b = [b_w[i] for _, i in ign_cands[:ign_cap]]
    ign_c = [int(c_w[i]) for _, i in ign_cands[:ign_cap]]

    pos_b_arr = xyxy_to_cxcywh_np(np.array(pos_b, dtype=np.float32)) if pos_b else np.zeros((0, 4), dtype=np.float32)
    return {
        "infer_boxes_xyxy": b_w,
        "infer_cls": c_w,
        "infer_scores": s_w,
        "pos_boxes_cxcywh": pos_b_arr,
        "pos_cls": np.array(pos_c, dtype=np.int64),
        "pos_weights": np.array(pos_w, dtype=np.float32),
        "pos_qidx": np.array(pos_q, dtype=np.int64),
        "ign_boxes_xyxy": np.array(ign_b, dtype=np.float32) if ign_b else np.zeros((0, 4), dtype=np.float32),
        "ign_cls": np.array(ign_c, dtype=np.int64),
        "neg_boxes_xyxy": np.array(neg_b, dtype=np.float32) if neg_b else np.zeros((0, 4), dtype=np.float32),
        "neg_cls": np.array(neg_c, dtype=np.int64),
        "neg_boost": np.array(neg_w, dtype=np.float32),
        "mean_geo_health": float(np.mean(health_vals)) if health_vals else 0.0,
        "max_score": max_score,
    }


def hungarian_trizone_detection_loss(
    pred_logits: torch.Tensor,
    pred_boxes_cxcywh: torch.Tensor,
    pos_boxes_cxcywh: np.ndarray,
    pos_cls: np.ndarray,
    pos_weights: np.ndarray,
    ign_boxes_xyxy: Optional[np.ndarray] = None,
    ign_cls: Optional[np.ndarray] = None,
    neg_boxes_xyxy: Optional[np.ndarray] = None,
    neg_cls: Optional[np.ndarray] = None,
    neg_boost: Optional[np.ndarray] = None,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    rescue_box_mode: str = "shared",
    balance_background: bool = False,
) -> torch.Tensor:
    """1-to-1 Hungarian Tri-Zone GDTS loss for DETR-family open-vocabulary detectors (Grounding DINO)."""
    device = pred_logits.device
    Q, C = pred_logits.shape
    pred_logits_f = pred_logits.float()
    pred_boxes_f = pred_boxes_cxcywh.float()
    M = len(pos_cls)
    if M == 0:
        return pred_logits_f.sum() * 0.0

    tgt_boxes = torch.as_tensor(pos_boxes_cxcywh, dtype=torch.float32, device=device)
    tgt_cls = torch.as_tensor(pos_cls, dtype=torch.long, device=device)
    tgt_w = torch.as_tensor(pos_weights, dtype=torch.float32, device=device)

    with torch.no_grad():
        probs = pred_logits_f.sigmoid()
        p_t = probs[:, tgt_cls].clamp(1e-6, 1.0 - 1e-6)
        cost_pos = focal_alpha * ((1.0 - p_t) ** focal_gamma) * (-torch.log(p_t))
        cost_neg = (1.0 - focal_alpha) * (p_t ** focal_gamma) * (-torch.log(1.0 - p_t))
        cost_cls = cost_pos - cost_neg
        cost_l1 = torch.cdist(pred_boxes_f, tgt_boxes, p=1)
        _, giou = box_iou_giou_torch(cxcywh_to_xyxy_torch(pred_boxes_f), cxcywh_to_xyxy_torch(tgt_boxes))
        cost_mat = (2.0 * cost_cls + 5.0 * cost_l1 + 2.0 * (-giou)).cpu().numpy()
        cost_mat = np.nan_to_num(cost_mat, nan=1e4, posinf=1e4, neginf=-1e4)
        row_ind, col_ind = linear_sum_assignment(cost_mat)

    row_t = torch.as_tensor(row_ind, dtype=torch.long, device=device)
    col_t = torch.as_tensor(col_ind, dtype=torch.long, device=device)
    matched_cls = tgt_cls[col_t]
    matched_w = tgt_w[col_t]

    cls_target = torch.zeros((Q, C), dtype=torch.float32, device=device)
    cls_weight = torch.ones((Q, C), dtype=torch.float32, device=device)
    cls_target[row_t, matched_cls] = 1.0
    cls_weight[row_t, matched_cls] = matched_w

    pred_xyxy = cxcywh_to_xyxy_torch(pred_boxes_f.detach())
    if ign_boxes_xyxy is not None and len(ign_boxes_xyxy) > 0:
        ib = torch.as_tensor(ign_boxes_xyxy, dtype=torch.float32, device=device)
        ic = torch.as_tensor(ign_cls, dtype=torch.long, device=device)
        iou_ign, _ = box_iou_giou_torch(pred_xyxy, ib)
        for j in range(len(ic)):
            m_ign = (iou_ign[:, j] >= 0.40) & (cls_target[:, ic[j]] < 0.5)
            cls_weight[m_ign, ic[j]] = 0.0

    if neg_boxes_xyxy is not None and len(neg_boxes_xyxy) > 0:
        nb = torch.as_tensor(neg_boxes_xyxy, dtype=torch.float32, device=device)
        nc = torch.as_tensor(neg_cls, dtype=torch.long, device=device)
        nw = torch.as_tensor(neg_boost, dtype=torch.float32, device=device)
        iou_neg, _ = box_iou_giou_torch(pred_xyxy, nb)
        for j in range(len(nc)):
            m_neg = (iou_neg[:, j] >= 0.45) & (cls_target[:, nc[j]] < 0.5)
            cls_weight[m_neg, nc[j]] = torch.maximum(cls_weight[m_neg, nc[j]], nw[j])

    p_sig = pred_logits_f.sigmoid()
    bce = F.binary_cross_entropy_with_logits(pred_logits_f, cls_target, reduction="none")
    pt = cls_target * p_sig + (1.0 - cls_target) * (1.0 - p_sig)
    alpha_t = cls_target * focal_alpha + (1.0 - cls_target) * (1.0 - focal_alpha)
    focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** focal_gamma) * bce
    denom = float(matched_w.sum().item()) + 1e-4
    if balance_background:
        # Limit negative mass when fractional positives shrink the normalizer.
        cls_weight = torch.where(cls_target == 0, cls_weight * matched_w.mean(), cls_weight)
    loss_cls = (focal * cls_weight).sum() / denom

    p_box = pred_boxes_f[row_t]
    t_box = tgt_boxes[col_t]
    # Freeze the assignment and normalizer, attenuate only rescued regression gradients.
    box_w = matched_w
    if rescue_box_mode != "shared":
        with torch.no_grad():
            if rescue_box_mode == "agreement":
                overlap, _ = box_iou_giou_torch(cxcywh_to_xyxy_torch(p_box), cxcywh_to_xyxy_torch(t_box))
                factor = overlap.diag().clamp(0, 1)
            elif rescue_box_mode == "cls_only":
                factor = torch.zeros_like(matched_w)
            elif rescue_box_mode == "half":
                factor = torch.full_like(matched_w, 0.5)
            else:
                raise ValueError(rescue_box_mode)
            box_w = torch.where(matched_w < 0.99, matched_w * factor, matched_w)
    loss_l1 = (F.l1_loss(p_box, t_box, reduction="none").sum(dim=-1) * box_w).sum() / denom
    _, giou_m = box_iou_giou_torch(cxcywh_to_xyxy_torch(p_box), cxcywh_to_xyxy_torch(t_box))
    loss_giou = ((1.0 - giou_m.diag()) * box_w).sum() / denom
    return 2.0 * loss_cls + 5.0 * loss_l1 + 2.0 * loss_giou


def sovp_orthogonal_loss(
    v_student: torch.Tensor,
    v_ref: torch.Tensor,
    text_act: torch.Tensor,
    top_indices: torch.Tensor,
) -> torch.Tensor:
    """Orthogonal complement visual-embedding regularization loss."""
    if text_act is None or text_act.numel() == 0 or len(top_indices) == 0:
        return v_student.sum() * 0.0
    vs = F.normalize(v_student.float()[top_indices], dim=-1)
    vr = F.normalize(v_ref.detach().float()[top_indices], dim=-1)
    dv = vs - vr
    with torch.no_grad():
        T_mat = F.normalize(text_act.detach().float(), dim=-1).T
        U, _ = torch.linalg.qr(T_mat, mode="reduced")
    dv_perp = dv - (dv @ U) @ U.T
    return (dv_perp.pow(2).sum(dim=-1)).mean()


def sovp_orthogonal_loss_paired(
    v_s_sub: torch.Tensor,
    v_r_sub: torch.Tensor,
    text_act: torch.Tensor,
    full_feature_distill: bool = False,
) -> torch.Tensor:
    """Spatial-IoU paired SOVP orthogonal complement drift anchor (or full-feature distillation control)."""
    if len(v_s_sub) == 0:
        return v_s_sub.sum() * 0.0
    vs = F.normalize(v_s_sub.float(), dim=-1)
    vr = F.normalize(v_r_sub.detach().float(), dim=-1)
    dv = vs - vr
    if full_feature_distill:
        return (dv.pow(2).sum(dim=-1)).mean()
    if text_act is None or text_act.numel() == 0:
        return v_s_sub.sum() * 0.0
    with torch.no_grad():
        T_mat = F.normalize(text_act.detach().float(), dim=-1).T
        U, _ = torch.linalg.qr(T_mat, mode="reduced")
    dv_perp = dv - (dv @ U) @ U.T
    return (dv_perp.pow(2).sum(dim=-1)).mean()


def compute_desa_dynamic_ema(
    n_kept: int,
    s_bar: float,
    d_t: float,
    m_max_boxes: float = 300.0,
    m_min_asym: float = 0.9990,
    delta_min: float = 0.0060,
    lam_min: float = 0.036,
    m_max_asym: float = 0.9996,
    delta_max: float = 0.0016,
    lam_max: float = 0.021,
    eps: float = 1e-6,
) -> Tuple[float, float, float, float]:
    """
    Exact official DESA-TTA (Belal et al., arXiv:2609.01795 Eq. 4-6; imatif17/DESA-TTA)
    dynamic teacher EMA coefficient from RETAINED pseudo-label count M_t = n_kept (> 0),
    mean retained confidence s_bar, and normalized L1 teacher drift d_t.
    Returns (r_t, m_lo, m_hi, m_t).
    """
    g_min = (d_t ** 2) / (d_t ** 2 + lam_min ** 2)
    g_max = (d_t ** 2) / (d_t ** 2 + lam_max ** 2)
    m_lo = m_min_asym - delta_min * (1.0 - g_min)
    m_hi = m_max_asym - delta_max * (1.0 - g_max)
    density = min(max(float(n_kept) / float(m_max_boxes), 0.0), 1.0)
    score_risk = -math.log(max(min(float(s_bar), 1.0), eps))
    r_t = min(max(density * score_risk, 0.0), 1.0)
    m_t = m_hi - (m_hi - m_lo) * r_t
    return r_t, m_lo, m_hi, m_t


def extract_domain_stat(img_pil: Image.Image) -> np.ndarray:
    """Backbone-agnostic 18-dim multi-scale photometric & spectral domain descriptor (<0.4 ms/img)."""
    small = img_pil.resize((128, 128), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    rgb_mu = arr.mean(axis=(0, 1))
    rgb_sd = arr.std(axis=(0, 1))

    dark = arr.min(axis=2)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    q_dark10, q_dark90 = np.percentile(dark, [10.0, 90.0])
    q_lum10, q_lum90 = np.percentile(lum, [10.0, 90.0])

    gx = lum[:, 2:] - lum[:, :-2]
    gy = lum[2:, :] - lum[:-2, :]
    grad_e = float(np.log1p(100.0 * np.mean(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2)))
    lap1 = lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:] - 4.0 * lum[1:-1, 1:-1]
    lap1_e = float(np.log1p(200.0 * np.mean(lap1 ** 2)))

    lum2 = 0.25 * (lum[0::2, 0::2] + lum[0::2, 1::2] + lum[1::2, 0::2] + lum[1::2, 1::2])
    lap2 = lum2[:-2, 1:-1] + lum2[2:, 1:-1] + lum2[1:-1, :-2] + lum2[1:-1, 2:] - 4.0 * lum2[1:-1, 1:-1]
    lap2_e = float(np.log1p(200.0 * np.mean(lap2 ** 2)))
    hf_ratio = float(lap1_e - lap2_e)

    cmax = arr.max(axis=2)
    sat = (cmax - dark) / np.maximum(cmax, 1e-4)
    rg = arr[:, :, 0] - arr[:, :, 1]
    by = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]

    return np.array([
        rgb_mu[0], rgb_mu[1], rgb_mu[2],
        rgb_sd[0], rgb_sd[1], rgb_sd[2],
        q_dark10, q_dark90, q_lum10, q_lum90,
        grad_e, lap1_e, lap2_e, hf_ratio,
        float(sat.mean()), float(sat.std()), float(rg.std()), float(by.std()),
    ], dtype=np.float32)


class CLISSController:
    """Diagonal-standardized dual-window photometric shift and EMA controller."""
    def __init__(self, cfg: GeoLoopConfig):
        self.cfg = cfg
        self.fast_stat: Optional[np.ndarray] = None
        self.slow_stat: Optional[np.ndarray] = None
        self.slow_var: Optional[np.ndarray] = None
        self.ema_dev: float = 0.35
        self.step_count: int = 0
        self.consec_high: int = 0
        self.last_shift_step: int = -999
        self.shift_events: List[int] = []
        self.z_trace: List[float] = []
        self.ema_max_s: Optional[float] = None

    def get_collapse_rho(self) -> float:
        """Label-free online semantic collapse indicator rho in [0, 1] from per-frame peak score EMA."""
        if not self.cfg.use_collapse_gate:
            return 1.0
        if self.ema_max_s is None:
            return 0.85 if self.cfg.tau_cal > 0.75 else 0.35
        return float(np.clip((self.cfg.tau_cal - self.ema_max_s) / 0.26, 0.0, 1.0))

    def update_max_score(self, max_score: float):
        if self.ema_max_s is None:
            self.ema_max_s = float(max_score)
        else:
            self.ema_max_s = 0.92 * self.ema_max_s + 0.08 * float(max_score)

    def step(
        self,
        feat_stat: Optional[np.ndarray],
        geo_health: float,
        student_drift: float = 0.0,
        teacher_drift: float = 0.0,
    ) -> Tuple[float, float, float]:
        self.step_count += 1
        shift_gate = 0.0
        z_t = 0.0
        if self.cfg.oracle_shift_steps:
            if self.step_count in self.cfg.oracle_shift_steps:
                shift_gate = 1.0
                self.shift_events.append(self.step_count)
                self.last_shift_step = self.step_count
                self.ema_max_s = None
        elif feat_stat is not None and self.cfg.use_cliss_shift:
            x = np.asarray(feat_stat, dtype=np.float64)
            if self.fast_stat is None:
                self.fast_stat = x.copy()
                self.slow_stat = x.copy()
                self.slow_var = np.ones_like(x) * 0.04
                self.ema_dev = 0.35
            else:
                std = np.sqrt(np.maximum(self.slow_var, 1e-4))
                capped_diff = np.clip(x - self.slow_stat, -3.5 * std, 3.5 * std)
                x_cap = self.slow_stat + capped_diff
                self.fast_stat = 0.80 * self.fast_stat + 0.20 * x_cap
                dist = float(np.sqrt(np.mean(((self.fast_stat - self.slow_stat) / std) ** 2)))
                z_t = dist / max(self.ema_dev, 0.12)

                if self.step_count > 30 and (self.step_count - self.last_shift_step) >= self.cfg.cooldown:
                    if z_t > self.cfg.tau_z:
                        self.consec_high += 1
                    else:
                        self.consec_high = 0
                    if self.consec_high >= self.cfg.persist_k:
                        shift_gate = 1.0 / (1.0 + math.exp(-3.5 * (z_t - self.cfg.tau_z)))
                        if shift_gate > 0.50:
                            self.shift_events.append(self.step_count)
                            self.last_shift_step = self.step_count
                            self.consec_high = 0
                            self.slow_stat = self.fast_stat.copy()
                            self.ema_dev = 0.35
                            self.ema_max_s = None  # Re-estimate semantic collapse cleanly on the new domain

                in_warmup = (self.step_count <= 30) or (0 < (self.step_count - self.last_shift_step) <= 20)
                beta_s = 0.10 if in_warmup else 0.02
                if shift_gate <= 0.50:
                    self.slow_stat = (1.0 - beta_s) * self.slow_stat + beta_s * x_cap
                    sq_err = (x_cap - self.slow_stat) ** 2
                    self.slow_var = (1.0 - beta_s) * self.slow_var + beta_s * np.maximum(sq_err, 1e-4)
                    if self.step_count > 10 and (self.step_count - self.last_shift_step) > 10:
                        self.ema_dev = 0.94 * self.ema_dev + 0.06 * min(dist, 2.0 * self.ema_dev)

        self.z_trace.append(round(float(z_t), 3))
        post_shift_boost = math.exp(-(self.step_count - self.last_shift_step) / 18.0) if self.last_shift_step > 0 else 0.0
        unhealthy = float(np.clip(1.0 - geo_health, 0.0, 1.0))
        drift_term = self.cfg.alpha_drift * (student_drift ** 2) / (student_drift ** 2 + 0.07 ** 2)
        if self.cfg.disable_anchoring:
            alpha_t = 0.0
        else:
            alpha_t = float(np.clip(self.cfg.alpha_base + drift_term + self.cfg.alpha_shift * shift_gate, 0.001, 0.25))
        g_t = (teacher_drift ** 2) / (teacher_drift ** 2 + self.cfg.d0_t ** 2)
        m_steady = self.cfg.m_lo + (self.cfg.m_hi - self.cfg.m_lo) * g_t
        m_t = float(np.clip(m_steady + self.cfg.dm_cons * unhealthy - self.cfg.dm_shift * max(shift_gate, post_shift_boost), self.cfg.m_floor, self.cfg.m_ceil))
        return alpha_t, m_t, shift_gate


# -----------------------------
# 3. Shared Parameter Helpers & RGSE Runner
# -----------------------------
def get_named_param_map(model: nn.Module, names: List[str]) -> Dict[str, nn.Parameter]:
    nmap = dict(model.named_parameters())
    return {n: nmap[n] for n in names}


def restore_norm_params(param_map: Dict[str, nn.Parameter], source_state: Dict[str, torch.Tensor]):
    with torch.no_grad():
        for n, p in param_map.items():
            p.copy_(source_state[n])


def apply_source_anchoring(param_map: Dict[str, nn.Parameter], source_state: Dict[str, torch.Tensor], alpha: float):
    with torch.no_grad():
        for n, p in param_map.items():
            p.mul_(1.0 - alpha).add_(source_state[n], alpha=alpha)


def update_ema_teacher(teacher_map: Dict[str, nn.Parameter], student_map: Dict[str, nn.Parameter], m: float):
    with torch.no_grad():
        for n in teacher_map:
            teacher_map[n].mul_(m).add_(student_map[n].detach(), alpha=(1.0 - m))


def compute_normalized_l1_drift(param_map: Dict[str, nn.Parameter], source_state: Dict[str, torch.Tensor], eps: float = 1e-6) -> float:
    total = 0.0
    for n, p in param_map.items():
        s0 = source_state[n]
        total += float((p.detach() - s0).abs().sum().item()) / max(float(s0.abs().sum().item()), eps)
    return total / max(len(param_map), 1)


def configure_gdino_norm_params(model: nn.Module) -> Tuple[List[str], List[nn.Parameter], Dict[str, torch.Tensor]]:
    for p in model.parameters():
        p.requires_grad_(False)
    names, params, source_state = [], [], {}
    for mname, mod in model.named_modules():
        if isinstance(mod, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)):
            if "text_backbone" in mname or "text_model" in mname:
                continue
            for pname, p in mod.named_parameters(recurse=False):
                full = f"{mname}.{pname}" if mname else pname
                p.requires_grad_(True)
                names.append(full)
                params.append(p)
                source_state[full] = p.detach().clone()
    return names, params, source_state


def build_class_token_spans(tokenizer, class_names: List[str]):
    prompt = " ".join([f"{c.lower()}." for c in class_names])
    enc = tokenizer(prompt, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc["offset_mapping"][0].tolist()
    spans = []
    cursor = 0
    for c in class_names:
        sub = f"{c.lower()}."
        start_char = prompt.find(sub, cursor)
        end_char = start_char + len(c)
        cursor = start_char + len(sub)
        tok_ids = [idx for idx, (s, e) in enumerate(offsets) if e > s and not (e <= start_char or s >= end_char)]
        spans.append(tok_ids)
    return prompt, spans


def reduce_logits_by_spans(logits_seq: torch.Tensor, spans: List[List[int]]) -> torch.Tensor:
    cols = []
    for tok_ids in spans:
        cols.append(logits_seq[..., tok_ids[0]] if len(tok_ids) == 1 else logits_seq[..., tok_ids].amax(dim=-1))
    return torch.stack(cols, dim=-1)


def pool_text_embeddings_by_spans(text_seq: Optional[torch.Tensor], spans: List[List[int]]) -> Optional[torch.Tensor]:
    if text_seq is None:
        return None
    return torch.stack([text_seq[tok_ids].mean(dim=0) for tok_ids in spans], dim=0)


class RGSERunner:
    """Training-free RGSE (Zhou et al., arXiv:2605.04531) unified across Grounding DINO & YOLO-World."""
    def __init__(self, num_classes: int, N: int = 32, sigma: float = 0.05, alpha: float = 0.25, m_max: int = 20, tau_base: float = 0.25, seed: int = 42):
        self.num_classes = num_classes
        self.N = N
        self.sigma = sigma
        self.alpha = alpha
        self.m_max = m_max
        self.tau_base = tau_base
        self.rng = torch.Generator().manual_seed(seed)
        self.global_T: Dict[int, torch.Tensor] = {}
        self.counts: Dict[int, int] = {}
        self.memory: Dict[int, List[torch.Tensor]] = {k: [] for k in range(num_classes)}

    @torch.no_grad()
    def refine_scores(
        self,
        logits_mat: torch.Tensor,   # (Q, C)
        boxes_cxcywh: np.ndarray,   # (Q, 4)
        v_feats: Optional[torch.Tensor],   # (Q, D)
        t_orig_raw: Optional[torch.Tensor],  # (C, D)
        device: torch.device,
    ):
        scores_init = logits_mat.sigmoid()
        if v_feats is None or t_orig_raw is None:
            sc_np = scores_init.cpu().numpy()
            return per_class_nms_np(cxcywh_to_xyxy_np(boxes_cxcywh), sc_np.argmax(axis=1), sc_np.max(axis=1), 0.05, 0.50)[:3]

        # Sub-select top-900 candidate anchors when Q is dense (e.g., YOLO-World 8400) for speed
        if logits_mat.shape[0] > 900:
            top_idx = torch.topk(scores_init.max(dim=-1).values, k=900).indices
            logits_sub = logits_mat[top_idx]
            scores_sub = scores_init[top_idx]
            boxes_sub = boxes_cxcywh[top_idx.cpu().numpy()]
            v_norm = F.normalize(v_feats[top_idx].float(), dim=-1)
        else:
            logits_sub, scores_sub, boxes_sub = logits_mat, scores_init, boxes_cxcywh
            v_norm = F.normalize(v_feats.float(), dim=-1)

        t_orig = F.normalize(t_orig_raw.float(), dim=-1)
        max_s, pred_c = scores_sub.max(dim=-1)
        high_idx = torch.where(max_s >= 0.20)[0]

        for k in range(self.num_classes):
            k_mask = high_idx[pred_c[high_idx] == k] if len(high_idx) > 0 else torch.zeros((0,), dtype=torch.long, device=device)
            if len(k_mask) == 0 or float(scores_sub[k_mask, k].max().item()) < self.tau_base:
                continue
            tk = t_orig[k]
            noise = torch.randn((self.N, tk.shape[0]), generator=self.rng, dtype=torch.float32).to(device) * self.sigma
            cands = F.normalize(tk.unsqueeze(0) + noise, dim=-1)
            vk = v_norm[k_mask]
            r_cur = (cands @ vk.T).mean(dim=1)
            r_base = float((tk @ vk.T).mean().item())
            if len(self.memory[k]) > 0:
                vh = torch.stack(self.memory[k], dim=0).to(device)
                r_cur = r_cur + self.alpha * (cands @ vh.T).mean(dim=1)
                r_base = r_base + self.alpha * float((tk @ vh.T).mean().item())
            surv = r_cur > r_base
            if surv.any():
                all_r = torch.cat([torch.tensor([r_base], device=device), r_cur[surv]])
                w = F.softmax(all_r, dim=0)
                t_ref = F.normalize(w[0] * tk + (w[1:, None] * cands[surv]).sum(dim=0), dim=-1)
            else:
                t_ref = tk
            nk = self.counts.get(k, 0)
            self.global_T[k] = t_ref.detach().clone() if nk == 0 else F.normalize((nk * self.global_T[k] + t_ref) / (nk + 1), dim=-1).detach().clone()
            self.counts[k] = nk + 1

        T_hat = t_orig.clone()
        for k, tk_bar in self.global_T.items():
            if k < len(T_hat):
                T_hat[k] = tk_bar
        delta_sim = (v_norm @ (T_hat - t_orig).T) * 5.0
        scores_ref = (logits_sub + delta_sim).sigmoid()

        max_sr, pred_cr = scores_ref.max(dim=-1)
        for q_i in torch.where(max_sr >= 0.30)[0].tolist():
            ck = int(pred_cr[q_i].item())
            vm = v_norm[q_i].detach().cpu()
            if len(self.memory[ck]) < self.m_max:
                self.memory[ck].append(vm)
            else:
                ref_t = self.global_T.get(ck, t_orig[ck]).cpu()
                sims = [float((e @ ref_t).item()) for e in self.memory[ck]]
                min_i = int(np.argmin(sims))
                if float((vm @ ref_t).item()) > sims[min_i]:
                    self.memory[ck][min_i] = vm

        sc_np = scores_ref.cpu().numpy()
        return per_class_nms_np(cxcywh_to_xyxy_np(boxes_sub), sc_np.argmax(axis=1), sc_np.max(axis=1), 0.05, 0.50)[:3]


def _vlod_iwe_entropy_loss(cls_logits: torch.Tensor, boxes_cxcywh: torch.Tensor) -> Optional[torch.Tensor]:
    """Faithful VLOD-TTA IoU-Weighted Entropy (IWE) over dense/sparse proposals."""
    probs = cls_logits.float().sigmoid()
    max_p, pred_c = probs.max(dim=-1)
    cand_mask = max_p >= 0.05
    if cand_mask.sum() == 0:
        return None
    cand_idx = torch.where(cand_mask)[0]
    if len(cand_idx) > 400:
        top_sub = torch.topk(max_p[cand_idx], k=400).indices
        cand_idx = cand_idx[top_sub]
    b_xyxy = cxcywh_to_xyxy_torch(boxes_cxcywh.detach().float()[cand_idx])
    c_sub = pred_c[cand_idx]
    with torch.no_grad():
        iou_m, _ = box_iou_giou_torch(b_xyxy, b_xyxy)
        adj = ((iou_m >= 0.5) & (c_sub[:, None] == c_sub[None, :])).cpu().numpy()
        n_c = len(cand_idx)
        visited = np.zeros(n_c, dtype=bool)
        comp_sizes = np.ones(n_c, dtype=np.float32)
        for i in range(n_c):
            if visited[i]:
                continue
            stack, comp = [i], []
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.where(adj[u])[0]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
            for u in comp:
                comp_sizes[u] = float(len(comp))
        weights = torch.as_tensor(comp_sizes, device=cls_logits.device, dtype=torch.float32)
        weights = weights / weights.sum().clamp(min=1e-6)
    p_cand = probs[cand_idx].clamp(1e-6, 1.0 - 1e-6)
    ent = -(p_cand * torch.log(p_cand) + (1.0 - p_cand) * torch.log(1.0 - p_cand)).mean(dim=-1)
    return (weights * ent).sum()


# -----------------------------
# 4. Unified Stream Runners (Grounding DINO & YOLO-World)
# -----------------------------
def run_gdino_stream(
    method: str,
    base_model: nn.Module,
    processor,
    stream_items: List[Tuple[int, str, str, int]],  # (img_id, img_path, corruption, severity)
    cat_names: List[str],
    cat_ids: List[int],
    device: torch.device,
    cfg: GeoLoopConfig,
    seed: int = 42,
    step_callback=None,
):
    prompt, spans = build_class_token_spans(processor.tokenizer, cat_names)
    rng = np.random.RandomState(seed)

    teacher = copy.deepcopy(base_model).to(device).eval()
    norm_names, _, source_state = configure_gdino_norm_params(teacher)
    teacher_map = get_named_param_map(teacher, norm_names)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = student_map = opt = rgse = controller = source_ref_model = None
    torch_rng = torch.Generator(device=device).manual_seed(int(seed))
    if method in ("VLOD_TTA", "DESA_TTA", "GeoLoop_TTA", "Tent_Norm", "MT_Fixed", "CoTTA_Lite"):
        student = copy.deepcopy(base_model).to(device)
        s_names, s_params, _ = configure_gdino_norm_params(student)
        assert s_names == norm_names
        student_map = get_named_param_map(student, norm_names)
        if method in ("DESA_TTA", "GeoLoop_TTA", "MT_Fixed", "CoTTA_Lite"):
            opt = torch.optim.AdamW(s_params, lr=cfg.lr, weight_decay=0.0)
        elif method == "Tent_Norm":
            opt = torch.optim.AdamW(s_params, lr=cfg.tent_lr, weight_decay=0.0)
            teacher.cpu()  # Free ~1.2 GB VRAM during single-model Tent adaptation
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if method == "RGSE":
        rgse = RGSERunner(num_classes=len(cat_names), seed=seed)
    if method == "GeoLoop_TTA":
        controller = CLISSController(cfg)
        if cfg.use_sovp and cfg.sovp_use_source_ref:
            source_ref_model = copy.deepcopy(base_model).to(device).eval()
            for p in source_ref_model.parameters():
                p.requires_grad_(False)

    detections = []
    t0 = time.time()
    skipped_steps = rescued_count = ign_count = flip_steps = updates_done = 0

    pending = 1.0
    for step_idx, (img_id, img_path, cond, sev) in enumerate(stream_items):
        frame_seed = int(seed)*100000 + step_idx
        rng = np.random.RandomState(frame_seed)
        torch.manual_seed(frame_seed)
        raw_img = Image.open(img_path).convert("RGB")
        w, h = raw_img.size
        img_weak = apply_corruption(raw_img, cond, severity=sev, seed=seed + step_idx * 17)
        step_meta = {"rho_t": 0.0, "alpha_t": 0.0, "m_t": 1.0}

        if method == "ZeroShot":
            inputs = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = teacher(**inputs)
                sc = reduce_logits_by_spans(out.logits, spans)[0].float().sigmoid().cpu().numpy()
                bx = out.pred_boxes[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx), sc.argmax(axis=1), sc.max(axis=1), 0.05, 0.50)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "VLOD_TTA":
            restore_norm_params(student_map, source_state)
            # Fair official VLOD-TTA episodic entropy lr (avoid blowing up BN affine on 1-step entropy at 6e-3)
            opt_ep = torch.optim.AdamW([student_map[n] for n in norm_names], lr=min(cfg.lr, 3e-4), weight_decay=0.0)
            inputs = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            student.train()
            opt_ep.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = student(**inputs)
                cls_logits = reduce_logits_by_spans(out.logits, spans)[0]
                boxes_cxcywh = out.pred_boxes[0]
            loss_ent = _vlod_iwe_entropy_loss(cls_logits, boxes_cxcywh)
            if loss_ent is not None and torch.isfinite(loss_ent):
                loss_ent.backward()
                torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                opt_ep.step()
            student.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out2 = student(**inputs)
                sc2 = reduce_logits_by_spans(out2.logits, spans)[0].float().sigmoid().cpu().numpy()
                bx2 = out2.pred_boxes[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx2), sc2.argmax(axis=1), sc2.max(axis=1), 0.05, 0.50)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "RGSE":
            inputs = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = teacher(**inputs)
            logits_mat = reduce_logits_by_spans(out.logits, spans)[0].float()
            bx_np = out.pred_boxes[0].float().cpu().numpy()
            v_f = getattr(out, "last_hidden_state", None)
            t_s = getattr(out, "encoder_last_hidden_state_text", None)
            t_orig = pool_text_embeddings_by_spans(t_s[0].float(), spans) if t_s is not None else None
            b_nms, c_nms, s_nms = rgse.refine_scores(logits_mat, bx_np, v_f[0] if v_f is not None else None, t_orig, device)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "Tent_Norm":
            # Classic continual Tent (Wang et al., ICLR 2021): online entropy minimization on Norm affine params, no reset
            inputs_w = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            student.eval()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out_s = student(**inputs_w)
                cls_logits = reduce_logits_by_spans(out_s.logits, spans)[0]
                bx_s = out_s.pred_boxes[0].detach().float().cpu().numpy()
            probs = cls_logits.float().sigmoid()
            sc_np = probs.detach().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_s), sc_np.argmax(axis=1), sc_np.max(axis=1), 0.05, 0.50)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

            max_p = probs.max(dim=-1).values
            cand_idx = torch.where(max_p >= 0.05)[0]
            if len(cand_idx) == 0:
                skipped_steps += 1
            else:
                if len(cand_idx) > 400:
                    cand_idx = cand_idx[torch.topk(max_p[cand_idx], k=400).indices]
                p_cand = probs[cand_idx].clamp(1e-6, 1.0 - 1e-6)
                loss_ent = -(p_cand * torch.log(p_cand) + (1.0 - p_cand) * torch.log(1.0 - p_cand)).mean()
                if torch.isfinite(loss_ent):
                    loss_ent.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()
                    updates_done += 1
                else:
                    skipped_steps += 1
                del p_cand, loss_ent
            del out_s, cls_logits, probs, max_p, cand_idx, inputs_w
            if device.type == "cuda" and (step_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()
            d_s = compute_normalized_l1_drift(student_map, source_state)
            step_meta = {"rho_t": 0.0, "alpha_t": 0.0, "m_t": 0.0, "d_s": d_s, "d_t": d_s, "n_cand": int(len(s_nms))}

        elif method in ("MT_Fixed", "CoTTA_Lite"):
            # Standard fixed-EMA Mean-Teacher (MT_Fixed) and CoTTA stochastic-restoration MT (CoTTA_Lite)
            inputs_w = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out_t = teacher(**inputs_w)
                sc_t = reduce_logits_by_spans(out_t.logits, spans)[0].float().sigmoid().cpu().numpy()
                bx_t = out_t.pred_boxes[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_t), sc_t.argmax(axis=1), sc_t.max(axis=1), 0.05, 0.50)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

            keep_pl = s_nms >= 0.40
            if not np.any(keep_pl):
                skipped_steps += 1
            else:
                updates_done += 1
                pl_boxes = xyxy_to_cxcywh_np(b_nms[keep_pl])
                pl_cls = c_nms[keep_pl]
                pl_w = np.ones(len(pl_cls), dtype=np.float32)
                img_strong = strong_photometric_aug(img_weak, rng)
                inputs_s = processor(images=img_strong, text=prompt, return_tensors="pt").to(device)
                student.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out_s = student(**inputs_s)
                    logits_s = reduce_logits_by_spans(out_s.logits, spans)[0]
                    boxes_s = out_s.pred_boxes[0]
                loss = hungarian_trizone_detection_loss(logits_s, boxes_s, pl_boxes, pl_cls, pl_w)
                if not torch.isfinite(loss): raise FloatingPointError(f"loss at {step_idx}")
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()

                if method == "CoTTA_Lite" and cfg.cotta_restore_p > 0.0:
                    with torch.no_grad():
                        for n, p in student_map.items():
                            rmask = torch.rand(p.shape, device=p.device, generator=torch_rng) < cfg.cotta_restore_p
                            if rmask.any():
                                p[rmask] = source_state[n][rmask]

                m_t = float(cfg.mt_fixed_ema)
                update_ema_teacher(teacher_map, student_map, m_t)
                d_s = compute_normalized_l1_drift(student_map, source_state)
                d_t = compute_normalized_l1_drift(teacher_map, source_state)
                step_meta = {
                    "rho_t": 0.0, "alpha_t": 0.0, "m_t": m_t,
                    "d_s": d_s, "d_t": d_t,
                    "n_cand": int(len(s_nms)), "n_kept": int(keep_pl.sum()),
                }

        elif method == "DESA_TTA":
            inputs_w = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out_t = teacher(**inputs_w)
                sc_t = reduce_logits_by_spans(out_t.logits, spans)[0].float().sigmoid().cpu().numpy()
                bx_t = out_t.pred_boxes[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_t), sc_t.argmax(axis=1), sc_t.max(axis=1), 0.05, 0.50)
            append_coco_dets(detections, img_id, w, h, b_nms, c_nms, s_nms, cat_ids, step_idx=step_idx)

            keep_pl = s_nms >= 0.40
            if not np.any(keep_pl):
                skipped_steps += 1
            else:
                updates_done += 1
                pl_boxes = xyxy_to_cxcywh_np(b_nms[keep_pl])
                pl_cls = c_nms[keep_pl]
                pl_w = np.ones(len(pl_cls), dtype=np.float32)
                img_strong = strong_photometric_aug(img_weak, rng)
                inputs_s = processor(images=img_strong, text=prompt, return_tensors="pt").to(device)
                student.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out_s = student(**inputs_s)
                    logits_s = reduce_logits_by_spans(out_s.logits, spans)[0]
                    boxes_s = out_s.pred_boxes[0]
                loss = hungarian_trizone_detection_loss(logits_s, boxes_s, pl_boxes, pl_cls, pl_w)
                if not torch.isfinite(loss): raise FloatingPointError(f"loss at {step_idx}")
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()

                d_s = compute_normalized_l1_drift(student_map, source_state)
                alpha_t = 0.035 * (d_s ** 2) / (d_s ** 2 + 0.07 ** 2)
                apply_source_anchoring(student_map, source_state, alpha_t)
                d_t = compute_normalized_l1_drift(teacher_map, source_state)
                n_kept = int(keep_pl.sum())
                n_used = len(keep_pl) if cfg.desa_use_candidate_count else n_kept
                s_bar = float(np.clip(s_nms[keep_pl].mean(), 1e-6, 1.0))
                r_t, _, _, m_t = compute_desa_dynamic_ema(
                    n_used, s_bar, d_t,
                    m_min_asym=cfg.desa_m_min_asym,
                    m_max_asym=cfg.desa_m_max_asym,
                )
                if cfg.tag == "matched2":
                    m_t = max(0.93, m_t*m_t)
                update_ema_teacher(teacher_map, student_map, m_t)
                step_meta = {
                    "rho_t": 0.0, "alpha_t": alpha_t, "m_t": m_t,
                    "r_t": r_t, "d_s": d_s, "d_t": d_t,
                    "n_cand": int(len(s_nms)), "n_kept": n_kept, "s_bar": s_bar,
                }

        elif method == "GeoLoop_TTA":
            feat_stat = extract_domain_stat(img_weak)
            rho_t = controller.get_collapse_rho()
            use_dual = (not cfg.disable_dual_view) and (not cfg.conf_only_trizone)
            if use_dual and (cfg.fast_skip_flip_rho > 0.0 or cfg.fast_flip_stride > 1):
                if step_idx >= 15 and ((rho_t < cfg.fast_skip_flip_rho) or (step_idx % max(cfg.fast_flip_stride, 1) != 0)):
                    use_dual = False

            if use_dual:
                flip_steps += 1
                img_flip = img_weak.transpose(Image.FLIP_LEFT_RIGHT)
                inputs_2 = processor(images=[img_weak, img_flip], text=[prompt, prompt], return_tensors="pt").to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out_2 = teacher(**inputs_2)
                    sc_2 = reduce_logits_by_spans(out_2.logits, spans).float().sigmoid().cpu().numpy()
                    bx_2 = out_2.pred_boxes.float().cpu().numpy()
                    v_ref_t = getattr(out_2, "last_hidden_state", None)
                    t_seq_t = getattr(out_2, "encoder_last_hidden_state_text", None)
                tz = cross_view_nms_trizone(bx_2[0], sc_2[0], bx_2[1], sc_2[1], cfg, collapse_rho=rho_t)
                bx_ref_t = bx_2[0]
            else:
                inputs_1 = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out_1 = teacher(**inputs_1)
                    sc_1 = reduce_logits_by_spans(out_1.logits, spans)[0].float().sigmoid().cpu().numpy()
                    bx_1 = out_1.pred_boxes[0].float().cpu().numpy()
                    v_ref_t = getattr(out_1, "last_hidden_state", None)
                    t_seq_t = getattr(out_1, "encoder_last_hidden_state_text", None)
                bx_ref_t = bx_1
                if cfg.conf_only_trizone:
                    # Pure confidence-only tri-zone: mirror bx_1 so unflipped == bx_1 (geo_iou=1.0, s_f=s_w)
                    bx_mir = bx_1.copy()
                    bx_mir[:, 0] = 1.0 - bx_mir[:, 0]
                    tz = cross_view_nms_trizone(bx_1, sc_1, bx_mir, sc_1, cfg, collapse_rho=rho_t)
                else:
                    b_w, c_w, s_w, idx_w = per_class_nms_np(cxcywh_to_xyxy_np(bx_1), sc_1.argmax(axis=1), sc_1.max(axis=1), 0.05, 0.50, max_dets=300)
                    keep_a = s_w >= cfg.tau_hi
                    empty_b = np.zeros((0, 4), dtype=np.float32)
                    empty_i = np.zeros((0,), dtype=np.int64)
                    empty_f = np.zeros((0,), dtype=np.float32)
                    tz = {
                        "infer_boxes_xyxy": b_w, "infer_cls": c_w, "infer_scores": s_w,
                        "pos_boxes_cxcywh": xyxy_to_cxcywh_np(b_w[keep_a]) if np.any(keep_a) else empty_b,
                        "pos_cls": c_w[keep_a] if np.any(keep_a) else empty_i,
                        "pos_weights": np.ones(int(np.sum(keep_a)), dtype=np.float32),
                        "pos_qidx": idx_w[keep_a] if np.any(keep_a) else empty_i,
                        "ign_boxes_xyxy": empty_b, "ign_cls": empty_i,
                        "neg_boxes_xyxy": empty_b, "neg_cls": empty_i, "neg_boost": empty_f,
                        "mean_geo_health": (1.0 if cfg.tag in ("hard2","gap2") else 0.85) if np.any(keep_a) else 0.0,
                        "max_score": _collapse_score(s_w, cfg.collapse_top_k),
                    }

            controller.update_max_score(tz["max_score"])
            append_coco_dets(detections, img_id, w, h, tz["infer_boxes_xyxy"], tz["infer_cls"], tz["infer_scores"], cat_ids, step_idx=step_idx)
            d_s_pre = compute_normalized_l1_drift(student_map, source_state)
            d_t_pre = compute_normalized_l1_drift(teacher_map, source_state)
            alpha_t, m_t, shift_gate = controller.step(feat_stat, tz["mean_geo_health"], student_drift=d_s_pre, teacher_drift=d_t_pre)

            if shift_gate > 0.50:
                if cfg.resync_student_on_shift:
                    if cfg.shift_teacher_pull > 0.0:
                        apply_source_anchoring(teacher_map, source_state, cfg.shift_teacher_pull * shift_gate)
                    with torch.no_grad():
                        for n in student_map:
                            student_map[n].copy_(teacher_map[n])
                    opt.state.clear()
                else:
                    apply_source_anchoring(student_map, source_state, cfg.shift_student_pull * shift_gate)
                    apply_source_anchoring(teacher_map, source_state, cfg.shift_teacher_pull * shift_gate)

            rescued_count += int(np.sum(tz["pos_weights"] < 0.99))
            ign_count += len(tz["ign_cls"])
            # Frame clock preserves the unspent log decay on skipped frames.
            if cfg.teacher_clock in ("frames","gap2"):
                if shift_gate > 0.50:
                    pending = 1.0
                pending = max(cfg.m_floor, pending * (m_t*m_t if cfg.teacher_clock=="gap2" else m_t))
            elif cfg.teacher_clock == "double":
                m_t = max(cfg.m_floor, m_t*m_t)
            elif cfg.teacher_clock != "updates":
                raise ValueError(cfg.teacher_clock)
            did_update = False
            budget_exhausted = (cfg.max_updates > 0 and updates_done >= cfg.max_updates)
            if len(tz["pos_cls"]) == 0 or budget_exhausted:
                skipped_steps += 1
            else:
                updates_done += 1
                did_update = True
                img_strong = strong_photometric_aug(img_weak, rng)
                inputs_s = processor(images=img_strong, text=prompt, return_tensors="pt").to(device)
                student.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out_s = student(**inputs_s)
                    logits_s = reduce_logits_by_spans(out_s.logits, spans)[0]
                    boxes_s = out_s.pred_boxes[0]
                    v_s = getattr(out_s, "last_hidden_state", None)

                loss_det = hungarian_trizone_detection_loss(
                    logits_s, boxes_s,
                    tz["pos_boxes_cxcywh"], tz["pos_cls"], tz["pos_weights"],
                    tz["ign_boxes_xyxy"], tz["ign_cls"],
                    tz["neg_boxes_xyxy"], tz["neg_cls"], tz["neg_boost"],
                    rescue_box_mode=cfg.rescue_box_mode, balance_background=cfg.balance_background,
                )
                loss_orth = torch.tensor(0.0, device=device)
                if cfg.use_sovp and cfg.lambda_orth > 0 and v_s is not None and v_ref_t is not None and t_seq_t is not None:
                    t_pool = pool_text_embeddings_by_spans(t_seq_t[0], spans)
                    act_cls = np.unique(tz["pos_cls"])
                    if t_pool is not None and len(act_cls) > 0:
                        t_act = t_pool[torch.as_tensor(act_cls, dtype=torch.long, device=device)]
                        top_q = torch.topk(logits_s.detach().float().sigmoid().max(dim=-1).values, k=min(64, logits_s.shape[0])).indices
                        if cfg.sovp_spatial_match:
                            v_ref_use = v_ref_t[0]
                            bx_ref_use = bx_ref_t
                            if source_ref_model is not None and (step_idx % max(cfg.sovp_source_stride, 1) == 0):
                                inputs_src = processor(images=img_weak, text=prompt, return_tensors="pt").to(device)
                                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                    out_src = source_ref_model(**inputs_src)
                                    v_src_h = getattr(out_src, "last_hidden_state", None)
                                    if v_src_h is not None:
                                        v_ref_use = v_src_h[0]
                                        bx_ref_use = out_src.pred_boxes[0].float().cpu().numpy()
                            with torch.no_grad():
                                b_s_xy = cxcywh_to_xyxy_torch(boxes_s.detach().float()[top_q])
                                b_r_xy = cxcywh_to_xyxy_torch(torch.as_tensor(bx_ref_use, dtype=torch.float32, device=device))
                                iou_sr, _ = box_iou_giou_torch(b_s_xy, b_r_xy)
                                best_iou, best_r = iou_sr.max(dim=1)
                                m_valid = best_iou >= 0.50
                            if m_valid.any():
                                loss_orth = sovp_orthogonal_loss_paired(
                                    v_s[0][top_q[m_valid]],
                                    v_ref_use[best_r[m_valid]],
                                    t_act,
                                    full_feature_distill=cfg.sovp_full_feature_distill,
                                )
                        else:
                            loss_orth = sovp_orthogonal_loss(v_s[0], v_ref_t[0], t_act, top_q)

                loss = loss_det + (cfg.lambda_orth if cfg.use_sovp else 0.0) * loss_orth
                if not torch.isfinite(loss): raise FloatingPointError(f"loss at {step_idx}")
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()

                if alpha_t > 0.0:
                    apply_source_anchoring(student_map, source_state, alpha_t)
                if cfg.teacher_clock in ("frames","gap2"):
                    m_t, pending = pending, 1.0
                update_ema_teacher(teacher_map, student_map, m_t)
            step_meta = {
                "rho_t": rho_t, "alpha_t": alpha_t, "m_t": m_t, "shift_gate": shift_gate,
                "d_s": d_s_pre, "d_t": d_t_pre, "use_dual": bool(use_dual),
                "updated": bool(did_update), "updates_done": int(updates_done),
                "elapsed_sec": round(time.time() - t0, 3),
                "n_cand": int(len(tz["infer_scores"])), "n_pos": int(len(tz["pos_cls"])),
                "n_rescued": int(np.sum(tz["pos_weights"] < 0.99)),
                "n_ign": int(len(tz["ign_cls"])), "n_neg": int(len(tz["neg_cls"])),
            }

        if step_callback is not None:
            step_callback(step_idx + 1, teacher, student_map, teacher_map, source_state, detections, controller, step_meta)

        if (step_idx + 1) % 100 == 0 or (step_idx + 1) == len(stream_items):
            print(f"    [GDINO|{cfg.tag if method=='GeoLoop_TTA' else method}] {step_idx+1}/{len(stream_items)} ({time.time()-t0:.1f}s) skipped={skipped_steps}", flush=True)

    if method == "Tent_Norm" and student_map is not None:
        teacher.to(device)
        with torch.no_grad():
            for n in teacher_map:
                teacher_map[n].copy_(student_map[n])

    stats = {
        "backbone": "grounding_dino",
        "elapsed_sec": round(time.time() - t0, 1),
        "ms_per_img": round(1000.0 * (time.time() - t0) / max(len(stream_items), 1), 1),
        "fps": round(len(stream_items) / max(time.time() - t0, 1e-3), 2),
        "skipped_steps": skipped_steps,
        "updates_done": updates_done,
        "rescued_soft_pos_total": rescued_count,
        "twilight_ign_total": ign_count,
        "flip_steps": flip_steps,
        "flip_rate_pct": round(100.0 * flip_steps / max(len(stream_items), 1), 1),
        "shift_events": controller.shift_events if controller else [],
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
        "trainable_params": sum(p.numel() for p in source_state.values()),
    }
    del student, opt, source_ref_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return detections, teacher, stats


def run_yoloworld_stream(
    method: str,
    yw_wrapper: YOLOWorldTTAWrapper,
    stream_items: List[Tuple[int, str, str, int]],
    cat_names: List[str],
    cat_ids: List[int],
    device: torch.device,
    cfg: GeoLoopConfig,
    seed: int = 42,
    step_callback=None,
):
    txt_feats = yw_wrapper.get_text_features(cat_names, device)  # (1, C, 512)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    amp_on = (device.type == "cuda") and bool(cfg.use_amp)
    rng = np.random.RandomState(seed)
    imgsz = yw_wrapper.imgsz

    teacher = copy.deepcopy(yw_wrapper.base_model).to(device).eval()
    norm_names, _, source_state = YOLOWorldTTAWrapper.configure_norm_params(teacher)
    teacher_map = get_named_param_map(teacher, norm_names)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = student_map = opt = rgse = controller = None
    if method in ("VLOD_TTA", "DESA_TTA", "GeoLoop_TTA"):
        student = copy.deepcopy(yw_wrapper.base_model).to(device).eval()
        s_names, s_params, _ = YOLOWorldTTAWrapper.configure_norm_params(student)
        assert s_names == norm_names
        student_map = get_named_param_map(student, norm_names)
        if method in ("DESA_TTA", "GeoLoop_TTA"):
            opt = torch.optim.AdamW(s_params, lr=cfg.lr, weight_decay=0.0)
    if method == "RGSE":
        rgse = RGSERunner(num_classes=len(cat_names), seed=seed)
    if method == "GeoLoop_TTA":
        controller = CLISSController(cfg)

    detections = []
    t0 = time.time()
    skipped_steps = rescued_count = ign_count = flip_steps = updates_done = 0

    for step_idx, (img_id, img_path, cond, sev) in enumerate(stream_items):
        raw_img = Image.open(img_path).convert("RGB")
        w, h = raw_img.size
        img_weak = apply_corruption(raw_img, cond, severity=sev, seed=seed + step_idx * 17)
        ten_w, meta = letterbox_pil(img_weak, imgsz)
        x_w = ten_w.unsqueeze(0).to(device)
        step_meta = {"rho_t": 0.0, "alpha_t": 0.0, "m_t": 1.0}

        if method == "ZeroShot":
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                bx, lg, _ = YOLOWorldTTAWrapper.forward_dense(teacher, x_w, txt_feats, imgsz, capture_vis=False)
                sc = lg[0].float().sigmoid().cpu().numpy()
                bx_np = bx[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_np), sc.argmax(axis=1), sc.max(axis=1), 0.05, 0.50)
            b_orig = letterbox_xyxy_norm_to_orig_norm(b_nms, w, h, imgsz, meta)
            append_coco_dets(detections, img_id, w, h, b_orig, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "VLOD_TTA":
            restore_norm_params(student_map, source_state)
            # Fair official VLOD-TTA episodic entropy lr (avoid blowing up BN affine on 1-step entropy at 6e-3)
            opt_ep = torch.optim.AdamW([student_map[n] for n in norm_names], lr=min(cfg.lr, 3e-4), weight_decay=0.0)
            opt_ep.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_on):
                bx, lg, _ = YOLOWorldTTAWrapper.forward_dense(student, x_w, txt_feats, imgsz, capture_vis=False)
            loss_ent = _vlod_iwe_entropy_loss(lg[0], bx[0])
            if loss_ent is not None and torch.isfinite(loss_ent):
                loss_ent.backward()
                torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                opt_ep.step()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                bx2, lg2, _ = YOLOWorldTTAWrapper.forward_dense(student, x_w, txt_feats, imgsz, capture_vis=False)
                sc2 = lg2[0].float().sigmoid().cpu().numpy()
                bx2_np = bx2[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx2_np), sc2.argmax(axis=1), sc2.max(axis=1), 0.05, 0.50)
            b_orig = letterbox_xyxy_norm_to_orig_norm(b_nms, w, h, imgsz, meta)
            append_coco_dets(detections, img_id, w, h, b_orig, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "RGSE":
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                bx, lg, vis = YOLOWorldTTAWrapper.forward_dense(teacher, x_w, txt_feats, imgsz, capture_vis=True)
            b_nms, c_nms, s_nms = rgse.refine_scores(
                lg[0].float(), bx[0].float().cpu().numpy(),
                vis[0] if vis is not None else None, txt_feats[0], device,
            )
            b_orig = letterbox_xyxy_norm_to_orig_norm(b_nms, w, h, imgsz, meta)
            append_coco_dets(detections, img_id, w, h, b_orig, c_nms, s_nms, cat_ids, step_idx=step_idx)

        elif method == "DESA_TTA":
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                bx_t, lg_t, _ = YOLOWorldTTAWrapper.forward_dense(teacher, x_w, txt_feats, imgsz, capture_vis=False)
                sc_t = lg_t[0].float().sigmoid().cpu().numpy()
                bx_t_np = bx_t[0].float().cpu().numpy()
            b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_t_np), sc_t.argmax(axis=1), sc_t.max(axis=1), 0.05, 0.50)
            b_orig = letterbox_xyxy_norm_to_orig_norm(b_nms, w, h, imgsz, meta)
            append_coco_dets(detections, img_id, w, h, b_orig, c_nms, s_nms, cat_ids, step_idx=step_idx)

            keep_pl = s_nms >= 0.40
            if not np.any(keep_pl):
                skipped_steps += 1
            else:
                updates_done += 1
                pl_boxes = xyxy_to_cxcywh_np(b_nms[keep_pl])
                pl_cls = c_nms[keep_pl]
                pl_w = np.ones(len(pl_cls), dtype=np.float32)
                img_strong = strong_photometric_aug(img_weak, rng)
                x_s = letterbox_pil(img_strong, imgsz)[0].unsqueeze(0).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    bx_s, lg_s, _ = YOLOWorldTTAWrapper.forward_dense(student, x_s, txt_feats, imgsz, capture_vis=False)
                loss = dense_trizone_detection_loss(lg_s[0], bx_s[0], pl_boxes, pl_cls, pl_w)
                if not torch.isfinite(loss): raise FloatingPointError(f"loss at {step_idx}")
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()

                d_s = compute_normalized_l1_drift(student_map, source_state)
                alpha_t = 0.035 * (d_s ** 2) / (d_s ** 2 + 0.07 ** 2)
                apply_source_anchoring(student_map, source_state, alpha_t)
                d_t = compute_normalized_l1_drift(teacher_map, source_state)
                n_kept = int(keep_pl.sum())
                n_used = len(keep_pl) if cfg.desa_use_candidate_count else n_kept
                s_bar = float(np.clip(s_nms[keep_pl].mean(), 1e-6, 1.0))
                r_t, _, _, m_t = compute_desa_dynamic_ema(
                    n_used, s_bar, d_t,
                    m_min_asym=cfg.desa_m_min_asym,
                    m_max_asym=cfg.desa_m_max_asym,
                )
                update_ema_teacher(teacher_map, student_map, m_t)
                step_meta = {
                    "rho_t": 0.0, "alpha_t": alpha_t, "m_t": m_t,
                    "r_t": r_t, "d_s": d_s, "d_t": d_t,
                    "n_cand": int(len(s_nms)), "n_kept": n_kept, "s_bar": s_bar,
                }

        elif method == "GeoLoop_TTA":
            feat_stat = extract_domain_stat(img_weak)
            rho_t = controller.get_collapse_rho()
            use_dual = not cfg.disable_dual_view
            if use_dual and (cfg.fast_skip_flip_rho > 0.0 or cfg.fast_flip_stride > 1):
                if step_idx >= 15 and ((rho_t < cfg.fast_skip_flip_rho) or (step_idx % max(cfg.fast_flip_stride, 1) != 0)):
                    use_dual = False

            if use_dual:
                flip_steps += 1
                ten_f = torch.flip(ten_w, dims=[2])
                x_2 = torch.stack([ten_w, ten_f], dim=0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                    bx_2, lg_2, vis_2 = YOLOWorldTTAWrapper.forward_dense(teacher, x_2, txt_feats, imgsz, capture_vis=cfg.use_sovp)
                    sc_2 = lg_2.float().sigmoid().cpu().numpy()
                    bx_2_np = bx_2.float().cpu().numpy()
                tz = cross_view_nms_trizone(bx_2_np[0], sc_2[0], bx_2_np[1], sc_2[1], cfg, collapse_rho=rho_t)
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                    bx_1, lg_1, vis_2 = YOLOWorldTTAWrapper.forward_dense(teacher, x_w, txt_feats, imgsz, capture_vis=cfg.use_sovp)
                    sc_1 = lg_1[0].float().sigmoid().cpu().numpy()
                    bx_1_np = bx_1[0].float().cpu().numpy()
                b_w, c_w, s_w, idx_w = per_class_nms_np(cxcywh_to_xyxy_np(bx_1_np), sc_1.argmax(axis=1), sc_1.max(axis=1), 0.05, 0.50, max_dets=300)
                keep_a = s_w >= cfg.tau_hi
                empty_b = np.zeros((0, 4), dtype=np.float32)
                empty_i = np.zeros((0,), dtype=np.int64)
                empty_f = np.zeros((0,), dtype=np.float32)
                tz = {
                    "infer_boxes_xyxy": b_w, "infer_cls": c_w, "infer_scores": s_w,
                    "pos_boxes_cxcywh": xyxy_to_cxcywh_np(b_w[keep_a]) if np.any(keep_a) else empty_b,
                    "pos_cls": c_w[keep_a] if np.any(keep_a) else empty_i,
                    "pos_weights": np.ones(int(np.sum(keep_a)), dtype=np.float32),
                    "pos_qidx": idx_w[keep_a] if np.any(keep_a) else empty_i,
                    "ign_boxes_xyxy": empty_b, "ign_cls": empty_i,
                    "neg_boxes_xyxy": empty_b, "neg_cls": empty_i, "neg_boost": empty_f,
                    "mean_geo_health": 0.85 if np.any(keep_a) else 0.0,
                    "max_score": _collapse_score(s_w, cfg.collapse_top_k),
                }

            controller.update_max_score(tz["max_score"])
            b_orig = letterbox_xyxy_norm_to_orig_norm(tz["infer_boxes_xyxy"], w, h, imgsz, meta)
            append_coco_dets(detections, img_id, w, h, b_orig, tz["infer_cls"], tz["infer_scores"], cat_ids, step_idx=step_idx)
            d_s_pre = compute_normalized_l1_drift(student_map, source_state)
            d_t_pre = compute_normalized_l1_drift(teacher_map, source_state)
            alpha_t, m_t, shift_gate = controller.step(feat_stat, tz["mean_geo_health"], student_drift=d_s_pre, teacher_drift=d_t_pre)

            if shift_gate > 0.50:
                if cfg.resync_student_on_shift:
                    if cfg.shift_teacher_pull > 0.0:
                        apply_source_anchoring(teacher_map, source_state, cfg.shift_teacher_pull * shift_gate)
                    with torch.no_grad():
                        for n in student_map:
                            student_map[n].copy_(teacher_map[n])
                    opt.state.clear()
                else:
                    apply_source_anchoring(student_map, source_state, cfg.shift_student_pull * shift_gate)
                    apply_source_anchoring(teacher_map, source_state, cfg.shift_teacher_pull * shift_gate)

            rescued_count += int(np.sum(tz["pos_weights"] < 0.99))
            ign_count += len(tz["ign_cls"])
            did_update = False
            budget_exhausted = (cfg.max_updates > 0 and updates_done >= cfg.max_updates)
            if len(tz["pos_cls"]) == 0 or budget_exhausted:
                skipped_steps += 1
            else:
                updates_done += 1
                did_update = True
                img_strong = strong_photometric_aug(img_weak, rng)
                x_s = letterbox_pil(img_strong, imgsz)[0].unsqueeze(0).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    bx_s, lg_s, vis_s = YOLOWorldTTAWrapper.forward_dense(student, x_s, txt_feats, imgsz, capture_vis=cfg.use_sovp)

                loss_det = dense_trizone_detection_loss(
                    lg_s[0], bx_s[0],
                    tz["pos_boxes_cxcywh"], tz["pos_cls"], tz["pos_weights"],
                    tz["ign_boxes_xyxy"], tz["ign_cls"],
                    tz["neg_boxes_xyxy"], tz["neg_cls"], tz["neg_boost"],
                )
                loss_orth = torch.tensor(0.0, device=device)
                if cfg.use_sovp and cfg.lambda_orth > 0 and vis_s is not None and vis_2 is not None:
                    act_cls = np.unique(tz["pos_cls"])
                    if len(act_cls) > 0:
                        t_act = txt_feats[0, torch.as_tensor(act_cls, dtype=torch.long, device=device)]
                        top_q = torch.topk(lg_s[0].detach().float().sigmoid().max(dim=-1).values, k=min(96, lg_s.shape[1])).indices
                        loss_orth = sovp_orthogonal_loss(vis_s[0], vis_2[0], t_act, top_q)

                loss = loss_det + (cfg.lambda_orth if cfg.use_sovp else 0.0) * loss_orth
                if not torch.isfinite(loss): raise FloatingPointError(f"loss at {step_idx}")
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([student_map[n] for n in norm_names], 1.0, error_if_nonfinite=True)
                    opt.step()

                if alpha_t > 0.0:
                    apply_source_anchoring(student_map, source_state, alpha_t)
                update_ema_teacher(teacher_map, student_map, m_t)
            step_meta = {
                "rho_t": rho_t, "alpha_t": alpha_t, "m_t": m_t, "shift_gate": shift_gate,
                "d_s": d_s_pre, "d_t": d_t_pre, "use_dual": bool(use_dual),
                "updated": bool(did_update), "updates_done": int(updates_done),
                "elapsed_sec": round(time.time() - t0, 3),
                "n_cand": int(len(tz["infer_scores"])), "n_pos": int(len(tz["pos_cls"])),
                "n_rescued": int(np.sum(tz["pos_weights"] < 0.99)),
                "n_ign": int(len(tz["ign_cls"])), "n_neg": int(len(tz["neg_cls"])),
            }

        if step_callback is not None:
            step_callback(step_idx + 1, teacher, student_map, teacher_map, source_state, detections, controller, step_meta)

        if (step_idx + 1) % 200 == 0 or (step_idx + 1) == len(stream_items):
            print(f"    [YW|{cfg.tag if method=='GeoLoop_TTA' else method}] {step_idx+1}/{len(stream_items)} ({time.time()-t0:.1f}s) skipped={skipped_steps}", flush=True)

    stats = {
        "backbone": "yolo_world",
        "elapsed_sec": round(time.time() - t0, 1),
        "ms_per_img": round(1000.0 * (time.time() - t0) / max(len(stream_items), 1), 1),
        "fps": round(len(stream_items) / max(time.time() - t0, 1e-3), 2),
        "skipped_steps": skipped_steps,
        "updates_done": updates_done,
        "rescued_soft_pos_total": rescued_count,
        "twilight_ign_total": ign_count,
        "flip_steps": flip_steps,
        "flip_rate_pct": round(100.0 * flip_steps / max(len(stream_items), 1), 1),
        "shift_events": controller.shift_events if controller else [],
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
        "trainable_params": sum(p.numel() for p in source_state.values()),
    }
    del student, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return detections, teacher, stats


@torch.no_grad()
def eval_unseen_gdino(eval_model, processor, eval_items, unseen_names, unseen_ids, device, seed=42):
    prompt, spans = build_class_token_spans(processor.tokenizer, unseen_names)
    eval_model.eval()
    dets = []
    for idx, (img_id, img_path, cond, sev) in enumerate(eval_items):
        raw_img = Image.open(img_path).convert("RGB")
        w, h = raw_img.size
        img = apply_corruption(raw_img, cond, severity=sev, seed=seed + idx * 17)
        inputs = processor(images=img, text=prompt, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = eval_model(**inputs)
            sc = reduce_logits_by_spans(out.logits, spans)[0].float().sigmoid().cpu().numpy()
            bx = out.pred_boxes[0].float().cpu().numpy()
        b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx), sc.argmax(axis=1), sc.max(axis=1), 0.05, 0.50)
        append_coco_dets(dets, img_id, w, h, b_nms, c_nms, s_nms, unseen_ids)
    return dets


@torch.no_grad()
def eval_unseen_yoloworld(eval_model, yw_wrapper: YOLOWorldTTAWrapper, eval_items, unseen_names, unseen_ids, device, seed=42, use_amp: bool = False):
    txt_feats = yw_wrapper.get_text_features(unseen_names, device)
    imgsz = yw_wrapper.imgsz
    eval_model.eval()
    dets = []
    amp_on = (device.type == "cuda") and bool(use_amp)
    for idx, (img_id, img_path, cond, sev) in enumerate(eval_items):
        raw_img = Image.open(img_path).convert("RGB")
        w, h = raw_img.size
        img = apply_corruption(raw_img, cond, severity=sev, seed=seed + idx * 17)
        ten, meta = letterbox_pil(img, imgsz)
        x = ten.unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=amp_on):
            bx, lg, _ = YOLOWorldTTAWrapper.forward_dense(eval_model, x, txt_feats, imgsz, capture_vis=False)
            sc = lg[0].float().sigmoid().cpu().numpy()
            bx_np = bx[0].float().cpu().numpy()
        b_nms, c_nms, s_nms, _ = per_class_nms_np(cxcywh_to_xyxy_np(bx_np), sc.argmax(axis=1), sc.max(axis=1), 0.05, 0.50)
        b_orig = letterbox_xyxy_norm_to_orig_norm(b_nms, w, h, imgsz, meta)
        append_coco_dets(dets, img_id, w, h, b_orig, c_nms, s_nms, unseen_ids)
    return dets
