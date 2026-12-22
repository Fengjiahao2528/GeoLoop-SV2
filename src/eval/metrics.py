#!/usr/bin/env python3
"""
Evaluation Metrics for Online Open-Vocabulary Object Detection:
  - Standard COCO AP / AP50 / AP75 / AP_S / AP_M / AP_L (via pycocotools)
  - Detection Expected Calibration Error (D-ECE, Kuppers et al. CVPRW 2020) at IoU=0.50
  - Localization-aware ECE (LaECE, Kuzucu et al. ECCV 2024 Oral) & Brier Score
  - Open-Vocabulary Retention (H-mean of Seen & Unseen AP50, Forgetting Delta)
"""

from __future__ import annotations

import contextlib
import io
from collections import defaultdict
from typing import Dict, List, Sequence
import numpy as np


def _iou_xywh_pair(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Compute IoU between (N, 4) and (M, 4) in [x, y, w, h] format."""
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    a1, a2 = b1[:, :2], b1[:, :2] + b1[:, 2:]
    c1, c2 = b2[:, :2], b2[:, :2] + b2[:, 2:]
    inter_tl = np.maximum(a1[:, None, :], c1[None, :, :])
    inter_br = np.minimum(a2[:, None, :], c2[None, :, :])
    inter_wh = np.maximum(0.0, inter_br - inter_tl)
    inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]
    area1 = np.maximum(0.0, b1[:, 2]) * np.maximum(0.0, b1[:, 3])
    area2 = np.maximum(0.0, b2[:, 2]) * np.maximum(0.0, b2[:, 3])
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def compute_detection_ece(
    coco_gt,
    img_ids: Sequence[int],
    detections: List[dict],
    cat_ids: Sequence[int],
    iou_thresh: float = 0.50,
    score_thresh: float = 0.05,
    num_bins: int = 10,
) -> Dict[str, object]:
    """
    Compute detection calibration and operating-point metrics at IoU >= iou_thresh:
      - D_ECE: pooled (micro) Detection ECE (Kuppers et al., CVPRW 2020)
      - D_ECE_macro: per-class averaged D-ECE across classes with >=1 detection
      - LaECE_macro (and alias LaECE): per-class averaged Localization-aware ECE
        (Kuzucu et al., ECCV 2024 Oral), replacing binary TP with matched IoU (0 for FP)
      - LaECE_micro: pooled (micro) Localization-aware ECE across all detections
      - Brier: pooled Brier score on binary TP indicator at iou_thresh
      - Prec25 / Rec25: precision & recall at score >= 0.25, IoU >= iou_thresh
      - n_dets / empty_preds: explicit empty-prediction guard (never returns 0.0% ECE on collapse)

    Greedy matching selects the highest-IoU UNMATCHED same-class GT box on the same image
    (sorted by descending detection score).
    """
    cat_set = set(int(c) for c in cat_ids)
    img_set = set(int(i) for i in img_ids)

    gt_by_ic = defaultdict(list)
    total_gt = 0
    for ann in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=list(img_set), catIds=list(cat_set))):
        if ann.get("iscrowd", 0):
            continue
        gt_by_ic[(int(ann["image_id"]), int(ann["category_id"]))].append(ann["bbox"])
        total_gt += 1

    det_by_ic = defaultdict(list)
    for d in detections:
        iid, cid = int(d["image_id"]), int(d["category_id"])
        sc = float(d["score"])
        if iid in img_set and cid in cat_set and sc >= score_thresh:
            det_by_ic[(iid, cid)].append((sc, d["bbox"]))

    all_scores: List[float] = []
    all_tp: List[float] = []
    all_iou: List[float] = []
    per_cls_scores: Dict[int, List[float]] = defaultdict(list)
    per_cls_tp: Dict[int, List[float]] = defaultdict(list)
    per_cls_iou: Dict[int, List[float]] = defaultdict(list)
    tp_025 = 0
    det_025 = 0

    for key, dets in det_by_ic.items():
        _, cid = key
        dets.sort(key=lambda x: x[0], reverse=True)
        gts = gt_by_ic.get(key, [])
        matched = np.zeros(len(gts), dtype=bool)
        gt_arr = np.array(gts, dtype=np.float32) if gts else np.zeros((0, 4), dtype=np.float32)
        det_arr = np.array([b for _, b in dets], dtype=np.float32)
        ious = _iou_xywh_pair(det_arr, gt_arr) if len(gts) > 0 else None

        for i, (sc, _) in enumerate(dets):
            is_tp = 0.0
            matched_iou = 0.0
            if ious is not None:
                # Mask already-matched GTs BEFORE taking argmax so available lower-IoU GTs are never skipped
                avail_ious = np.where(matched, -1.0, ious[i])
                best_j = int(np.argmax(avail_ious))
                if avail_ious[best_j] >= iou_thresh:
                    matched[best_j] = True
                    is_tp = 1.0
                    matched_iou = float(avail_ious[best_j])
            all_scores.append(sc)
            all_tp.append(is_tp)
            all_iou.append(matched_iou)
            per_cls_scores[cid].append(sc)
            per_cls_tp[cid].append(is_tp)
            per_cls_iou[cid].append(matched_iou)
            if sc >= 0.25:
                det_025 += 1
                tp_025 += int(is_tp)

    n_dets = len(all_scores)
    if n_dets == 0:
        return {
            "D_ECE": None,
            "D_ECE_macro": None,
            "LaECE": None,
            "LaECE_macro": None,
            "LaECE_micro": None,
            "Brier": None,
            "Prec25": 0.0,
            "Rec25": 0.0,
            "MeanConf": 0.0,
            "n_dets": 0,
            "empty_preds": True,
        }

    edges = np.linspace(0.0, 1.0, num_bins + 1)

    def _binned_ece(sc_arr: np.ndarray, tgt_arr: np.ndarray) -> float:
        n_loc = len(sc_arr)
        val = 0.0
        for b in range(num_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (sc_arr >= lo) & (sc_arr < hi if b < num_bins - 1 else sc_arr <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                val += (cnt / n_loc) * abs(float(tgt_arr[mask].mean()) - float(sc_arr[mask].mean()))
        return val

    scores_np = np.asarray(all_scores, dtype=np.float64)
    tp_np = np.asarray(all_tp, dtype=np.float64)
    iou_np = np.asarray(all_iou, dtype=np.float64)

    d_ece_micro = _binned_ece(scores_np, tp_np)
    laece_micro = _binned_ece(scores_np, iou_np)
    brier = float(np.mean((scores_np - tp_np) ** 2))

    cls_deces = []
    cls_laeces = []
    for cid in sorted(per_cls_scores.keys()):
        cs = np.asarray(per_cls_scores[cid], dtype=np.float64)
        ct = np.asarray(per_cls_tp[cid], dtype=np.float64)
        ci = np.asarray(per_cls_iou[cid], dtype=np.float64)
        cls_deces.append(_binned_ece(cs, ct))
        cls_laeces.append(_binned_ece(cs, ci))

    d_ece_macro = float(np.mean(cls_deces))
    laece_macro = float(np.mean(cls_laeces))

    return {
        "D_ECE": round(d_ece_micro * 100.0, 3),
        "D_ECE_macro": round(d_ece_macro * 100.0, 3),
        "LaECE": round(laece_macro * 100.0, 3),
        "LaECE_macro": round(laece_macro * 100.0, 3),
        "LaECE_micro": round(laece_micro * 100.0, 3),
        "Brier": round(brier, 5),
        "Prec25": round(100.0 * tp_025 / max(det_025, 1), 2),
        "Rec25": round(100.0 * tp_025 / max(total_gt, 1), 2),
        "MeanConf": round(float(scores_np.mean()) * 100.0, 2),
        "n_dets": n_dets,
        "empty_preds": False,
    }


def eval_coco_full(
    coco_gt,
    img_ids: Sequence[int],
    detections: List[dict],
    cat_ids: Sequence[int],
    compute_ece: bool = True,
) -> Dict[str, float]:
    """Evaluate COCO AP / AP50 / AP75 + optional Detection ECE."""
    from pycocotools.cocoeval import COCOeval

    img_list = list(img_ids)
    cat_list = list(cat_ids)
    if len(detections) == 0:
        res = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
    else:
        coco_dt = coco_gt.loadRes(detections)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = img_list
        ev.params.catIds = cat_list
        ev.evaluate()
        ev.accumulate()
        with contextlib.redirect_stdout(io.StringIO()):
            ev.summarize()
        res = {
            "AP": round(float(ev.stats[0] * 100.0), 3),
            "AP50": round(float(ev.stats[1] * 100.0), 3),
            "AP75": round(float(ev.stats[2] * 100.0), 3),
        }
    if compute_ece:
        res.update(compute_detection_ece(coco_gt, img_list, detections, cat_list))
    return res


def format_latex_table(headers: List[str], rows: List[List[str]], caption: str, label: str) -> str:
    """Export clean booktabs LaTeX table ready for PR / TCSVT / KBS submission."""
    align = "l" + "c" * (len(headers) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"
