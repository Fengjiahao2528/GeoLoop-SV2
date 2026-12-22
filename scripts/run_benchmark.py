#!/usr/bin/env python3
"""
Command-line runner for online single-frame (B=1) continual test-time adaptation benchmarks
with Grounding DINO Swin-T.

Supported method presets (--method):
  - zeroshot        : Frozen source detector without online adaptation
  - desa_tta        : DESA-TTA under unified normalization affine parameter budget (59,712 params)
  - matched_ema     : Hard-threshold control with faster asymptotic EMA schedule
  - matched_ema2    : Matched-EMA with squared teacher momentum
  - hard_thresh2    : Hard-threshold control with drift controller and squared EMA
  - skip_comp_hard2 : Hard-threshold control with skip-compensated squared EMA
  - geoloop_full    : Two-view horizontal-flip geometric-consistency tri-zone ablation
  - geoloop_full2   : Two-view tri-zone ablation with squared EMA
  - geoloop_sv      : Single-view collapse-gated tri-zone supervision (non-squared EMA)
  - geoloop_sv2     : Proposed single-view collapse-gated tri-zone framework with squared EMA
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eval.metrics import eval_coco_full
from models.geoloop_engine import GeoLoopConfig, eval_unseen_gdino, run_gdino_stream

COCO_SEEN_12 = [
    "person", "car", "motorcycle", "bus", "truck", "traffic light",
    "dog", "chair", "bottle", "cup", "dining table", "backpack",
]
COCO_UNSEEN_10 = [
    "bicycle", "bench", "bird", "cat", "horse",
    "umbrella", "handbag", "couch", "potted plant", "laptop",
]
SEVERE_4 = ["heavy_fog", "motion_blur", "gaussian_noise", "low_light"]
PERMUTED_4 = ["gaussian_noise", "heavy_fog", "low_light", "motion_blur"]


METHOD_PRESETS = {
    "zeroshot": ("ZeroShot", {"tag": "zero"}),
    "desa_tta": ("DESA_TTA", {"tag": "desa"}),
    "matched_ema": ("DESA_TTA", {"desa_m_min_asym": 0.9950, "desa_m_max_asym": 0.9956, "tag": "matched"}),
    "matched_ema2": ("DESA_TTA", {"desa_m_min_asym": 0.9950, "desa_m_max_asym": 0.9956, "tag": "matched2"}),
    "hard_thresh2": (
        "GeoLoop_TTA",
        {"tag": "hard2", "disable_dual_view": True, "conf_only_trizone": False, "teacher_clock": "double", "use_unstable_repulsion": False},
    ),
    "skip_comp_hard2": (
        "GeoLoop_TTA",
        {"tag": "gap2", "disable_dual_view": True, "conf_only_trizone": False, "teacher_clock": "gap2", "use_unstable_repulsion": False},
    ),
    "geoloop_full": ("GeoLoop_TTA", {"tag": "full"}),
    "geoloop_full2": (
        "GeoLoop_TTA",
        {"tag": "full+double", "teacher_clock": "double"},
    ),
    "geoloop_sv": (
        "GeoLoop_TTA",
        {"tag": "shared", "conf_only_trizone": True, "use_unstable_repulsion": False, "rescue_box_mode": "shared"},
    ),
    "geoloop_sv2": (
        "GeoLoop_TTA",
        {"tag": "double", "conf_only_trizone": True, "use_unstable_repulsion": False, "teacher_clock": "double"},
    ),
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _sample_ids(coco, cat_ids: List[int], n: int, seed: int) -> List[int]:
    pool = sorted({ann["image_id"] for ann in coco.loadAnns(coco.getAnnIds(catIds=cat_ids))})
    rng = np.random.RandomState(seed)
    rng.shuffle(pool)
    return pool[: min(n, len(pool))]


def _safe_mean(vals) -> Optional[float]:
    ok = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.mean(ok)), 3) if ok else None


def _save_gz_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    os.replace(tmp, path)


def _compact_dets(dets: List[dict]) -> List[dict]:
    out = []
    for d in dets:
        b = d["bbox"]
        row = {
            "image_id": int(d["image_id"]),
            "category_id": int(d["category_id"]),
            "bbox": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2), round(float(b[3]), 2)],
            "score": round(float(d["score"]), 4),
        }
        if "_step" in d:
            row["_step"] = int(d["_step"])
        out.append(row)
    return out


def build_config(overrides: Optional[dict] = None) -> GeoLoopConfig:
    kwargs = {
        "lr": 3e-4,
        "m_lo": 0.9930,
        "m_hi": 0.9990,
        "m_floor": 0.930,
        "dm_cons": 0.0015,
        "dm_shift": 0.055,
        "use_sovp": False,
        "lambda_orth": 0.0,
        "alpha_base": 0.002,
        "alpha_drift": 0.032,
        "alpha_shift": 0.15,
        "shift_student_pull": 0.25,
        "shift_teacher_pull": 0.15,
        "resync_student_on_shift": False,
        "empty_starvation_rho": 0.65,
    }
    if overrides:
        kwargs.update(overrides)
    return GeoLoopConfig(**kwargs)


def run_benchmark(
    dataset: str,
    method_key: str,
    seed: int,
    data_root: Path,
    out_dir: Path,
    manifest_path: Path,
    model_id: str = "IDEA-Research/grounding-dino-tiny",
    local_files_only: bool = False,
) -> Path:
    from pycocotools.coco import COCO
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    engine_method, overrides = METHOD_PRESETS[method_key]
    job_id = f"{dataset}_{method_key}_{seed}"
    out_file = out_dir / "jobs" / f"{job_id}.json"
    if out_file.exists():
        print(f"[SKIP] {out_file} already exists.")
        return out_file

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    proc = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    base_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=local_files_only).cpu().eval()

    meta_env = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "geoloop_engine_sha256": _file_sha256(SRC_ROOT / "models" / "geoloop_engine.py"),
        "metrics_sha256": _file_sha256(SRC_ROOT / "eval" / "metrics.py"),
    }
    cfg = build_config(overrides)

    if dataset in ("voc_blur1k", "voc_disjoint_blur", "voc_clean", "voc_mild_blur", "exdark", "voc_long4952"):
        if dataset == "exdark":
            img_dir = data_root / "exdark"
            ds_coco = COCO(str(img_dir / "exdark_test_coco.json"))
        else:
            ds_coco = COCO(str(data_root / "voc2007" / "voc2007_test_coco.json"))
            img_dir = data_root / "voc2007" / "VOCdevkit" / "VOC2007" / "JPEGImages"

        cats = sorted(ds_coco.loadCats(ds_coco.getCatIds()), key=lambda x: x["id"])
        cids, cnms = [c["id"] for c in cats], [c["name"] for c in cats]
        total = 4952 if dataset == "voc_long4952" else 750 if dataset in ("voc_disjoint_blur", "voc_clean", "voc_mild_blur") else 1000

        if dataset == "exdark":
            img_ids = _sample_ids(ds_coco, cids, total, seed)
        elif dataset in ("voc_disjoint_blur", "voc_clean", "voc_mild_blur"):
            pool = sorted(ds_coco.getImgIds())[1000:]
            np.random.RandomState(81327).shuffle(pool)
            offset = (seed - 511) * total
            img_ids = pool[offset : offset + total]
        else:
            img_ids = sorted(ds_coco.getImgIds())[:total]
        assert len(set(img_ids)) == total

        corr_name = "clean" if dataset in ("exdark", "voc_clean") else "glass_blur"
        severity = 3 if dataset == "voc_mild_blur" else 1 if corr_name == "clean" else 5
        stream = [(iid, str(img_dir / ds_coco.imgs[iid]["file_name"]), corr_name, severity) for iid in img_ids]

        traces = []

        def _cb(step_1b, teacher, s_map, t_map, src_state, dets, ctrl, step_meta):
            row = {"step": int(step_1b)}
            row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in step_meta.items()})
            json.dumps(row, allow_nan=False)
            if step_1b == total:
                for params in (s_map, t_map):
                    if params:
                        assert torch.isfinite(torch.cat([p.detach().flatten() for p in params.values()])).all()
            traces.append(row)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        dets, teacher, st = run_gdino_stream(engine_method, base_model, proc, stream, cnms, cids, device, cfg, seed=seed, step_callback=_cb)
        del teacher

        ckpts = {}
        for n_cp in sorted(set([300, 600, total] + list(range(2000, total, 1000)))):
            d_cum = [{k: v for k, v in d.items() if k != "_step"} for d in dets if d.get("_step", -1) < n_cp]
            d_tail = [{k: v for k, v in d.items() if k != "_step"} for d in dets if max(0, n_cp - 300) <= d.get("_step", -1) < n_cp]
            tr_cp = traces[n_cp - 1] if n_cp - 1 < len(traces) else {}
            ckpts[str(n_cp)] = {
                "cumulative": eval_coco_full(ds_coco, img_ids[:n_cp], d_cum, cids, compute_ece=True),
                "tail300": eval_coco_full(ds_coco, img_ids[max(0, n_cp - 300) : n_cp], d_tail, cids, compute_ece=True),
                "updates_done": tr_cp.get("updates_done"),
                "elapsed_sec": tr_cp.get("elapsed_sec"),
            }
        _save_gz_json(out_dir / "preds" / f"{job_id}_preds.json.gz", _compact_dets(dets))
        _save_gz_json(out_dir / "traces" / f"{job_id}_trace.json.gz", traces)
        payload = {
            "dataset": dataset,
            "method": method_key,
            "seed": seed,
            "frames": total,
            "env": meta_env,
            "cfg": cfg.to_dict(),
            "checkpoints": ckpts,
            "final_cum_AP50": ckpts[str(total)]["cumulative"]["AP50"],
            "final_cum_AP": ckpts[str(total)]["cumulative"]["AP"],
            "final_tail300_AP50": ckpts[str(total)]["tail300"]["AP50"],
            "final_cum_D_ECE": ckpts[str(total)]["cumulative"]["D_ECE"],
            "stats": st,
        }

    elif dataset in ("coco_cont4", "coco_permuted"):
        coco = COCO(str(data_root / "coco" / "annotations" / "instances_val2017.json"))
        img_dir = data_root / "coco" / "val2017"
        seen_cats = sorted(coco.loadCats(coco.getCatIds(catNms=COCO_SEEN_12)), key=lambda x: x["id"])
        u10_cats = sorted(coco.loadCats(coco.getCatIds(catNms=COCO_UNSEEN_10)), key=lambda x: x["id"])
        s_ids, s_nms = [c["id"] for c in seen_cats], [c["name"] for c in seen_cats]
        u_ids, u_nms = [c["id"] for c in u10_cats], [c["name"] for c in u10_cats]

        excluded = set().union(*(manifest[k]["img_ids"] for k in ("disjoint_unseen10_probe", "disjoint_unseen30_probe", "disjoint_calib_200")))
        adapt_ids = [i for i in _sample_ids(coco, s_ids, 5000, seed) if i not in excluded][:800]
        assert len(set(adapt_ids)) == 800
        u10_probe = manifest["disjoint_unseen10_probe"]["img_ids"]
        assert len(set(adapt_ids) & set(u10_probe)) == 0

        domains = PERMUTED_4 if dataset == "coco_permuted" else SEVERE_4
        stream, slices = [], []
        for si, dom in enumerate(domains):
            ids_k = adapt_ids[si * 200 : (si + 1) * 200]
            s_lo = len(stream)
            for iid in ids_k:
                stream.append((iid, str(img_dir / coco.imgs[iid]["file_name"]), dom, 5))
            slices.append((f"S{si + 1}_{dom}", s_lo, len(stream), ids_k))

        traces = []

        def _cb(step_1b, teacher, s_map, t_map, src_state, dets, ctrl, step_meta):
            row = {"step": int(step_1b)}
            row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in step_meta.items()})
            json.dumps(row, allow_nan=False)
            if step_1b == 800:
                for params in (s_map, t_map):
                    if params:
                        assert torch.isfinite(torch.cat([p.detach().flatten() for p in params.values()])).all()
            traces.append(row)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        dets, teacher, st = run_gdino_stream(engine_method, base_model, proc, stream, s_nms, s_ids, device, cfg, seed=seed, step_callback=_cb)

        sl_res = {}
        for sname, s_lo, s_hi, ids_k in slices:
            d_sub = [{k: v for k, v in d.items() if k != "_step"} for d in dets if s_lo <= d.get("_step", -1) < s_hi]
            sl_res[sname] = eval_coco_full(coco, ids_k, d_sub, s_ids, compute_ece=True)

        seen_ap50 = _safe_mean([v["AP50"] for v in sl_res.values()])
        items_cln = [(iid, str(img_dir / coco.imgs[iid]["file_name"]), "clean", 1) for iid in u10_probe]
        items_shf = [(iid, str(img_dir / coco.imgs[iid]["file_name"]), SEVERE_4[i % 4], 5) for i, iid in enumerate(u10_probe)]
        m_cln = eval_coco_full(coco, u10_probe, eval_unseen_gdino(teacher, proc, items_cln, u_nms, u_ids, device, seed=999), u_ids, compute_ece=True)
        m_shf = eval_coco_full(coco, u10_probe, eval_unseen_gdino(teacher, proc, items_shf, u_nms, u_ids, device, seed=999), u_ids, compute_ece=True)
        del teacher

        _save_gz_json(out_dir / "preds" / f"{job_id}_seen.json.gz", _compact_dets(dets))
        _save_gz_json(out_dir / "traces" / f"{job_id}_trace.json.gz", traces)
        payload = {
            "dataset": dataset,
            "method": method_key,
            "seed": seed,
            "frames": 800,
            "domains": domains,
            "env": meta_env,
            "cfg": cfg.to_dict(),
            "seen_avg_AP50": seen_ap50,
            "seen_avg_AP": _safe_mean([v["AP"] for v in sl_res.values()]),
            "seen_avg_D_ECE": _safe_mean([v["D_ECE"] for v in sl_res.values()]),
            "slices": sl_res,
            "disjoint_u10_clean": m_cln,
            "disjoint_u10_shift": m_shf,
            "stats": st,
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved result to {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GeoLoop-SV2 continual test-time adaptation benchmark.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["voc_blur1k", "coco_cont4", "coco_permuted", "voc_disjoint_blur", "voc_clean", "voc_mild_blur", "exdark", "voc_long4952"],
    )
    parser.add_argument("--method", type=str, default="geoloop_sv2", choices=sorted(METHOD_PRESETS.keys()))
    parser.add_argument("--seed", type=int, default=102)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("GEOLOOP_DATA_ROOT", "./data")))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "configs" / "splits_manifest.json")
    parser.add_argument("--model-id", type=str, default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        dataset=args.dataset,
        method_key=args.method,
        seed=args.seed,
        data_root=args.data_root,
        out_dir=args.output_dir,
        manifest_path=args.manifest,
        model_id=args.model_id,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()
