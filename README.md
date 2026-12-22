# GeoLoop-SV2: Teacher Update Frequency and Online Adaptation under Sparse Pseudo-Labels for Open-Vocabulary Object Detection

Official PyTorch implementation, theoretical verification scripts, benchmark split manifests, and summary evaluation results for **GeoLoop-SV2**.

![Framework Overview](figures/fig1_framework_overview.png)

## Overview

Single-frame ($B = 1$) continual test-time adaptation (CTTA) for open-vocabulary object detection often stalls under severe image degradation. When teacher confidence drops below a fixed hard threshold, most incoming frames produce zero pseudo-labels and are skipped, stretching the teacher's effective frame-scale half-life while starving the student of gradient updates.

Building on Grounding DINO Swin-T (updating only the `59,712` non-text normalization affine parameters, `0.035%` of `172.9M` parameters), this repository studies the multiplicative coupling between frame skipping and exponential moving average (EMA) teacher inertia, and implements **GeoLoop-SV2**:

- **Single-View Collapse-Gated Tri-Zone Supervision**: Operates on a single weakly augmented teacher forward pass per frame, partitioning candidate queries into high-confidence anchors, non-overlapping soft-rescued positives, and a query-masked twilight ignore zone.
- **Photometric Shift Control & Squared Teacher Momentum**: Combines an 18-dimensional CPU photometric shift monitor and post-step source anchoring with squared frame-scale EMA momentum $q_t = \max(0.93, m_t^2)$.
- **Controlled Decoupling Suite**: Includes half-life-matched skip-compensated hard-threshold controls (`Skip-Comp. Hard2`), asymptotic-momentum-matched baselines (`Matched-EMA` / `Matched-EMA2`), and two-view horizontal-flip geometric-consistency ablations (`GeoLoop-Full` / `GeoLoop-Full2`).

## Summary of Experimental Results

### 1. Four-Seed Held-Out Evaluation (Seeds 102, 202, 302, 402 on RTX 2080 Ti)

| Method | Views | VOC-1k Glass Blur AP50 | VOC-1k mAP | VOC-1k $H_{\mathrm{eff}}$ (frames) | COCO Cont4 Seen AP50 | COCO U10-Clean / Shift | Dual-Bench Mean AP50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DESA-TTA (unified budget) | 1 | 27.78 | 18.37 | 821.7 | 32.45 | 71.75 / 40.91 | 30.12 |
| Matched-EMA | 1 | 30.65 | 20.66 | 175.6 | 33.32 | 71.45 / 40.76 | 31.99 |
| Hard-Thresh2 | 1 | 32.18 | 21.74 | 109.7 | 33.79 | 71.09 / 40.15 | 32.99 |
| Matched-EMA2 | 1 | 33.57 | 22.71 | 83.2 | 33.82 | 70.64 / 40.07 | 33.69 |
| Skip-Comp. Hard2 | 1 | 33.54 | 22.83 | 72.7 | **34.07** | 71.02 / 39.77 | 33.81 |
| GeoLoop-Full (2-view ablation) | 2 | 33.51 | 22.71 | 110.2 | 33.46 | 71.63 / 40.55 | 33.49 |
| GeoLoop-Full2 (2-view ablation) | 2 | 35.07 | 23.89 | 56.9 | 34.00 | 71.36 / 40.53 | 34.54 |
| GeoLoop-SV | 1 | 34.54 | 23.43 | 128.4 | 33.55 | 71.54 / 40.58 | 34.04 |
| **GeoLoop-SV2** | **1** | **36.36** | **24.80** | **71.2** | 33.93 | 71.55 / 40.56 | **35.14** |

### 2. Multi-Seed Confirmatory Evaluation (102 Runs on Fresh Seeds 511-515)

| Method | Disjoint VOC-750 Blur ($n=5$) | Permuted COCO Cont4 ($n=5$) | Real Low-Light ExDark ($n=3$) | Clean VOC-750 ($n=3$) | Mild VOC-750 Blur ($n=3$) | 5-Regime Mean AP50 | VOC-4,952 Long ($n=2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot | 21.85 | 25.00 | 66.65 | 83.72 | 32.03 | 47.50 | 28.08 |
| GeoLoop-Full (2-view) | 31.45 | 33.63 | 70.64 | 85.64 | 38.64 | 52.00 | 36.73 |
| Skip-Comp. Hard2 | 30.87 | 33.76 | 70.99 | 85.70 | 41.52 | 52.57 | 37.50 |
| **GeoLoop-SV2** | **33.39** | **34.22** | **71.21** | **85.75** | **42.62** | **53.44** | **37.64** |

![Trajectories and Update Coverage](figures/fig3_trajectories_and_updates.png)

## Repository Structure

```text
GeoLoop-SV2/
|-- configs/
|   `-- splits_manifest.json          # Disjoint unseen-class probes and calibration image IDs
|-- figures/                          # Framework diagram, empirical plots, and qualitative examples
|-- results/
|   |-- verified_metrics.json         # Aggregated metrics across held-out and confirmatory suites
|   |-- confirmatory_102runs.csv      # Per-run metrics for the 102-run confirmatory benchmark
|   `-- theory_verification.json      # Output of symbolic and numerical theory checks
|-- scripts/
|   |-- run_benchmark.py              # Unified online adaptation CLI runner
|   `-- verify_theory.py              # SymPy + Monte Carlo verification of Propositions 1-3 & Lemma 1
|-- src/
|   |-- datasets/corruptions.py       # Deterministic COCO-C / VOC-C online corruptions
|   |-- eval/metrics.py               # COCO AP, D-ECE, LaECE, and Brier evaluation
|   `-- models/
|       |-- geoloop_engine.py         # Online adaptation loop, tri-zone loss, and shift monitor
|       `-- yoloworld_adapter.py      # Differentiable YOLO-World-v2 wrapper for cross-architecture tests
|-- tests/
|   `-- test_core.py                  # Unit tests (no GPU or external datasets required)
|-- requirements.txt
`-- LICENSE
```

## Installation

Python 3.10+ and PyTorch 2.1+ with CUDA support are recommended:

```bash
pip install -r requirements.txt
```

Run the self-contained unit tests and symbolic/numerical theory verification without downloading datasets:

```bash
python -m unittest discover -s tests -v
python scripts/verify_theory.py
```

## Dataset Preparation

Set `--data-root` (or the `GEOLOOP_DATA_ROOT` environment variable) to a directory structured as follows:

```text
<DATA_ROOT>/
|-- voc2007/
|   |-- voc2007_test_coco.json
|   `-- VOCdevkit/VOC2007/JPEGImages/*.jpg
|-- coco/
|   |-- annotations/instances_val2017.json
|   `-- val2017/*.jpg
`-- exdark/
    |-- exdark_test_coco.json
    `-- <ClassDir>/*
```

The base detector weights (`IDEA-Research/grounding-dino-tiny`) are loaded automatically via Hugging Face `transformers` (pass `--local-files-only` when running on offline compute nodes with cached weights).

## Running Online Adaptation

Evaluate **GeoLoop-SV2** on 1,000-frame PASCAL VOC-2007-C severity-5 glass blur (`seed=102`):

```bash
python scripts/run_benchmark.py \
    --dataset voc_blur1k \
    --method geoloop_sv2 \
    --seed 102 \
    --data-root /path/to/data \
    --output-dir outputs
```

Evaluate on the 800-frame 4-stage continual COCO stream (`heavy_fog -> motion_blur -> gaussian_noise -> low_light`) with zero-overlap unseen-class probes:

```bash
python scripts/run_benchmark.py \
    --dataset coco_cont4 \
    --method geoloop_sv2 \
    --seed 102 \
    --data-root /path/to/data \
    --output-dir outputs
```

Other benchmark protocols (`coco_permuted`, `voc_disjoint_blur`, `voc_clean`, `voc_mild_blur`, `exdark`, `voc_long4952`) and comparison methods (`zeroshot`, `desa_tta`, `matched_ema`, `matched_ema2`, `hard_thresh2`, `skip_comp_hard2`, `geoloop_full`, `geoloop_full2`, `geoloop_sv`) can be selected directly via `--dataset` and `--method`.

## License

Released under the [MIT License](LICENSE).
