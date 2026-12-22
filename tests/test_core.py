from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from datasets.corruptions import ALL_15_CORRUPTIONS, apply_corruption
from eval.metrics import _iou_xywh_pair
from models.geoloop_engine import CLISSController, GeoLoopConfig, cxcywh_to_xyxy_np, extract_domain_stat, per_class_nms_np


class TestGeoLoopCore(unittest.TestCase):
    def test_deterministic_corruptions(self):
        rng = np.random.RandomState(7)
        img = Image.fromarray(rng.randint(0, 256, size=(96, 128, 3), dtype=np.uint8), mode="RGB")
        for name in ("glass_blur", "motion_blur", "gaussian_noise", "heavy_fog", "low_light"):
            out1 = np.asarray(apply_corruption(img, name, severity=5, seed=102))
            out2 = np.asarray(apply_corruption(img, name, severity=5, seed=102))
            self.assertEqual(out1.shape, (96, 128, 3))
            self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(len(ALL_15_CORRUPTIONS), 15)

    def test_box_ops_and_nms(self):
        boxes_cxcywh = np.array([[0.5, 0.5, 0.4, 0.4], [0.51, 0.51, 0.4, 0.4], [0.15, 0.15, 0.1, 0.1]], dtype=np.float32)
        xyxy = cxcywh_to_xyxy_np(boxes_cxcywh)
        scores = np.array([0.85, 0.62, 0.48], dtype=np.float32)
        labels = np.array([0, 0, 1], dtype=np.int64)
        _, _, _, keep = per_class_nms_np(xyxy, labels, scores, iou_thresh=0.5)
        self.assertEqual(sorted(keep.tolist()), [0, 2])

        ious = _iou_xywh_pair(np.array([[10.0, 10.0, 20.0, 20.0]], dtype=np.float32), np.array([[10.0, 10.0, 20.0, 20.0]], dtype=np.float32))
        self.assertAlmostEqual(float(ious[0, 0]), 1.0, places=5)

    def test_shift_monitor_and_config(self):
        cfg = GeoLoopConfig(teacher_clock="double", conf_only_trizone=True, use_sovp=False, lambda_orth=0.0)
        self.assertEqual(cfg.tau_hi, 0.40)
        self.assertEqual(cfg.m_floor, 0.930)
        ctrl = CLISSController(cfg)
        rng = np.random.RandomState(42)
        for _ in range(35):
            frame = Image.fromarray(rng.randint(110, 145, size=(64, 64, 3), dtype=np.uint8), mode="RGB")
            feat = extract_domain_stat(frame)
            self.assertEqual(feat.shape, (18,))
            alpha_t, m_t, gate = ctrl.step(feat, geo_health=1.0, student_drift=0.01, teacher_drift=0.01)
            self.assertTrue(np.isfinite(alpha_t) and np.isfinite(m_t) and np.isfinite(gate))


if __name__ == "__main__":
    unittest.main()
