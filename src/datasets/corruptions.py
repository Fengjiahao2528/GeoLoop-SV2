#!/usr/bin/env python3
"""
Standard 15 Common Corruptions (Michaelis et al., Benchmarking Robustness in Object Detection:
COCO-C / VOC-C) + Extreme Adverse Conditions, deterministic per-image, zero extra disk storage.

Supported corruption families:
  - Noise   : gaussian_noise, shot_noise, impulse_noise
  - Blur    : defocus_blur, glass_blur, motion_blur, zoom_blur
  - Weather : snow, frost, fog, brightness
  - Digital : contrast, elastic_transform, pixelate, jpeg_compression
  - Extra   : low_light (severe gamma/exposure drop), heavy_fog (severe atmospheric veil)
"""

from __future__ import annotations

import io
import math
from typing import Dict, List
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as nd_zoom

CORRUPTION_GROUPS: Dict[str, List[str]] = {
    "Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}

ALL_15_CORRUPTIONS: List[str] = [
    c for grp in ("Noise", "Blur", "Weather", "Digital") for c in CORRUPTION_GROUPS[grp]
]


def _plasma_fractal(mapsize: int = 256, wibbledecay: float = 3.0, rng: np.random.RandomState = None) -> np.ndarray:
    assert (mapsize & (mapsize - 1)) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float32)
    maparray[0, 0] = 0.0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(arr):
        return arr / 4.0 + wibble * rng.uniform(-wibble, wibble, arr.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        drgrid = maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize]
        ulgrid = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(ltsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2:mapsize:stepsize, 0:mapsize:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay

    maparray -= maparray.min()
    return maparray / max(maparray.max(), 1e-6)


def _disk_kernel(radius: float) -> np.ndarray:
    r = max(1, int(math.ceil(radius)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    k = (x * x + y * y <= radius * radius).astype(np.float32)
    return k / max(float(k.sum()), 1.0)


def apply_corruption(img: Image.Image, name: str, severity: int = 5, seed: int = 42) -> Image.Image:
    """Apply deterministic standard COCO-C / VOC-C corruption (severity in 1..5)."""
    if name in ("clean", "none", None):
        return img.convert("RGB")
    sev = int(np.clip(severity, 1, 5))
    rng = np.random.RandomState(seed)
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    if name == "gaussian_noise":
        c = [0.08, 0.12, 0.18, 0.26, 0.38][sev - 1]
        out = np.clip(arr + rng.normal(0.0, c, size=arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "shot_noise":
        c = [60, 25, 12, 5, 3][sev - 1]
        out = np.clip(rng.poisson(np.maximum(arr, 0.0) * c) / float(c), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "impulse_noise":
        c = [0.03, 0.06, 0.09, 0.17, 0.27][sev - 1]
        out = arr.copy()
        prob = rng.uniform(0.0, 1.0, size=(h, w, 1))
        out = np.where(prob < c * 0.5, 0.0, out)
        out = np.where((prob >= c * 0.5) & (prob < c), 1.0, out)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "defocus_blur":
        r, alias = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][sev - 1]
        k = _disk_kernel(r)
        k = cv2.GaussianBlur(k, (0, 0), sigmaX=alias)
        k /= max(float(k.sum()), 1e-6)
        out = np.clip(cv2.filter2D(arr, -1, k), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "glass_blur":
        sigma, max_d, iters = [(0.7, 1, 2), (0.9, 2, 1), (1.0, 2, 3), (1.1, 3, 2), (1.5, 4, 2)][sev - 1]
        x = cv2.GaussianBlur((arr * 255.0).astype(np.uint8), (0, 0), sigmaX=sigma)
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        for _ in range(iters):
            dy = rng.randint(-max_d, max_d + 1, size=(h, w))
            dx = rng.randint(-max_d, max_d + 1, size=(h, w))
            ny = np.clip(yy + dy, 0, h - 1)
            nx = np.clip(xx + dx, 0, w - 1)
            x = x[ny, nx]
        out = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma)
        return Image.fromarray(out)

    if name == "motion_blur":
        ksize = [10, 15, 19, 23, 27][sev - 1]
        angle = rng.uniform(-45.0, 45.0)
        k = np.zeros((ksize, ksize), dtype=np.float32)
        k[ksize // 2, :] = 1.0 / ksize
        M = cv2.getRotationMatrix2D((ksize / 2.0, ksize / 2.0), angle, 1.0)
        k = cv2.warpAffine(k, M, (ksize, ksize))
        k /= max(float(k.sum()), 1e-6)
        out = np.clip(cv2.filter2D(arr, -1, k), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "zoom_blur":
        factors = [
            np.arange(1.0, 1.11, 0.01),
            np.arange(1.0, 1.16, 0.01),
            np.arange(1.0, 1.21, 0.02),
            np.arange(1.0, 1.26, 0.02),
            np.arange(1.0, 1.33, 0.03),
        ][sev - 1]
        acc = np.zeros_like(arr)
        for zf in factors:
            zh, zw = int(round(h * zf)), int(round(w * zf))
            resized = cv2.resize(arr, (zw, zh), interpolation=cv2.INTER_LINEAR)
            y0 = (zh - h) // 2
            x0 = (zw - w) // 2
            acc += resized[y0:y0 + h, x0:x0 + w]
        out = np.clip((arr + acc) / (len(factors) + 1.0), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "snow":
        c = [(0.1, 0.3, 3, 0.5, 10, 4, 0.8),
             (0.2, 0.3, 2, 0.5, 12, 4, 0.7),
             (0.55, 0.3, 4, 0.9, 12, 8, 0.7),
             (0.55, 0.3, 4.5, 0.85, 12, 8, 0.65),
             (0.55, 0.3, 2.5, 0.85, 12, 12, 0.55)][sev - 1]
        snow_layer = rng.normal(loc=c[0], scale=c[1], size=(h, w)).astype(np.float32)
        snow_layer = cv2.GaussianBlur(snow_layer, (0, 0), sigmaX=c[2])
        snow_layer[snow_layer < c[3]] = 0.0
        ksize = int(c[4]) | 1
        k = np.zeros((ksize, ksize), dtype=np.float32)
        k[ksize // 2, :] = 1.0 / ksize
        M = cv2.getRotationMatrix2D((ksize / 2.0, ksize / 2.0), rng.uniform(-65, -25), 1.0)
        k = cv2.warpAffine(k, M, (ksize, ksize))
        k /= max(float(k.sum()), 1e-6)
        snow_layer = cv2.filter2D(snow_layer, -1, k)
        snow_layer = np.clip(snow_layer, 0.0, 1.0)[..., None]
        gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        base = c[6] * arr + (1.0 - c[6]) * np.maximum(arr, gray * 1.5 + 0.5)
        out = np.clip(base + snow_layer + np.rot90(snow_layer, k=2), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "frost":
        a, b = [(1.0, 0.4), (0.8, 0.6), (0.7, 0.7), (0.65, 0.7), (0.6, 0.75)][sev - 1]
        # Procedural crystalline frost veil (no external frost.jpg asset dependency)
        p1 = _plasma_fractal(256, 2.0, rng)
        p2 = cv2.resize(p1, (w, h), interpolation=cv2.INTER_LINEAR)
        frost_tex = np.clip(0.55 + 0.45 * p2 + rng.normal(0.0, 0.06, size=(h, w)), 0.0, 1.0).astype(np.float32)
        frost_rgb = np.stack([frost_tex * 0.94, frost_tex * 0.97, frost_tex], axis=-1)
        out = np.clip(a * arr + b * frost_rgb, 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "fog":
        c = [(1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][sev - 1]
        max_val = float(arr.max()) if arr.max() > 1e-4 else 1.0
        pf = _plasma_fractal(256, c[1], rng)
        pf = cv2.resize(pf, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        out = arr + c[0] * pf
        out = np.clip(out * max_val / (max_val + c[0]), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "heavy_fog":
        # Strong atmospheric haze + depth-like veil (matching Phase-1 severe fog)
        pf = _plasma_fractal(256, 1.5, rng)
        pf = cv2.resize(pf, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        veil = 0.88
        alpha = np.clip(0.58 + 0.25 * pf, 0.45, 0.86)
        out = np.clip(arr * (1.0 - alpha) + veil * alpha, 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "brightness":
        c = [0.1, 0.2, 0.3, 0.4, 0.5][sev - 1]
        hsv = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] + c * 255.0, 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return Image.fromarray(out)

    if name == "low_light":
        gamma = [1.6, 2.0, 2.5, 3.0, 3.5][sev - 1]
        scale = [0.70, 0.58, 0.48, 0.38, 0.30][sev - 1]
        out = np.clip((np.maximum(arr, 1e-6) ** gamma) * scale + rng.normal(0.0, 0.015, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "contrast":
        c = [0.4, 0.3, 0.2, 0.1, 0.05][sev - 1]
        means = arr.mean(axis=(0, 1), keepdims=True)
        out = np.clip((arr - means) * c + means, 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    if name == "elastic_transform":
        alpha_s, sigma_s = [(0.15, 0.04), (0.20, 0.04), (0.08, 0.02), (0.12, 0.02), (0.16, 0.02)][sev - 1]
        s = min(h, w)
        dx = gaussian_filter((rng.rand(h, w) * 2 - 1).astype(np.float32), sigma_s * s) * (alpha_s * s)
        dy = gaussian_filter((rng.rand(h, w) * 2 - 1).astype(np.float32), sigma_s * s) * (alpha_s * s)
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        out = cv2.remap((arr * 255.0).astype(np.uint8), xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return Image.fromarray(out)

    if name == "pixelate":
        c = [0.6, 0.5, 0.4, 0.3, 0.25][sev - 1]
        small = rgb.resize((max(8, int(w * c)), max(8, int(h * c))), Image.BOX)
        return small.resize((w, h), Image.NEAREST)

    if name == "jpeg_compression":
        q = [25, 18, 15, 10, 7][sev - 1]
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    raise ValueError(f"Unknown corruption name: {name}")
