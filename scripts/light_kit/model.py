"""Reference model math for the PawScreen light kit.

All look operations are one-pass GLES-3.0-friendly:
  tone LUT -> 3x3 matrix + offset -> low-res light map multiply ->
  window glass composite -> dog/sun masks -> output clamp + dither.
"""
from __future__ import annotations

import cv2
import numpy as np

LIGHTMAP_W, LIGHTMAP_H = 180, 320
GLASS_BOX = (25, 385, 182, 897)


def upsample_lightmap(lm: np.ndarray, w: int = 720, h: int = 1280) -> np.ndarray:
    """Bilinear map sampling matching GLES texture() with CLAMP_TO_EDGE.

    lm has shape (H2, W2, 3). Output texture coordinate u=(x+0.5)/W maps to
    texel coordinate u*W2 - 0.5 (pixel centers at (i+0.5)/W2).
    """
    lm = np.asarray(lm, dtype=np.float32)
    h2, w2 = lm.shape[:2]
    xs = (np.arange(w, dtype=np.float32) + 0.5) * (w2 / w) - 0.5
    ys = (np.arange(h, dtype=np.float32) + 0.5) * (h2 / h) - 0.5
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    tx = (xs - x0).astype(np.float32)
    ty = (ys - y0).astype(np.float32)
    x0c = np.clip(x0, 0, w2 - 1)
    x1c = np.clip(x0 + 1, 0, w2 - 1)
    y0c = np.clip(y0, 0, h2 - 1)
    y1c = np.clip(y0 + 1, 0, h2 - 1)
    a = lm[y0c][:, x0c]
    b = lm[y0c][:, x1c]
    c = lm[y1c][:, x0c]
    d = lm[y1c][:, x1c]
    tx = tx[None, :, None]
    ty = ty[:, None, None]
    return a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + d * tx * ty


def apply_lut_matrix(day: np.ndarray, luts: np.ndarray, matrix: np.ndarray,
                     offset: np.ndarray, lightmap: np.ndarray | None = None) -> np.ndarray:
    """Tone LUT -> 3x3 matrix + offset -> light map multiply. Returns float RGB 0..255 (unclamped)."""
    day = np.asarray(day)
    luts = np.asarray(luts, dtype=np.float32)
    out = np.empty(day.shape[:2] + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = luts[c][day[..., c]]
    m = np.asarray(matrix, dtype=np.float32)
    b = np.asarray(offset, dtype=np.float32)
    r = out @ m.T + b
    if lightmap is not None:
        r = r * upsample_lightmap(lightmap) if lightmap.shape[:2] != day.shape[:2] else r * lightmap
    return r


def apply_look(day: np.ndarray, look: dict, kit: dict, clip_track: np.ndarray | None = None,
               day_plate: np.ndarray | None = None, glass_mask: np.ndarray | None = None,
               glass_view: np.ndarray | None = None, dither: bool = True) -> np.ndarray:
    """One-pass look on a 720x1280 RGB uint8 day frame (composited if patch clip).

    look: dict from light_kit.json['looks'][name]
    kit: loaded textures + loops from light_kit.json
    clip_track: optional occlusion track crop (bool HxW glass box) for this frame.
    """
    day = np.asarray(day, dtype=np.uint8)
    luts = np.asarray(look["tone_curves"], dtype=np.float32)
    matrix = np.asarray(look["matrix"], dtype=np.float32)
    offset = np.asarray(look["offset"], dtype=np.float32)
    lm = look.get("_lightmap")
    if lm is None:
        lm = kit["lightmaps"][look["light_map"]]
    out = apply_lut_matrix(day, luts, matrix, offset, lm)
    out = np.clip(out, 0.0, 255.0)

    # glass composite (static mask, dog/occlusion rejection)
    if glass_mask is not None and glass_view is not None:
        alpha = glass_mask.astype(np.float32) / 255.0
        occ = np.zeros(day.shape[:2], dtype=bool)
        if clip_track is not None:
            x0, y0, x1, y1 = GLASS_BOX
            occ[y0:y1, x0:x1] = clip_track
        elif day_plate is not None:
            diff = np.max(np.abs(day.astype(np.int16) - day_plate.astype(np.int16)), axis=2)
            occ = diff > 25
            if look.get("_dog_dilate", 0):
                occ = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8),
                                 iterations=int(look["_dog_dilate"])) > 0
        a = alpha * (~occ).astype(np.float32)
        x0, y0, x1, y1 = GLASS_BOX
        gv = np.zeros_like(out)
        gv[y0:y1, x0:x1] = glass_view
        out = out + a[..., None] * (gv - out)

    if dither and look.get("_dither", False):
        out = out + dither_noise(day.shape[1], day.shape[0])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def dither_noise(w: int, h: int) -> np.ndarray:
    """Shader-style ordered 8-bit dither in +/-0.5 LSB (Bayer 4x4)."""
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
    tile = (bayer + 0.5) / 16.0 - 0.5
    return np.tile(tile, (h // 4 + 1, w // 4 + 1))[:h, :w, None].astype(np.float32)
