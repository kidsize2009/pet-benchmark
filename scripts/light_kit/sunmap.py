"""Sun map (sun-free estimate / day) from the day plate, smooth, no outline."""
from __future__ import annotations

import cv2
import numpy as np

from . import model as M

SUN_RATIO_THRESHOLD = 1.25
SUN_MIN_Y = 780
SUN_MIN_AREA = 300
SUN_INPAINT_RADIUS = 15
SUN_SMOOTH_SIGMA = 8.0
SUN_CLAMP = (0.35, 1.0)


def build_sun_map(day: np.ndarray, alpha: np.ndarray) -> dict:
    """Return the 180x320 float sun map + the detected full-res patch mask.

    Bright sun patches on the rug/floor are detected on the day plate as
    local luminance maxima vs a wide gaussian (sigma 80), outside the glass.
    The sun-free estimate is made by inpainting those patches from the
    surrounding plate and blurring; the sun map is
    (smooth sun-free estimate + 1) / (smooth day + 1), clamped <= 1 so the map
    only ever removes sunlight.  It is smoothed again so no patch outline
    remains, and is exactly 1 away from the patches.
    """
    dayf = day.astype(np.float32)
    glass = alpha > 0
    lum = dayf.mean(axis=2)
    sm = cv2.GaussianBlur(lum, (0, 0), 80.0, borderType=cv2.BORDER_REPLICATE)
    ratio = lum / (sm + 1.0)
    mask = ((ratio > SUN_RATIO_THRESHOLD) & (~glass)).astype(np.uint8)
    mask[:SUN_MIN_Y, :] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= SUN_MIN_AREA:
            keep[lbl == i] = 1
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8), iterations=2)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    sunfree_raw = cv2.inpaint(day, keep, SUN_INPAINT_RADIUS, cv2.INPAINT_TELEA).astype(np.float32)
    sig = 10.0
    sfb = np.stack([cv2.GaussianBlur(sunfree_raw[..., c], (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
                    for c in range(3)], axis=-1)
    db = np.stack([cv2.GaussianBlur(dayf[..., c], (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
                   for c in range(3)], axis=-1)
    sr = (sfb + 1.0) / (db + 1.0)
    sr = np.clip(sr, SUN_CLAMP[0], SUN_CLAMP[1])
    sr[keep == 0] = 1.0
    sr = np.stack([cv2.GaussianBlur(sr[..., c], (0, 0), SUN_SMOOTH_SIGMA,
                                    borderType=cv2.BORDER_REPLICATE) for c in range(3)], axis=-1)
    sr = np.clip(sr, SUN_CLAMP[0], SUN_CLAMP[1])
    # force far pixels back to exactly 1 (smooth transition kept near the patch)
    far = cv2.dilate(keep, np.ones((9, 9), np.uint8), iterations=8) == 0
    sr[far] = 1.0
    sr = np.stack([cv2.GaussianBlur(sr[..., c], (0, 0), 4.0,
                                    borderType=cv2.BORDER_REPLICATE) for c in range(3)], axis=-1)
    sr = np.clip(sr, SUN_CLAMP[0], 1.0)
    low = cv2.resize(sr, (M.LIGHTMAP_W, M.LIGHTMAP_H), interpolation=cv2.INTER_AREA)
    low = np.clip(low, SUN_CLAMP[0], 1.0).astype(np.float32)
    return {"map": low, "mask": keep, "full_preview": sr}


def apply_sun_map(base_rgb: np.ndarray, sun_low: np.ndarray, dog_mask: np.ndarray,
                  strength: float) -> np.ndarray:
    """Multiply non-dog pixels by mix(1, sun_map, strength)."""
    sm = M.upsample_lightmap(sun_low)
    k = np.clip(strength * (~dog_mask).astype(np.float32), 0.0, 1.0)[..., None]
    return base_rgb * (1.0 - k * (1.0 - sm))
