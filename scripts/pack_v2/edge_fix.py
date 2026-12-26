# -*- coding: utf-8 -*-
"""Stage 6c/6d edge-aware fill of the no-source warp band.

Every measured transform is a ~1.02 centred zoom, so the warped canvas has a
band with no source pixels (top ~14, bottom ~13-14, left 7-8, right 8-9
rows/cols).  The fill uses the phase plate everywhere in the fill zone (the
no-source band plus the 5c-style 8 px feather into valid pixels), except where
the dog is present in that frame: there the clamped source (inside the band) or
the real source (valid pixels) is used, feathered over ~3 px.

The dog mask comes from the raw source per frame (not from the clip's swept
union and not from a per-pixel plate residual): temporal background-median
deviation catches the moving dog, and only a very high static foreground
residual (>150, far above room shadows/light changes, max ~148 on the 22
affected clips) recovers a stationary dog such as MK-S-61_v2.  A raw dog mask
is dilated 4 px, OR-ed with its +/-1 neighbours (temporal max) and Gaussian
feathered (sigma 3 px).
"""
import hashlib
import math
import numpy as np

import paths as P

_ET = P.cfg()["thresholds"]["edge_fill"]
EDGE_FEATHER = int(P.cfg()["render"]["edge_feather"])
DEV_T = float(_ET["dev_t"])       # temporal deviation from raw background median
RES_T = float(_ET["res_t"])       # stationary-dog residual vs plate (after global offset)
DOG_DILATE = int(_ET["dilate"])
DOG_SIGMA = float(_ET["sigma"])
MASK_BAND = int(_ET["mask_band"])


def dilate_bool(mask, r=1):
    """Chebyshev dilation by r px (square structure element)."""
    if r <= 0 or not mask.any():
        return mask.copy()
    out = mask.copy()
    for i in range(1, r + 1):
        out[:, i:] |= mask[:, :-i]
        out[:, :-i] |= mask[:, i:]
    src = out.copy()
    for i in range(1, r + 1):
        out[i:, :] |= src[:-i, :]
        out[:-i, :] |= src[i:, :]
    return out


def gaussian_mask(mask, sigma=DOG_SIGMA):
    """Separable Gaussian blur of a boolean mask -> float32 [0,1] full image."""
    out = np.zeros(mask.shape, np.float32)
    if not mask.any():
        return out
    r = int(math.ceil(3.0 * sigma))
    kx = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(kx * kx) / (2.0 * sigma * sigma))
    k /= k.sum()
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y0 = max(0, int(ys.min()) - r); y1 = min(h, int(ys.max()) + r + 1)
    x0 = max(0, int(xs.min()) - r); x1 = min(w, int(xs.max()) + r + 1)
    sub = mask[y0:y1, x0:x1].astype(np.float32)
    sh, sw = sub.shape
    # At the frame border replicate the edge mask (no dog fade-out into the
    # frame boundary); at the inner dog boundary pad with zero for feathering.
    pad = np.zeros((sh, sw + 2 * r), np.float32)
    pad[:, r:r + sw] = sub
    if x0 == 0:
        pad[:, :r] = sub[:, :1]
    if x1 == w:
        pad[:, r + sw:] = sub[:, -1:]
    tmp = np.zeros((sh, sw), np.float32)
    for i, wi in enumerate(k):
        tmp += wi * pad[:, i:i + sw]
    pad2 = np.zeros((sh + 2 * r, sw), np.float32)
    pad2[r:r + sh, :] = tmp
    if y0 == 0:
        pad2[:r, :] = tmp[:1, :]
    if y1 == h:
        pad2[r + sh:, :] = tmp[-1:, :]
    res = np.zeros((sh, sw), np.float32)
    for i, wi in enumerate(k):
        res += wi * pad2[i:i + sh, :]
    out[y0:y1, x0:x1] = res
    return out


class DogMasker:
    """Per-frame dog mask in the edge band, computed from the raw source."""

    def __init__(self, stem, phase, n=None, plate=None, union=None, band=MASK_BAND):
        import edge_lib as EL
        self.C = EL.C
        self.g = EL.BandGeom(band)
        if n is None:
            n = int(EL.C.frames_of(stem))
        self.n = int(n)
        rawb, rc, _path, _p, _note = EL.raw_band_frames(self.g, stem, self.n)
        raw = rawb.astype(np.float32)
        bg = np.median(raw[::max(1, self.n // 31)], axis=0)
        ratio = None
        if phase in ("morning", "evening"):
            rr = EL.C.phase_ratio(phase)
            ratio = rr[self.g.y, self.g.x].astype(np.float32)
        pl = EL.C.load_plate(phase) if plate is None else plate
        pb = pl[self.g.y, self.g.x].astype(np.float32)
        if union is None:
            union = EL.C.load_union(stem)
        ub = union[self.g.y, self.g.x]
        room = rc["valid"] & ~ub
        if int(room.sum()) < 200:
            room = rc["valid"]
        band_masks = []
        for i in range(self.n):
            r0 = raw[i]
            diff0 = r0 - bg
            shift = np.median(diff0, axis=0)
            dev = np.abs(diff0 - shift).max(axis=1)
            rm = r0 * ratio if ratio is not None else r0
            if int(room.sum()) > 0:
                off = np.median((rm - pb)[room], axis=0)
            else:
                off = np.zeros(3, np.float32)
            res = np.abs(rm - off[None, :] - pb).max(axis=1)
            band_masks.append((dev > DEV_T) | (res > RES_T))
        h, w = EL.H_, EL.W_
        self.gy, self.gx = self.g.y, self.g.x
        self._alpha = []
        for t in range(self.n):
            m = band_masks[t]
            if t > 0:
                m = m | band_masks[t - 1]
            if t + 1 < self.n:
                m = m | band_masks[t + 1]
            if not m.any():
                self._alpha.append(np.zeros(self.g.B, np.uint8))
                continue
            full = np.zeros((h, w), bool)
            full[self.gy, self.gx] = m
            full = dilate_bool(full, DOG_DILATE)
            alpha = gaussian_mask(full, DOG_SIGMA)
            self._alpha.append(
                np.clip(np.round(alpha[self.gy, self.gx] * 255.0), 0, 255).astype(np.uint8))

    def alpha(self, idx, rect=None, shape=None):
        band = self._alpha[min(max(int(idx), 0), self.n - 1)]
        if rect is not None:
            x0, y0, x1, y1 = rect
            shp = (y1 - y0, x1 - x0) if shape is None else shape
            out = np.zeros(shp, np.float32)
            sel = ((self.gy >= y0) & (self.gy < y1) &
                   (self.gx >= x0) & (self.gx < x1))
            if sel.any():
                out[self.gy[sel] - y0, self.gx[sel] - x0] = \
                    band[sel].astype(np.float32) / 255.0
            return out
        if shape is None:
            shape = (self.C.H, self.C.W)
        out = np.zeros(shape, np.float32)
        out[self.gy, self.gx] = band.astype(np.float32) / 255.0
        return out


def stretch_spec(take):
    """Config record for a take whose dog is cut by the right frame border."""
    return (P.cfg().get("edge_stretch") or {}).get(take)


class EdgeStretch:
    """Right-border fill for a dog that the raw frame itself cuts off.

    The ~1.02 zoom leaves 8-9 columns with no source pixels.  Clamping them
    draws horizontal stripes on a tail or a paw, so inside the listed rows the
    last ``width`` columns are stretched smoothly until the last raw column
    lands on the last pack column (under 10 % at the border, 0 at the start).
    """

    def __init__(self, spec, p, shape):
        h, w = shape
        self.x0 = w - int(spec["width"])
        y0, y1 = spec["rows"]
        r = int(spec["ramp"])
        self.ya, self.yb = max(0, y0 - r), min(h, y1 + r)
        ys = np.arange(self.ya, self.yb, dtype=np.float32)
        a = np.clip(np.minimum((ys - (y0 - r)) / r, ((y1 + r) - ys) / r), 0, 1)
        self.alpha = (a * a * (3 - 2 * a))[:, None, None].astype(np.float32)
        xs = np.arange(self.x0, w, dtype=np.float32)
        k = ((xs - self.x0) / float(w - 1 - self.x0)) ** 1.5
        over = p[0] * (w - 1) + p[2] - (w - 1.001)
        u = p[0] * xs + p[2] - max(0.0, over) * k
        v = p[4] * ys + p[5]
        iu = np.floor(u).astype(np.int32)
        iv = np.floor(v).astype(np.int32)
        gu, gv = np.meshgrid(iu, iv)
        tu, tv = np.meshgrid(u - iu, v - iv)
        self.coords = (gu, gv, tu[..., None], tv[..., None], None)

    def apply(self, f, raw, ratio=None):
        import resample as RS
        g, _ = RS.warp_lanczos(raw, self.coords)
        if ratio is not None:
            g = g * ratio[self.ya:self.yb, self.x0:]
        out = f.astype(np.float32)
        part = out[self.ya:self.yb, self.x0:]
        out[self.ya:self.yb, self.x0:] = part + (g - part) * self.alpha
        return out


_FEATHER_CACHE = {}


def feather_from_valid(valid):
    """5c-style 8 px feather: 1 in the no-source band, linear to 0 outside."""
    inv = ~valid
    if not inv.any():
        return np.zeros(valid.shape, np.float32)
    key = (valid.shape, hashlib.blake2b(
        np.packbits(valid.reshape(-1)).tobytes(), digest_size=16).digest())
    if key in _FEATHER_CACHE:
        return _FEATHER_CACHE[key]
    a = np.zeros(valid.shape, np.float32)
    a[inv] = 1.0
    prev = inv.copy()
    for i in range(1, EDGE_FEATHER + 1):
        cur = dilate_bool(inv, i)
        a[cur & ~prev] = 1.0 - i / float(EDGE_FEATHER + 1)
        prev = cur
    _FEATHER_CACHE.clear()
    _FEATHER_CACHE[key] = a
    return a


def fill_edge(f, valid, union, plate, feather_alpha=None, dog_alpha=None):
    """Edge-aware fill of f (HxWx3 float32, already phase-graded).

    feather_alpha: optional HxW or HxWx3 alpha in [0,1], 1 inside the
    no-source band, fading to 0 over 8 px outside.  When None a 5c-style 8 px
    feather is derived from valid (legacy rebuild path, soft seam).

    dog_alpha: per-frame dog alpha in [0,1] (feathered raw dog mask).  The
    clamped source is used only through this mask; every other pixel in the
    fill zone is the phase plate.  The plate feather is never painted over the
    dog because the dog blend is applied last.
    """
    if valid is None or not (~valid).any():
        return f
    if feather_alpha is None:
        feather_alpha = feather_from_valid(valid)
    a = feather_alpha
    if a.ndim == 2:
        a = a[..., None]
    f32 = f.astype(np.float32)
    out = (f32 * (1.0 - a) + plate * a).astype(np.float32)
    if dog_alpha is not None:
        d = dog_alpha
        if d.ndim == 2:
            d = d[..., None]
        out = (out * (1.0 - d) + f32 * d).astype(np.float32)
    return out
