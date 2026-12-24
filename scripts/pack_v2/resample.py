# -*- coding: utf-8 -*-
"""One shared resampler for pack output frames (v2.2.4, 24 Dec 2026).

Lanczos, 8 taps (Lanczos-4, offsets -3..+4), same pixel convention as the
existing bilinear warp (pixel centres on integer coordinates, forward transform
scale + shift), separable (transforms are scale + shift), output clipped to
0..255.  Selected by config ``resample``: "lanczos" (v2.2.4) or "bilinear"
(reproduces v2.2.3).  Registration, masks and gates that measure something keep
the old bilinear path through ``warp_frame(..., mode="bilinear")`` or their own
bilinear helpers.
"""
import os
import numpy as np

import paths as P

TAPS = (-3, -2, -1, 0, 1, 2, 3, 4)
A = 4.0


def current_mode():
    override = os.environ.get("PACK_V2_RESAMPLE")
    if override:
        return override.strip().lower()
    return str(P.cfg().get("resample", "bilinear")).strip().lower()


def lanczos_kernel(x):
    # normalized sinc: sin(pi x)/(pi x), windowed by sinc(x/A)
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros_like(x)
    nz = x != 0
    out[nz] = np.sin(np.pi * x[nz]) / (np.pi * x[nz])
    out[~nz] = 1.0
    w = np.zeros_like(x)
    nz2 = np.abs(x) < A
    w[nz2] = np.sinc(x[nz2] / A) if hasattr(np, "sinc") else (np.sin(np.pi * x[nz2] / A) / (np.pi * x[nz2] / A))
    out *= w
    return out


def weights_1d(pos, n_out):
    """8 normalized taps for a 1-D fractional coordinate pos in [0,1)."""
    t = np.asarray(pos, dtype=np.float32).reshape(-1)
    k = np.asarray(TAPS, dtype=np.float32).reshape(1, -1)
    d = t[:, None] - k
    w = lanczos_kernel(d)
    w[np.abs(d) >= A] = 0.0
    s = w.sum(axis=1, keepdims=True)
    w = np.where(s > 1e-8, w / np.maximum(s, 1e-8), 0.0)
    return w.astype(np.float32)


def _separate(coords):
    ix, iy, tx, ty, valid = coords
    txf = np.asarray(tx)[..., 0] if np.asarray(tx).ndim == 3 else np.asarray(tx)
    tyf = np.asarray(ty)[..., 0] if np.asarray(ty).ndim == 3 else np.asarray(ty)
    x0 = np.asarray(ix)
    y0 = np.asarray(iy)
    x0_row = x0[0] if x0.ndim == 2 else x0
    y0_col = y0[:, 0] if y0.ndim == 2 else y0
    tx_row = txf[0] if txf.ndim == 2 else txf
    ty_col = tyf[:, 0] if tyf.ndim == 2 else tyf
    return x0_row, y0_col, tx_row, ty_col, valid


def _numpy_lanczos(frame, coords):
    x0_row, y0_col, tx_row, ty_col, valid = _separate(coords)
    Hsrc, Wsrc = frame.shape[:2]
    Wout = len(x0_row)
    Hout = len(y0_col)
    # 1-D horizontal taps
    wx = weights_1d(tx_row, Wout)             # (Wout, 8)
    xi = np.empty((Wout, len(TAPS)), dtype=np.int32)
    for j, k in enumerate(TAPS):
        xi[:, j] = np.clip(x0_row.astype(np.int32) + k, 0, Wsrc - 1)
    # horizontal pass over all source rows -> (Hsrc, Wout, 3); transposing to
    # (Wsrc, Hsrc, 3) makes each gather a contiguous row copy.
    f32 = frame.astype(np.float32, copy=False)
    fT = np.ascontiguousarray(f32.transpose(1, 0, 2))
    ht = np.zeros((Wout, Hsrc, 3), dtype=np.float32)
    for j in range(len(TAPS)):
        ht += fT[xi[:, j]] * wx[:, None, j:j + 1]
    horiz = np.ascontiguousarray(ht.transpose(1, 0, 2))
    # 1-D vertical taps
    wy = weights_1d(ty_col, Hout)             # (Hout, 8)
    yi = np.empty((Hout, len(TAPS)), dtype=np.int32)
    for j, k in enumerate(TAPS):
        yi[:, j] = np.clip(y0_col.astype(np.int32) + k, 0, Hsrc - 1)
    out = np.zeros((Hout, Wout, 3), dtype=np.float32)
    for j in range(len(TAPS)):
        out += horiz[yi[:, j]] * wy[:, None, j:j + 1]
    np.clip(out, 0.0, 255.0, out=out)
    return out, valid


_NB = None
_NB_TRIED = False


def _numba_lanczos():
    global _NB, _NB_TRIED
    if _NB_TRIED:
        return _NB
    _NB_TRIED = True
    try:
        os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(str(P.REPO_ROOT), "build", "numba_cache"))
        from numba import njit
    except Exception:
        return None

    @njit(cache=True, fastmath=False)
    def kernel(frame, x0_row, y0_col, wx, wy):
        Hsrc, Wsrc = frame.shape[0], frame.shape[1]
        Wout = x0_row.shape[0]
        Hout = y0_col.shape[0]
        # row range needed by the vertical taps
        rmin = Hsrc - 1
        rmax = 0
        for y in range(Hout):
            base = y0_col[y]
            for j in range(8):
                yy = base + (j - 3)
                if yy < 0:
                    yy = 0
                elif yy > Hsrc - 1:
                    yy = Hsrc - 1
                if yy < rmin:
                    rmin = yy
                if yy > rmax:
                    rmax = yy
        Huse = rmax - rmin + 1
        horiz = np.zeros((Huse, Wout, 3), dtype=np.float32)
        for sy in range(rmin, rmax + 1):
            hy = sy - rmin
            for x in range(Wout):
                bx = x0_row[x]
                s0 = np.float32(0.0); s1 = np.float32(0.0); s2 = np.float32(0.0)
                for j in range(8):
                    ix = bx + (j - 3)
                    if ix < 0:
                        ix = 0
                    elif ix > Wsrc - 1:
                        ix = Wsrc - 1
                    w = wx[x, j]
                    if w != 0.0:
                        s0 += frame[sy, ix, 0] * w
                        s1 += frame[sy, ix, 1] * w
                        s2 += frame[sy, ix, 2] * w
                horiz[hy, x, 0] = s0
                horiz[hy, x, 1] = s1
                horiz[hy, x, 2] = s2
        out = np.zeros((Hout, Wout, 3), dtype=np.float32)
        for y in range(Hout):
            by = y0_col[y]
            for x in range(Wout):
                s0 = np.float32(0.0); s1 = np.float32(0.0); s2 = np.float32(0.0)
                for j in range(8):
                    yy = by + (j - 3)
                    if yy < 0:
                        yy = 0
                    elif yy > Hsrc - 1:
                        yy = Hsrc - 1
                    w = wy[y, j]
                    if w != 0.0:
                        s0 += horiz[yy - rmin, x, 0] * w
                        s1 += horiz[yy - rmin, x, 1] * w
                        s2 += horiz[yy - rmin, x, 2] * w
                if s0 < 0.0:
                    s0 = np.float32(0.0)
                elif s0 > 255.0:
                    s0 = np.float32(255.0)
                if s1 < 0.0:
                    s1 = np.float32(0.0)
                elif s1 > 255.0:
                    s1 = np.float32(255.0)
                if s2 < 0.0:
                    s2 = np.float32(0.0)
                elif s2 > 255.0:
                    s2 = np.float32(255.0)
                out[y, x, 0] = s0
                out[y, x, 1] = s1
                out[y, x, 2] = s2
        return out

    _NB = kernel
    return _NB


def warp_lanczos(frame, coords):
    """Resample frame (HxWx3 uint8/float) at coords produced by warp_coords/crop_coords.

    Returns (float32 Hout x Wout x 3 clipped 0..255, valid).
    """
    x0_row, y0_col, tx_row, ty_col, valid = _separate(coords)
    kernel = _numba_lanczos()
    if kernel is not None:
        Wout = len(x0_row)
        Hout = len(y0_col)
        wx = weights_1d(tx_row, Wout).astype(np.float32, copy=False)
        wy = weights_1d(ty_col, Hout).astype(np.float32, copy=False)
        x0i = np.ascontiguousarray(x0_row).astype(np.int32, copy=False)
        y0i = np.ascontiguousarray(y0_col).astype(np.int32, copy=False)
        fr = np.ascontiguousarray(frame.astype(np.float32, copy=False))
        out = kernel(fr, x0i, y0i, wx, wy)
        return out, valid
    return _numpy_lanczos(frame, coords)


def warp_bilinear_legacy(frame, coords):
    """Exact legacy bilinear warp from cf4_common (v2.2.3)."""
    x0, y0, tx, ty, valid = coords
    tx1 = 1 - tx
    ty1 = 1 - ty
    tx1 = np.asarray(tx1, dtype=np.float64, order="C")
    ty1 = np.asarray(ty1, dtype=np.float64, order="C")
    a = frame[y0, x0]; b = frame[y0, x0 + 1]
    c = frame[y0 + 1, x0]; d = frame[y0 + 1, x0 + 1]
    out = np.multiply(a, tx1)
    out *= ty1
    t = np.multiply(b, tx)
    t *= ty1
    out += t
    t = np.multiply(c, tx1)
    t *= ty
    out += t
    t = np.multiply(d, tx)
    t *= ty
    out += t
    return out, valid


def warp(frame, coords, mode=None):
    m = (mode or current_mode()).lower()
    if m == "lanczos":
        return warp_lanczos(frame, coords)
    if m == "bilinear":
        return warp_bilinear_legacy(frame, coords)
    raise RuntimeError(f"unknown resample mode: {mode!r} (use lanczos or bilinear)")
