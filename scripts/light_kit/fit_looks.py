"""Part 2: fit morning/evening looks on 12 clips and evaluate on all pairs.

The pack v2.2.4 phase copies are built from the same raw take multiplied by a
plate-derived spatial ratio (Gaussian sigma 12 on the plates).  The reference
model mirrors that: a per-channel tone LUT, a 3x3 matrix + offset (fitted,
converges to identity / zero for this pack), and one 180x320 per-channel light
map (fitted residual ratio).  Fit uses only the 12 FIT_CLIPS; the test set is
every other clip that has a day pair for the phase.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import common as C
from . import model as M

FIT_CLIPS = [
    "MK-S-01", "MK-S-03", "MK-S-20", "MK-S-45", "MK-S-54", "MK-G-03",
    "MK-G-07", "MK-H-03", "MK-V-03", "MK-E-04_t2", "MK-E-03", "MK-S-57_t1",
]

DOG_THRESHOLD = 25
DOG_DILATE = 3
LIGHTMAP_SIGMA = 5.0
RATIO_CLAMP = (0.25, 2.5)
LUT_ITERATIONS = 2


def phase_plate(phase: str) -> np.ndarray:
    return C.load_rgb(C.PACK / f"bg_{phase}.png")


def clip_pairs(manifest: dict):
    bases = {}
    for c in manifest["clips"]:
        base = c["id"].split("__")[0]
        bases.setdefault(base, {})[c["phase"]] = c
    return bases


def load_pair_frames(day_meta: dict, tgt_meta: dict, indices: list[int], plates: dict):
    """Decode day and target phase sampled frames, patch-composited."""
    bg_day = plates["day"]
    bg_tgt = plates[tgt_meta["phase"]]
    dframes = C.decode_clip_frames_at(day_meta, indices, bg_day)
    tframes = C.decode_clip_frames_at(tgt_meta, indices, bg_tgt)
    return dframes, tframes


def masks_for(day: np.ndarray, tgt: np.ndarray, bg_day: np.ndarray, bg_tgt: np.ndarray,
              alpha: np.ndarray, dog_dilate: int = DOG_DILATE):
    glass = alpha > 0
    d_day = np.max(np.abs(day.astype(np.int16) - bg_day.astype(np.int16)), axis=2) > DOG_THRESHOLD
    d_tgt = np.max(np.abs(tgt.astype(np.int16) - bg_tgt.astype(np.int16)), axis=2) > DOG_THRESHOLD
    dog = d_day | d_tgt
    if dog_dilate > 0 and dog.any():
        dog = cv2.dilate(dog.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=dog_dilate) > 0
    room = ~(glass | dog)
    return glass, dog, room


def smooth_monotonic(vals: np.ndarray, sigma: float = 1.5, radius: int = 4) -> np.ndarray:
    k = np.array([np.exp(-(i * i) / (2 * sigma * sigma)) for i in range(-radius, radius + 1)],
                 dtype=np.float64)
    k /= k.sum()
    sm = np.convolve(np.pad(vals, radius, mode="edge"), k, mode="valid")
    sm = np.maximum.accumulate(sm)
    return np.clip(sm, 0.0, 255.0)


def _fill_lightmap(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    h2, w2 = v.shape
    val = np.where(valid, v, 0.0).astype(np.float32)
    filled = valid.copy()
    fallback = float(v[valid].mean()) if valid.any() else 1.0
    for _ in range(1000):
        if filled.all():
            break
        acc = np.zeros_like(val)
        num = np.zeros_like(val, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sf = np.roll(filled, (dy, dx), axis=(0, 1))
            sv = np.roll(val, (dy, dx), axis=(0, 1))
            if dy == -1:
                sf[-1, :] = False
            if dy == 1:
                sf[0, :] = False
            if dx == -1:
                sf[:, -1] = False
            if dx == 1:
                sf[:, 0] = False
            acc += np.where(sf, sv, 0.0)
            num += sf
        new = (~filled) & (num > 0)
        if not new.any():
            break
        val[new] = acc[new] / num[new]
        filled |= new
    val[~filled] = fallback
    return val


def fit_lightmap(data, luts, matrix, offset, w2=M.LIGHTMAP_W, h2=M.LIGHTMAP_H,
                 sigma=None) -> np.ndarray:
    if sigma is None:
        sigma = LIGHTMAP_SIGMA
    sum_r = np.zeros((h2, w2, 3), dtype=np.float64)
    cnt = np.zeros((h2, w2), dtype=np.float64)
    sx = np.arange(C.W, dtype=np.float32)[None, :]
    sy = np.arange(C.H, dtype=np.float32)[:, None]
    cx = np.floor(sx * w2 / C.W).astype(np.int32)
    cy = np.floor(sy * h2 / C.H).astype(np.int32)
    for d, t, glass, dog, room in data:
        g = np.clip(M.apply_lut_matrix(d, luts, matrix, offset, None), 0.0, 255.0)
        ratio = np.clip((t.astype(np.float32) + 1.0) / (g + 1.0), RATIO_CLAMP[0], RATIO_CLAMP[1])
        ys, xs = np.nonzero(~glass)
        flat = cy[ys, 0] * w2 + cx[0, xs]
        for c in range(3):
            sum_r[..., c] += np.bincount(flat, weights=ratio[ys, xs, c],
                                         minlength=w2 * h2).reshape(h2, w2)
        cnt += np.bincount(flat, minlength=w2 * h2).reshape(h2, w2)
    valid = cnt > 0
    lm = np.ones((h2, w2, 3), dtype=np.float32)
    for c in range(3):
        v = np.where(valid, sum_r[..., c] / np.maximum(cnt, 1), 0.0).astype(np.float32)
        v = _fill_lightmap(v, valid)
        lm[..., c] = cv2.GaussianBlur(v, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return np.clip(lm, RATIO_CLAMP[0], RATIO_CLAMP[1])


def fit_luts(data, lm: np.ndarray, luts: np.ndarray) -> np.ndarray:
    """Binned least-squares per-channel LUT given the current light map."""
    full_lm = M.upsample_lightmap(lm)
    new = luts.copy()
    for c in range(3):
        num = np.zeros(256, dtype=np.float64)
        den = np.zeros(256, dtype=np.float64)
        w = full_lm[..., c]
        for d, t, glass, dog, room in data:
            use = ~glass
            dd = d[..., c][use][::3].astype(np.int64)
            tt = t[..., c][use][::3].astype(np.float64)
            ww = w[use][::3].astype(np.float64)
            num += np.bincount(dd, weights=tt * ww, minlength=256)
            den += np.bincount(dd, weights=ww * ww, minlength=256)
        vals = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.arange(256, dtype=np.float64))
        new[c] = smooth_monotonic(vals).astype(np.float32)
    return new


def fit_phase(phase: str, fit_clips: list[str], plates: dict, alpha: np.ndarray,
              verbose: bool = True) -> dict:
    manifest = C.load_manifest()
    bases = clip_pairs(manifest)
    bg_day = plates["day"]
    bg_tgt = plates[phase]
    t0 = time.time()
    data = []
    for base in fit_clips:
        pair = bases[base]
        if "day" not in pair or phase not in pair:
            raise RuntimeError(f"fit clip {base} missing day/{phase}")
        dm, tm = pair["day"], pair[phase]
        n = C.probe_nframes(C.PACK / dm["file"])
        indices = C.frame_indices_for(n)
        dfs, tfs = load_pair_frames(dm, tm, indices, plates)
        for d, t in zip(dfs, tfs):
            glass, dog, room = masks_for(d, t, bg_day, bg_tgt, alpha)
            data.append((d, t, glass, dog, room))
    if verbose:
        print(f"  [{phase}] loaded {len(data)} fit frames {time.time()-t0:.1f}s", flush=True)
    luts = np.stack([np.arange(256, dtype=np.float32)] * 3)
    matrix = np.eye(3, dtype=np.float32)
    offset = np.zeros(3, dtype=np.float32)
    lm = fit_lightmap(data, luts, matrix, offset)
    for it in range(LUT_ITERATIONS):
        luts = fit_luts(data, lm, luts)
        lm = fit_lightmap(data, luts, matrix, offset)
        if verbose:
            print(f"  [{phase}] iteration {it+1}: lm range {lm.min():.3f}..{lm.max():.3f} "
                  f"{time.time()-t0:.1f}s", flush=True)
    del data
    return dict(tone_curves=luts.astype(np.float32), matrix=matrix, offset=offset,
                lightmap=lm.astype(np.float32))


def _eval_one(args):
    base, phase, pair, params, plates, alpha, glass_view, tracks = args
    dm, tm = pair["day"], pair[phase]
    bg_day = plates["day"]
    bg_tgt = plates[phase]
    lm = params["lightmap"]
    luts = params["tone_curves"]
    matrix = params["matrix"]
    offset = params["offset"]
    n = min(C.probe_nframes(C.PACK / dm["file"]), C.probe_nframes(C.PACK / tm["file"]))
    indices = C.frame_indices_for(n)
    dfs, tfs = load_pair_frames(dm, tm, indices, plates)
    sums = {"room": 0.0, "dog": 0.0, "glass": 0.0}
    cnts = {"room": 0, "dog": 0, "glass": 0}
    track = tracks.get(base + "__day")
    x0, y0, x1, y1 = M.GLASS_BOX
    for frame_idx, d, t in zip(indices, dfs, tfs):
        glass, dog, room = masks_for(d, t, bg_day, bg_tgt, alpha)
        out = np.clip(M.apply_lut_matrix(d, luts, matrix, offset, lm), 0.0, 255.0)
        # dog / occlusion used by the actual renderer (day diff vs bg_day or saved track)
        if track is not None:
            occ = np.zeros_like(glass)
            occ[y0:y1, x0:x1] = track[min(frame_idx, len(track) - 1)]
        else:
            occ = np.max(np.abs(d.astype(np.int16) - bg_day.astype(np.int16)), axis=2) > DOG_THRESHOLD
        a = (alpha.astype(np.float32) / 255.0) * (~occ).astype(np.float32)
        gv = np.zeros_like(out)
        gv[y0:y1, x0:x1] = glass_view
        out = np.clip(out + a[..., None] * (gv - out), 0.0, 255.0)
        err = np.abs(out - t.astype(np.float32)).mean(axis=2)
        for name, m in (("room", room), ("dog", dog), ("glass", glass & ~dog)):
            if m.any():
                sums[name] += float(err[m].sum())
                cnts[name] += int(m.sum())
    row = {"id": base, "mode_day": dm.get("mode"), "mode_tgt": tm.get("mode"),
           "disabled": bool(dm.get("disabled")), "frames": len(indices)}
    for name in ("room", "dog", "glass"):
        row[name] = round(sums[name] / cnts[name], 3) if cnts[name] else None
        row[name + "_px"] = cnts[name]
    return row


def eval_phase(phase: str, params: dict, eval_clips: list[str], plates: dict,
               alpha: np.ndarray, glass_view: np.ndarray, tracks: dict | None = None,
               verbose: bool = True, workers: int = 4) -> dict:
    manifest = C.load_manifest()
    bases = clip_pairs(manifest)
    tracks = tracks or {}
    tasks = []
    for base in eval_clips:
        pair = bases[base]
        if "day" not in pair or phase not in pair:
            continue
        tasks.append((base, phase, pair, params, plates, alpha, glass_view, tracks))
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, row in enumerate(ex.map(_eval_one, tasks)):
            rows.append(row)
            if verbose and (k % 10 == 0 or k == len(tasks) - 1):
                print(f"  [{phase}] eval {k+1}/{len(tasks)} {row['id']} "
                      f"room={row['room']} dog={row['dog']} glass={row['glass']} "
                      f"{time.time()-t0:.1f}s", flush=True)
    def agg(name):
        vals = [r[name] for r in rows if r[name] is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    def worst_by(name):
        return sorted([r for r in rows if r[name] is not None],
                      key=lambda r: r[name], reverse=True)[:10]

    return {"phase": phase, "tested": len(rows),
            "mean": {k: agg(k) for k in ("room", "dog", "glass")},
            "worst": {k: worst_by(k) for k in ("room", "dog", "glass")},
            "rows": rows}
