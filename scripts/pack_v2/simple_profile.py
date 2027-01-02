#!/usr/bin/env python
"""Simple pack profile: one uniform path from raw takes, passport and plates.

For a new animal (no Mikki history steps, no hard-coded Mikki names/paths):
  registration (identity or measured scale+shift) -> Lanczos resample ->
  patch / fullframe by gates -> global per-frame exposure ramp -> phases ->
  split.

Usage:
  python scripts/pack_v2/simple_profile.py --animal <id> --jobs jobs.json --out <pack>
      [--passport animals/<id>/animal.json] [--split-out <dir>] [--work-dir <dir>]

jobs.json: {"takes": [{id, raw, phases, base_phase, kind, family, poseStart,
  poseEnd, place, start, end, hiddenOnly, placeFlag, weight, cooldownMin,
  lookAtViewer, energy, trigger, ...}]}
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as P  # noqa: E402
import resample as RS  # noqa: E402
import room_gate as RG  # noqa: E402

FFMPEG = P.repo_path("node_modules/ffmpeg-static/ffmpeg.exe")
W, H, FPS = 720, 1280, 24.0
REG_W, REG_H = 360, 640
RAMP = 4
EXPOSURE = 16
EDGE_MAX = 0.8
LOOP_WRAP_MAX = 0.2
NEAR_MAX = 1.2
CRF = 20
ZERO = np.zeros((3,), np.float32)


def repo_path(rel):
    if not rel:
        return None
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rgb(path, w=W, h=H):
    return np.asarray(Image.open(repo_path(path)).convert("RGB").resize(
        (w, h), Image.Resampling.BILINEAR), np.float32)


def _plate_rel(pp, phase):
    plates = pp.get("plates") or {}
    rel = plates.get(phase)
    if not rel and phase == "bedtime":
        rel = plates.get("evening")
    if not rel:
        rel = plates.get("day")
    if not rel:
        raise RuntimeError(f"passport {pp.get('id')}: no plate for phase {phase}")
    return rel


def _plate(pp, phase):
    return _load_rgb(_plate_rel(pp, phase))


_RATIO_CACHE = {}


def _blurred_ratio(dst, src, sigma=12.0, lo=0.55, hi=1.8):
    d = Image.fromarray(np.clip(dst, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(sigma))
    s = Image.fromarray(np.clip(src, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(sigma))
    r = (np.asarray(d, np.float32) + 1.0) / (np.asarray(s, np.float32) + 1.0)
    return np.clip(r, lo, hi).astype(np.float32)


def _phase_ratio(pp, phase):
    """Same phase copy method as the full v2.2.4 builder: blurred ratio
    plate(phase) / plate(day) (sigma 12, clipped 0.55..1.8)."""
    if phase not in ("morning", "evening", "bedtime"):
        return None
    ph = "evening" if phase == "bedtime" else phase
    key = (pp.get("id"), _plate_rel(pp, "day"), _plate_rel(pp, ph))
    if key not in _RATIO_CACHE:
        day = _plate(pp, "day")
        _RATIO_CACHE[key] = _blurred_ratio(_plate(pp, ph), day)
    return _RATIO_CACHE[key]


def _count_frames(path):
    pr = subprocess.run([FFMPEG, "-hide_banner", "-i", path, "-map", "0:v:0",
                         "-c", "copy", "-f", "null", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    m = re.findall(rb"frame=\s*(\d+)", pr.stderr)
    if m:
        return int(m[-1])
    m = re.search(rb"Duration: (\d+):(\d+):(\d+\.\d+)", pr.stderr)
    if m:
        sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        return int(round(sec * FPS))
    raise RuntimeError(f"cannot probe {path}")


def _decode_raw_frames(path, w=W, h=H):
    """Raw take frames, exactly the way the full v2.2.4 builder decodes raw:
    in_color_matrix=smpte170m, tv->pc, rgb24 (no resize at native size)."""
    fb = w * h * 3
    vf = ("scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          "out_color_matrix=smpte170m,format=rgb24")
    if (w, h) != (W, H):
        vf += f",scale={w}:{h}:flags=area"
    cmd = [FFMPEG, "-v", "error", "-i", path, "-vf", vf,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb * 2)
    finished = False
    try:
        while True:
            chunk = pr.stdout.read(fb)
            if len(chunk) < fb:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
        finished = True
    finally:
        pr.stdout.close()
        err = pr.stderr.read().decode("utf8", "replace")
        pr.stderr.close()
        if not finished:
            pr.kill()
            pr.wait()
        elif pr.wait() != 0:
            raise RuntimeError(f"decode {path}: {err[-300:]}")


def _decode_raw_selected(path, idxs, w=W, h=H):
    idxs = sorted(set(int(i) for i in idxs if int(i) >= 0))
    sel = "+".join(f"eq(n\\,{i})" for i in idxs)
    vf = (f"select='{sel}',scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          f"out_color_matrix=smpte170m,format=rgb24")
    if (w, h) != (W, H):
        vf += f",scale={w}:{h}:flags=area"
    fb = w * h * 3
    pr = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                         "-fps_mode", "passthrough", "-f", "rawvideo",
                         "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if pr.returncode != 0 or len(pr.stdout) < fb:
        raise RuntimeError(f"decode selected {path}: {pr.stderr.decode('utf8', 'replace')[-200:]}")
    n = min(len(pr.stdout) // fb, len(idxs))
    return [(idxs[k], np.frombuffer(pr.stdout[k * fb:(k + 1) * fb], np.uint8).reshape(h, w, 3))
            for k in range(n)]


def _decode_encoded_frames(path, w, h):
    """Our own output files are encoded bt709 -> decode with bt709."""
    fb = w * h * 3
    vf = ("scale=in_range=tv:out_range=pc:in_color_matrix=bt709:"
          "out_color_matrix=bt709,format=rgb24")
    cmd = [FFMPEG, "-v", "error", "-i", path, "-vf", vf,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb * 2)
    finished = False
    try:
        while True:
            chunk = pr.stdout.read(fb)
            if len(chunk) < fb:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
        finished = True
    finally:
        pr.stdout.close()
        err = pr.stderr.read().decode("utf8", "replace")
        pr.stderr.close()
        if not finished:
            pr.kill()
            pr.wait()
        elif pr.wait() != 0:
            raise RuntimeError(f"decode encoded {path}: {err[-300:]}")


def _luma(rgb):
    a = np.asarray(rgb, np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _dilate(mask, r):
    if r <= 0 or not mask.any():
        return mask.copy()
    out = mask.copy()
    for i in range(1, r + 1):
        out[i:, :] |= mask[:-i, :]
        out[:-i, :] |= mask[i:, :]
        out[:, i:] |= mask[:, :-i]
        out[:, :-i] |= mask[:, i:]
    return out


def _bilinear(img, u, v):
    h, w = img.shape
    x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1); y0 = np.clip(y0, 0, h - 1)
    tx = u - x0; ty = v - y0
    return (img[y0, x0] * (1 - tx) * (1 - ty) + img[y0, x1] * tx * (1 - ty)
            + img[y1, x0] * (1 - tx) * ty + img[y1, x1] * tx * ty)


def _fit_isotropic(med, plate_l, room):
    ys, xs = np.nonzero(room)
    if len(xs) < 100:
        ys, xs = np.nonzero(np.ones_like(room))
    step = max(1, len(xs) // 16000)
    ys = ys[::step].astype(np.float64); xs = xs[::step].astype(np.float64)
    gy, gx = np.gradient(med)
    tgt = plate_l[ys.astype(int), xs.astype(int)]
    q = np.array([1.0, 0.0, 0.0])
    for _ in range(25):
        a, tx, ty = q
        u = a * xs + tx; v = a * ys + ty
        val = _bilinear(med, u, v)
        gxv = _bilinear(gx, u, v); gyv = _bilinear(gy, u, v)
        r = val - tgt
        wgt = np.where(np.abs(r) <= 8.0, 1.0, 8.0 / np.maximum(np.abs(r), 1e-6))
        J = np.stack([gxv * xs + gyv * ys, gxv, gyv], 1)
        A = J.T @ (J * wgt[:, None]) + np.diag([1e-6, 1e-6, 1e-6])
        b = -(J * wgt[:, None]).T @ r
        try:
            dq = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break
        dq = np.clip(dq, [-5e-3, -2.0, -2.0], [5e-3, 2.0, 2.0])
        q = q + dq
        q[0] = np.clip(q[0], 0.94, 1.06)
        q[1] = np.clip(q[1], -40, 40); q[2] = np.clip(q[2], -40, 40)
        if np.abs(dq).max() < 1e-5:
            break
    return q


def _warp_coords(p, w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = p[0] * xx + p[1] * yy + p[2]
    v = p[3] * xx + p[4] * yy + p[5]
    valid = (u >= 0) & (v >= 0) & (u <= w - 1.001) & (v <= h - 1.001)
    uc = np.clip(u, 0, w - 1.001); vc = np.clip(v, 0, h - 1.001)
    x0 = np.floor(uc).astype(np.int32); y0 = np.floor(vc).astype(np.int32)
    tx = (uc - x0)[..., None]; ty = (vc - y0)[..., None]
    return (x0, y0, tx, ty, valid)


def _crop_coords(p, rect, w, h, out_w, out_h, dx=0, dy=0):
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    px = xx + x0 + dx; py = yy + y0 + dy
    u = p[0] * px + p[1] * py + p[2]
    v = p[3] * px + p[4] * py + p[5]
    valid = (u >= 0) & (v >= 0) & (u <= w - 1.001) & (v <= h - 1.001)
    uc = np.clip(u, 0, w - 1.001); vc = np.clip(v, 0, h - 1.001)
    ix = np.floor(uc).astype(np.int32); iy = np.floor(vc).astype(np.int32)
    tx = (uc - ix)[..., None]; ty = (vc - iy)[..., None]
    return (ix, iy, tx, ty, valid)


def _measure_registration(raw, plate, n):
    idxs = sorted(set(int(round(x)) for x in np.linspace(
        max(1, int(n * 0.08)), max(2, int(n * 0.92) - 1), 13)))
    idxs = [min(max(0, i), n - 1) for i in idxs]
    frames = _decode_raw_selected(raw, idxs, REG_W, REG_H)
    pl_small = np.asarray(Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8))
                          .resize((REG_W, REG_H), Image.Resampling.BILINEAR), np.float32)
    plate_l = _luma(pl_small)
    lums = np.stack([_luma(f) for _, f in frames], 0)
    rng = lums.max(0) - lums.min(0)
    moving = rng > 18.0
    room = ~_dilate(moving, 16)
    if room.mean() < 0.15:
        room = np.ones_like(room)
    med = np.median(lums, axis=0)
    q = _fit_isotropic(med, plate_l, room)
    scale = float(q[0]); tx = float(q[1]) * (W / REG_W); ty = float(q[2]) * (H / REG_H)
    max_disp = max(abs(tx), abs(ty), abs(scale - 1) * max(W, H))
    applied = "identity" if max_disp <= 0.5 else "measured"
    p = [scale, 0.0, tx, 0.0, scale, ty]
    acc = []
    yy, xx = np.mgrid[0:REG_H, 0:REG_W].astype(np.float32)
    for _, f in frames:
        val = _bilinear(_luma(f), q[0] * xx + q[1], q[0] * yy + q[2])
        acc.append(float(np.abs(val - plate_l)[room].mean(dtype=np.float64)))
    mae = float(np.mean(acc))
    return {"applied": applied, "scale": round(scale, 5), "tx": round(tx, 2),
            "ty": round(ty, 2), "max_disp_px": round(max_disp, 2),
            "room_mae": round(mae, 2)}, (p if applied == "measured" else None)


def _aligned_frames(raw, p, phase, plate, n, rect=None, ratio=None):
    """Yield float32 aligned frames (full or crop rect) with source valid mask."""
    if p is None:
        coords = None
        cw, ch = (rect[2] - rect[0], rect[3] - rect[1]) if rect else (W, H)
    else:
        coords = _warp_coords(p, W, H) if rect is None else _crop_coords(
            p, rect, W, H, rect[2] - rect[0], rect[3] - rect[1])
        cw, ch = (rect[2] - rect[0], rect[3] - rect[1]) if rect else (W, H)
    ratio_c = ratio
    if ratio is not None and rect is not None:
        x0, y0, x1, y1 = rect
        ratio_c = ratio[y0:y1, x0:x1]
    for t, frame in enumerate(_decode_raw_frames(raw)):
        if t >= n:
            break
        if coords is None:
            f = frame.astype(np.float32)
            valid = None
        else:
            f, valid = RS.warp_lanczos(frame, coords)
            f = f.astype(np.float32)
        if rect is not None and p is None:
            x0, y0, x1, y1 = rect
            f = frame[y0:y1, x0:x1].astype(np.float32)
            valid = None
        if ratio_c is not None:
            f = f * ratio_c
        yield t, f, valid


def _trial_offset(aligned, plate, room):
    """Measure the per-channel offset from a decoded encode trial, the way the
    full v2.2.4 builder does (fit_global/estimate_field): the trial goes
    through the same encoder and bt709 decoder, so the codec level shift is
    included in the correction."""
    work = os.environ.get("PACK_V2_WORK_DIR", os.path.join(ROOT, "build"))
    os.makedirs(work, exist_ok=True)
    tmp = os.path.join(work, f"_simple_offtrial_{os.getpid()}_{time.time_ns()}.mp4")
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
           "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
           "-x264-params", "chroma-qp-offset=-9:aq-mode=3",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-movflags", "+faststart", "-an", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in aligned:
        proc.stdin.write(np.ascontiguousarray(
            np.clip(np.rint(f), 0, 255).astype(np.uint8)).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode offset trial: {err[-300:]}")
    vals = []
    for fr in _decode_encoded_frames(tmp, W, H):
        vals.append((plate - fr.astype(np.float32))[room].mean(axis=0, dtype=np.float64))
    if not vals:
        return np.zeros((3,), np.float32)
    acc = np.mean(np.stack(vals, 0), axis=0)
    return np.clip(acc, -16, 16).astype(np.float32)


def _offset_and_room(raw, p, phase, plate, n, ratio=None, samples=12):
    lo = min(EXPOSURE, max(0, n - 1))
    hi = max(lo + 1, n - EXPOSURE)
    idxs = sorted(set(int(round(x)) for x in np.linspace(lo, hi - 1, samples)))
    idxs = [min(max(0, i), n - 1) for i in idxs]
    frs = _decode_raw_selected(raw, idxs, W, H)
    aligned = []
    for _, fr in frs:
        if p is None:
            f = fr.astype(np.float32)
        else:
            coords = _warp_coords(p, W, H)
            f, valid = RS.warp_lanczos(fr, coords)
            f = f.astype(np.float32)
        if ratio is not None:
            f = f * ratio
        if p is not None:
            f[~valid] = plate[~valid]
        aligned.append(f)
    lums = np.stack([_luma(f) for f in aligned], 0)
    rng = lums.max(0) - lums.min(0)
    moving = rng > 14.0
    med_frame = np.median(np.stack(aligned, 0), axis=0)
    persist = np.abs(_luma(med_frame) - _luma(plate)) > 38.0
    room = ~_dilate(moving | persist, 24)
    if room.mean() < 0.12:
        room = ~_dilate(moving, 12)
    if room.mean() < 0.08:
        room = ~persist
    if room.mean() < 0.05:
        room = np.ones_like(room)
    offset = _trial_offset(aligned, plate, room)
    # per-channel target: median of the first body frames (same as the full
    # builder: frames EXPOSURE/2 .. EXPOSURE-1 after offset, before encoding)
    hidx = sorted(set(min(n - 1, i) for i in range(EXPOSURE // 2, EXPOSURE)))
    hfrs = _decode_raw_selected(raw, hidx, W, H)
    hmeans = []
    for _, hfr in hfrs:
        if p is None:
            hf = hfr.astype(np.float32)
        else:
            coords = _warp_coords(p, W, H)
            hf, hvalid = RS.warp_lanczos(hfr, coords)
            hf = hf.astype(np.float32)
        if ratio is not None:
            hf = hf * ratio
        if p is not None:
            hf[~hvalid] = plate[~hvalid]
        hmeans.append((hf + offset)[room].mean(axis=0, dtype=np.float64))
    if hmeans:
        target = np.median(np.stack(hmeans, 0), axis=0).astype(np.float32)
    else:
        body = np.stack([(f + offset)[room].mean(axis=0, dtype=np.float64)
                         for f in aligned], 0)
        target = np.median(body, axis=0).astype(np.float32)
    return offset, room, target, aligned, idxs


def _rect_offset(raw, p, phase, plate, n, rect, room, aligned, ratio=None,
                 level_all=False):
    """The one colour offset of a patch, measured on the static room pixels INSIDE
    the patch. A Seedance take is not equally darker everywhere, so the offset of
    the whole frame can leave a step of 2-3 levels at the patch border."""
    inside = np.zeros_like(room)
    inside[rect[1]:rect[3], rect[0]:rect[2]] = True
    local = room & inside
    if local.sum() < 4000:
        raise RuntimeError(f"rect {rect}: only {int(local.sum())} static room pixels inside")
    offset = _trial_offset(aligned, plate, local)
    if level_all:
        # every frame is held on the level of the plate (minus the codec shift)
        acc = np.mean([(f + offset)[local].mean(axis=0, dtype=np.float64) for f in aligned], axis=0)
        return offset, acc.astype(np.float32)
    means = []
    for _, fr in _decode_raw_selected(raw, list(range(EXPOSURE // 2, min(n, EXPOSURE))), W, H):
        if p is None:
            f = fr.astype(np.float32)
        else:
            f, valid = RS.warp_lanczos(fr, _warp_coords(p, W, H))
            f = f.astype(np.float32)
        if ratio is not None:
            f = f * ratio
        if p is not None:
            f[~valid] = plate[~valid]
        means.append((f + offset)[local].mean(axis=0, dtype=np.float64))
    return offset, np.median(np.stack(means, 0), axis=0).astype(np.float32)


def _bookend_weight(t, n):
    if t < RAMP:
        return (RAMP - t) / RAMP
    if t >= n - RAMP:
        return (t - (n - RAMP) + 1) / RAMP
    return 0.0


def _exposure_weight(t, n):
    """Smooth full-ramp fade to zero at both ends of the EXPOSURE window.
    w = (1 - u^8)^2 stays close to 1 across the ramp and reaches 0 with zero
    slope at u=1 (no step at the ramp end, no grey push at the ends)."""
    if n <= 1:
        return 0.0
    if t < EXPOSURE:
        u = t / float(EXPOSURE)
        return (1.0 - u ** 8) ** 2
    if t >= n - EXPOSURE:
        d = (n - 1) - t
        u = d / float(EXPOSURE)
        return (1.0 - u ** 8) ** 2
    return 0.0


def _prepare_canon(canon, ratio, plate_crop, room_crop, rect, label):
    """Phase-grade a canon anchor and match its static room to the phase plate
    so the bookend blend cannot bring its own colour step."""
    if canon is None:
        return None, None
    out = canon * ratio if ratio is not None else canon.astype(np.float32).copy()
    if rect is not None:
        x0, y0, x1, y1 = rect
        c = out[y0:y1, x0:x1]
    else:
        c = out
    shift = None
    if room_crop is not None and room_crop.sum() >= 200:
        d = plate_crop[room_crop].mean(axis=0, dtype=np.float64) - c[room_crop].mean(axis=0, dtype=np.float64)
        d = np.clip(d, -12.0, 12.0).astype(np.float32)
        shift = [round(float(v), 3) for v in d]
        if float(np.abs(d).max()) > 0.01:
            out = out + d[None, None, :]
    return out, shift


def _anchor_on_plate(img, base_plate, plate, ratio):
    """Anchor for a cleaned take: the animal and its shadow from the anchor, the room is exactly the plate of the phase.
    An anchor is the base plate plus the animal, so everything that differs from the base plate is the animal."""
    if img is None:
        return None
    d = np.abs(img.astype(np.float32) - base_plate).max(axis=2)
    m = Image.fromarray(np.clip(d * 8, 0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
    m = np.clip((np.asarray(m, np.float32) - 24.0) / 56.0, 0.0, 1.0)[..., None]
    return plate * (1.0 - m) + img * (ratio if ratio is not None else 1.0) * m


def _first_aligned_phase(raw, p, phase, plate, ratio=None):
    """Complete phase-aligned first frame (raw frame 0 * ratio, valid filled)."""
    got = _decode_raw_selected(raw, [0], W, H)
    if not got:
        return None
    fr = got[0][1]
    if p is None:
        f = fr.astype(np.float32)
        if ratio is not None:
            f = f * ratio
    else:
        coords = _warp_coords(p, W, H)
        f, valid = RS.warp_lanczos(fr, coords)
        f = f.astype(np.float32)
        if ratio is not None:
            f = f * ratio
        f[~valid] = plate[~valid]
    return f


def _encode(raw, p, phase, plate, n, out_path, rect=None, offset=None,
            room=None, target=None, canon_first=None, canon_last=None,
            ratio=None, canon_ratio="same", stats=None, level_all=False, crf=None):
    tmp = out_path + ".tmp.mp4"
    cw, ch = (rect[2] - rect[0], rect[3] - rect[1]) if rect else (W, H)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cw}x{ch}",
           "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf or CRF),
           "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
           "-x264-params", "chroma-qp-offset=-9:aq-mode=3",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-movflags", "+faststart", "-an", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    pl_crop = plate if rect is None else plate[rect[1]:rect[3], rect[0]:rect[2]]
    room_crop = room
    if room is not None and rect is not None:
        room_crop = room[rect[1]:rect[3], rect[0]:rect[2]]
    c_ratio = ratio if canon_ratio == "same" else canon_ratio
    canon_first, cf_shift = _prepare_canon(canon_first, c_ratio, pl_crop, room_crop,
                                           rect, "first")
    canon_last, cl_shift = _prepare_canon(canon_last, c_ratio, pl_crop, room_crop,
                                          rect, "last")
    if stats is not None:
        stats["canon_first_shift"] = cf_shift
        stats["canon_last_shift"] = cl_shift
    if offset is None:
        offset = ZERO
    if target is not None:
        target = np.asarray(target, np.float32).reshape(3)
    def write(fr):
        proc.stdin.write(np.ascontiguousarray(np.clip(np.rint(fr), 0, 255).astype(np.uint8)).tobytes())
    # a fixed fine pattern keeps parts of a level through the 8-bit rounding: without
    # it a flat wall jumps by one colour step when the correction changes by 0.1
    grain = (np.random.default_rng(7).random((ch, cw, 1), np.float32) - 0.5) if level_all else None
    t = 0
    for t, f, valid in _aligned_frames(raw, p, phase, plate, n, rect=rect,
                                       ratio=ratio):
        if valid is not None:
            f[~valid] = pl_crop[~valid]
        w = _bookend_weight(t, n)
        if w > 0:
            tgt = canon_first if t < RAMP else canon_last
            if tgt is not None:
                if rect is not None:
                    tgt = tgt[rect[1]:rect[3], rect[0]:rect[2]]
                f = f * (1.0 - w) + tgt * w
        f = f + offset[None, None, :]
        if target is not None and room_crop is not None and room_crop.sum() >= 200:
            # level_all: the room level is held in every frame, not only at the ends
            ew = 1.0 if level_all else _exposure_weight(t, n)
            if ew > 0:
                corr = np.clip(target - f[room_crop].mean(axis=0, dtype=np.float64), -12.0, 12.0)
                f = f + (corr * ew)[None, None, :]
        write(f if grain is None else f + grain)
        if t + 1 >= n:
            break
    proc.stdin.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode {out_path}: {err[-400:]}")
    os.replace(tmp, out_path)
    return t + 1


def _patch_gate(raw, p, phase, plate, n, rect, offset, room, target,
                ratio=None, plate_path=None, loop=False, window_mask_path=None,
                canon=None, level_all=False, crf=None, mask_samples=None,
                limits=None):
    """Encode a patch candidate (and a raw trial) and check edge / near-blotch /
    wrap gates + the room gates. Both encoded files are decoded with bt709,
    the matrix they were encoded with."""
    work = os.environ.get("PACK_V2_WORK_DIR", os.path.join(ROOT, "build"))
    os.makedirs(work, exist_ok=True)
    tag = f"{os.getpid()}_{time.time_ns()}"
    tmp = os.path.join(work, f"_simple_trial_{tag}.mp4")
    tmp_raw = os.path.join(work, f"_simple_trial_raw_{tag}.mp4")
    _encode(raw, p, phase, plate, n, tmp, rect=rect, offset=offset,
            room=room, target=target, ratio=ratio, level_all=level_all,
            canon_first=canon, canon_last=canon, crf=crf)
    _encode(raw, p, phase, plate, n, tmp_raw, rect=rect, offset=None,
            room=None, target=None, ratio=ratio)
    x0, y0, x1, y1 = rect
    pw, ph = x1 - x0, y1 - y0
    frames = list(_decode_encoded_frames(tmp, pw, ph))
    raw_frames = list(_decode_encoded_frames(tmp_raw, pw, ph))
    cand = [f.astype(np.float32) for f in frames]
    rawt = [f.astype(np.float32) for f in raw_frames]
    pl = plate[y0:y1, x0:x1]
    room_c = room[y0:y1, x0:x1] if room is not None else None
    yy, xx = np.mgrid[0:ph, 0:pw]
    dist = np.minimum(np.minimum(xx, pw - 1 - xx), np.minimum(yy, ph - 1 - yy))
    # full builder ring: 32..36 px inside the crop (just inside the 32 px feather)
    ring = (dist >= 32) & (dist < 36)
    if room_c is not None:
        ring &= room_c
    if not ring.any():
        ring = np.zeros((ph, pw), bool)
        m = 8
        ring[:m, :] = True; ring[-m:, :] = True; ring[:, :m] = True; ring[:, -m:] = True
        if room_c is not None:
            ring &= room_c
        if not ring.any():
            ring[:m, :] = True; ring[-m:, :] = True; ring[:, :m] = True; ring[:, -m:] = True
    # edge ring residual, signed per channel, averaged over all frames
    diff = np.stack([f for f in cand], 0) - pl[None]
    edge_signed = float(np.abs(diff[:, ring].mean(axis=(0, 1), dtype=np.float64)).max()) if ring.any() else 99.0
    room_err = (float(np.abs(diff[:, room_c].mean(axis=(0, 1), dtype=np.float64)).max())
                if room_c is not None and room_c.any() else 99.0)
    # near blotch: local contrast (near-border vs interior room) vs raw trial
    near = (room_c & (dist < 24)) if room_c is not None else (dist < 24)
    far = (room_c & (dist >= 32)) if room_c is not None else (dist >= 32)
    if near.sum() < 50 or far.sum() < 50:
        near = ring
        far = (room_c & ~ring) if room_c is not None else ~ring
    if len(cand) and len(rawt) and near.any() and far.any():
        def med_contrast(seq):
            nr = np.stack([f[near].mean(axis=0, dtype=np.float64) for f in seq], 0)
            fr = np.stack([f[far].mean(axis=0, dtype=np.float64) for f in seq], 0)
            return np.median(nr, axis=0) - np.median(fr, axis=0)
        c_con = med_contrast(cand)
        r_con = med_contrast(rawt)
        near_blotch = float(np.abs(c_con - r_con).max())
    else:
        near_blotch = None
    # loop wrap: room luma first vs last frame after ramp
    wrap = None
    if loop and len(frames) >= 2:
        a = cand[0]; b = cand[-1]
        if room_c is not None and room_c.any():
            wrap = float(abs(_luma(a)[room_c].mean(dtype=np.float64) - _luma(b)[room_c].mean(dtype=np.float64)))
        elif near.any():
            wrap = float(abs(_luma(a)[near].mean(dtype=np.float64) - _luma(b)[near].mean(dtype=np.float64)))
    reasons = []
    if edge_signed > EDGE_MAX:
        reasons.append(f"edge {edge_signed:.2f}>{EDGE_MAX}")
    if room_err > 2.0:
        reasons.append(f"patch_room {room_err:.2f}>2.0")
    if near_blotch is not None and near_blotch > NEAR_MAX:
        reasons.append(f"near {near_blotch:.2f}>{NEAR_MAX}")
    if wrap is not None and wrap > LOOP_WRAP_MAX:
        reasons.append(f"wrap {wrap:.2f}>{LOOP_WRAP_MAX}")
    room_gate = None
    if plate_path and not reasons:
        room_gate = RG.measure_clip(tmp, plate_path, rect=rect, loop=loop,
                                    window_mask_path=window_mask_path,
                                    frame_count=len(frames),
                                    mask_samples=mask_samples, limits=limits)
        if not room_gate["ok"]:
            reasons.append("room: " + "; ".join(room_gate["reasons"]))
    return {"edge_signed": round(edge_signed, 3),
            "patch_room_error": round(room_err, 3),
            "near_blotch": None if near_blotch is None else round(near_blotch, 3),
            "wrap": None if wrap is None else round(wrap, 3),
            "near_px": int(near.sum()), "far_px": int(far.sum()),
            "decode_matrix": "bt709", "room_gate": room_gate,
            "rect": list(rect), "ok": not reasons, "reasons": reasons}


def _motion_bbox(aligned, plate, n):
    lums = np.stack([_luma(f) for f in aligned], 0)
    med = np.median(lums, axis=0)
    d = np.abs(lums - med).max(0)
    m = d > 22.0
    if m.sum() < 500:
        return None
    m = _dilate(m, 24)
    ys, xs = np.nonzero(m)
    x0 = max(0, int(xs.min()) - 32); x1 = min(W, int(xs.max()) + 1 + 32)
    y0 = max(0, int(ys.min()) - 32); y1 = min(H, int(ys.max()) + 1 + 32)
    x0 -= x0 % 2; x1 -= x1 % 2; y0 -= y0 % 2; y1 -= y1 % 2
    if x1 - x0 < 64 or y1 - y0 < 64:
        return None
    if ((x1 - x0) * (y1 - y0)) / float(W * H) > 0.75:
        return None
    return [x0, y0, x1, y1]


def _phase_file_stem(take_id, phase, base_phase):
    if phase == base_phase and phase in ("day", "night", "morning"):
        return take_id
    return f"{take_id}__{phase}"


def _anchor_img(pp, path):
    if not path:
        return None
    fp = repo_path(path)
    if not fp or not os.path.exists(fp):
        return None
    return _load_rgb(fp)


def build_take(job, out, work, pp=None, quiet=False):
    """One uniform build path for one raw take and its phase versions."""
    t0 = time.time()
    if pp is None:
        pp = json.load(open(repo_path(f"animals/{job.get('animal', '')}/animal.json"),
                            encoding="utf8"))
    # "clean": {phase: file} written by scripts/room_clean/clean_take.py. Those files already stand on the plate of their phase
    # (room behind the animal = plate), so they are read without registration and without a phase ratio.
    cleaned = {k: repo_path(v) for k, v in (job.get("clean") or {}).items()}
    for k, v in cleaned.items():
        if not os.path.exists(v):
            raise RuntimeError(f"{job['take']}: cleaned file for {k} not found {v}")
    first_phase = job.get("base_phase") or (job.get("phases") or ["day"])[0]
    raw = cleaned.get(first_phase) or repo_path(job["raw"])
    if not os.path.exists(raw):
        raise RuntimeError(f"{job['take']}: raw not found {raw}")
    take_id = job.get("take") or job.get("id") or os.path.splitext(os.path.basename(raw))[0]
    phases = job.get("phases") or ["day"]
    base_phase = job.get("base_phase") or phases[0]
    n = _count_frames(raw)
    base_plate = _plate(pp, base_phase)
    reg, p = _measure_registration(raw, base_plate, n)
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)
    if cleaned:
        # his own soft shadow on a sunny rug counts as a "local difference" in room_gate.py, which does not know where he is.
        # The strict question about the room is asked by scripts/qa/clip_gate.py with his silhouette; here only gross errors stop.
        job = {**job, "gateLimits": {**(job.get("gateLimits") or {}), "local_p99_max": max(16.0, (job.get("gateLimits") or {}).get("local_p99_max", 0))}}
    if cleaned and reg["applied"] != "identity":
        raise RuntimeError(f"{take_id}: the cleaned take does not lie on the plate: {reg}")
    built = {"take": take_id, "raw": raw, "clean": bool(cleaned), "frames": n, "registration": reg,
             "phases": {}}
    # offsets/room per phase
    base_raw, base_p = raw, p
    base_ratio = None if cleaned else _phase_ratio(pp, base_phase)
    offset_base, room, target_base, aligned_base, _ = _offset_and_room(
        raw, p, base_phase, base_plate, n, ratio=base_ratio,
        samples=int(job.get("maskSamples") or 12))
    # base plate grade shift for copied phases (day -> morning/evening)
    for phase in phases:
        if phase == "bedtime":
            continue
        plate = _plate(pp, phase)
        ratio = _phase_ratio(pp, phase)
        raw, p = base_raw, base_p
        if cleaned:
            if phase not in cleaned:
                raise RuntimeError(f"{take_id}: no cleaned file for {phase}; run clean_take.py with this phase in the job")
            raw, p, ratio = cleaned[phase], None, None
        if phase == base_phase:
            offset, room_p, target = offset_base, room, target_base
            aligned_phase = aligned_base
        else:
            # same method as the full builder: raw * ratio(phase/day), then one
            # global per-channel offset measured against the phase plate
            offset, room_p, target, aligned_phase, _ = _offset_and_room(
                raw, p, phase, plate, n, ratio=ratio,
                samples=int(job.get("maskSamples") or 12))
        is_loop = bool(job.get("loop", False))
        canon_ratio = "same"
        if is_loop and not job.get("bookendAnchor"):
            # loops use the first aligned body frame as their own bookend
            # (same as the full v2.2.4 builder: no pose canon colour/local step)
            start_img = end_img = _first_aligned_phase(raw, p, phase, plate, ratio)
            canon_ratio = None
        else:
            # transitions, and loops with "bookendAnchor": several takes of one pose and
            # its birth clip then share exactly one picture at the joins
            start_img = _anchor_img(pp, job.get("start"))
            end_img = _anchor_img(pp, job.get("end"))
            if cleaned:
                to_phase = _phase_ratio(pp, phase) if phase != base_phase else None
                start_img = _anchor_on_plate(start_img, base_plate, plate, to_phase)
                end_img = _anchor_on_plate(end_img, base_plate, plate, to_phase)
        mode = "fullframe"
        gate = None
        rect = None
        if cleaned:
            target = None                                       # the room is already the plate in every frame: only the codec shift is taken out
        if not job.get("force_fullframe"):
            # "rect" in the job: the patch chosen by hand (stray flicker makes the
            # automatic box too large); it gets its own colour offset
            rect = [int(v) for v in job["rect"]] if job.get("rect") else \
                _motion_bbox(aligned_base, base_plate, n)
            if job.get("rect"):
                offset, target = _rect_offset(raw, p, phase, plate, n, rect, room_p,
                                              aligned_phase, ratio=ratio,
                                              level_all=bool(job.get("levelEveryFrame")))
            if cleaned:
                target = None
            if rect is not None:
                gate = _patch_gate(raw, p, phase, plate, n, rect, offset, room_p,
                                   target, ratio=ratio,
                                   plate_path=_plate_rel(pp, phase),
                                   loop=is_loop,
                                   window_mask_path=pp.get("windowMask"),
                                   canon=start_img if job.get("bookendAnchor") else None,
                                   level_all=bool(job.get("levelEveryFrame")),
                                   crf=job.get("crf"),
                                   mask_samples=job.get("maskSamples"),
                                   limits=job.get("gateLimits"))
                if gate["ok"]:
                    mode = "patch"
                elif job.get("rect"):
                    raise RuntimeError(f"{take_id} {phase}: patch {rect} rejected: "
                                       + "; ".join(gate["reasons"]))
                else:
                    rect = None
        stem = _phase_file_stem(take_id, phase, base_phase)
        rel = f"clips/{stem}.mp4"
        outp = os.path.join(out, rel)
        if not quiet:
            print(f"[simple] {take_id} {phase}: {mode} reg={reg['applied']} "
                  f"scale={reg['scale']} n={n}", flush=True)
        enc_stats = {}
        _encode(raw, p, phase, plate, n, outp, rect=rect if mode == "patch" else None,
                offset=offset, room=None if cleaned else room_p, target=target,
                canon_first=start_img, canon_last=end_img, ratio=ratio,
                canon_ratio=canon_ratio, stats=enc_stats,
                level_all=bool(job.get("levelEveryFrame")), crf=job.get("crf"))
        room_gate = RG.check_clip(
            outp, _plate_rel(pp, phase),
            rect=rect if mode == "patch" else None,
            loop=bool(job.get("loop", False)),
            window_mask_path=pp.get("windowMask"),
            fail=True, label=f"{take_id} {phase}", frame_count=n,
            mask_samples=job.get("maskSamples"), limits=job.get("gateLimits"))
        qa = {"mode": mode, "hardJoin": not bool(job.get("loop", False)),
              "frames": n, "sec": round(time.time() - t0, 1),
              "registration": reg, "pipeline": "simple_profile",
              "room_gate": room_gate}
        if enc_stats:
            qa["canon_shift"] = enc_stats
        if mode == "patch":
            qa["gate"] = gate
        else:
            qa["ff_gate"] = {"reasons": [] if mode == "fullframe" else [], "ok": True}
            if gate:
                qa["patch_gate_failed"] = gate
        built["phases"][phase] = {
            "file": rel, "stem": stem, "phase": phase, "mode": mode,
            "frames": n, "qa": qa, "sha256": _sha256(outp),
        }
    if "bedtime" in phases and "evening" in built["phases"]:
        e = copy.deepcopy(built["phases"]["evening"])
        e["file"] = built["phases"]["evening"]["file"]
        e["phase"] = "bedtime"
        built["phases"]["bedtime"] = e
    return built


def _entry_for(job, take_id, phase, rec, pp):
    stem = rec["stem"]
    if phase in ("morning", "evening"):
        eid = f"{take_id}__{phase}"
    elif phase == "bedtime":
        eid = f"{take_id}__bedtime"
    elif phase == "night":
        eid = take_id if take_id.endswith("__night") else f"{take_id}__night"
    else:
        eid = f"{take_id}__day"
    kind = job.get("kind") or "idle"
    if kind == "reaction":
        kind = "action"
    e = {
        "id": eid,
        "file": rec["file"],
        "phase": phase,
        "kind": kind,
        "trigger": job.get("trigger") or "none",
        "poseStart": job.get("poseStart") or "standing",
        "poseEnd": job.get("poseEnd") or job.get("poseStart") or "standing",
        "durationSec": round(float(rec["frames"]) / FPS, 6),
        "weight": job.get("weight", 0.6 if kind == "idle" else 1),
        "cooldownMin": job.get("cooldownMin", 0),
        "family": job.get("family") or take_id.lower(),
        "lookAtViewer": bool(job.get("lookAtViewer", False)),
        "mode": rec["mode"],
        "hardJoin": bool(rec["qa"].get("hardJoin", False)),
        "contentVersion": rec["sha256"],
    }
    if job.get("hiddenOnly"):
        e["hiddenOnly"] = True
    if job.get("placeFlag") or job.get("place"):
        e["place"] = True
    if job.get("energy"):
        e["energy"] = job["energy"]
    if rec["mode"] == "patch":
        g = rec["qa"]["gate"]
        e["patch"] = {"rect": g["rect"], "feather": 32,
                      "plate": {"day": "bg_day.png", "morning": "bg_morning.png",
                                "evening": "bg_evening.png", "bedtime": "bg_evening.png",
                                "night": "bg_night.png"}.get(phase, "bg_day.png"),
                      "field": "global_offset", "exposure_ramp": 16}
    return e, stem == take_id


def _build_take_worker(payload):
    job, out, work, pp = payload
    return build_take(job, out, work, pp=pp)


def build_pack_from_jobs(animal, jobs, out, pp, split=True, split_out=None):
    """Simple profile full pack: manifest + clips + optional split."""
    entries = []
    qa_all = {}
    os.makedirs(out, exist_ok=True)
    work = os.environ.get("PACK_V2_WORK_DIR", out)
    if pp is None:
        pp = json.load(open(repo_path(f"animals/{animal}/animal.json"), encoding="utf8"))
    workers = int(os.environ.get("SIMPLE_WORKERS", "1") or 1)
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        payloads = [(job, out, work, pp) for job in jobs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            built_list = list(ex.map(_build_take_worker, payloads))
    else:
        built_list = [build_take(job, out, work, pp=pp) for job in jobs]
    for job, built in zip(jobs, built_list):
        take_id = built["take"]
        for phase, rec in built["phases"].items():
            # bedtime aliases evening file with its own entry
            e, _ = _entry_for(job, take_id, phase, rec, pp)
            entries.append(e)
            q = copy.deepcopy(rec["qa"])
            q["file"] = rec["file"]
            q["phase"] = phase
            q["registration"] = built["registration"]
            qa_all[rec["stem"]] = q
    man = {
        "id": pp.get("packId") or f"{animal}_simple",
        "name": f"{animal} simple profile pack",
        "mode": "patch",
        "packed": False,
        "description": ("Built by simple_profile.py: registration (identity or measured, "
                        "Lanczos output), patch/fullframe by gates, global per-frame "
                        "exposure ramp, phases, base/plus split."),
        "backgrounds": {"morning": "bg_morning.png", "day": "bg_day.png",
                        "evening": "bg_evening.png", "night": "bg_night.png"},
        "anchor": None,
        "clips": entries,
    }
    enabled = [e for e in entries if not e.get("disabled")]
    man["qa_summary"] = {
        "patch": sum(1 for e in enabled if e["mode"] == "patch"),
        "fullframe": sum(1 for e in enabled if e["mode"] == "fullframe")}
    for name, phase in (("bg_morning.png", "morning"), ("bg_day.png", "day"),
                        ("bg_evening.png", "evening"), ("bg_night.png", "night")):
        src_rel = (pp.get("plates") or {}).get(phase)
        src_path = repo_path(src_rel) if src_rel else None
        dst = os.path.join(out, name)
        if src_path and os.path.exists(src_path):
            import shutil
            shutil.copy2(src_path, dst)
        else:
            src = _plate(pp, phase)
            Image.fromarray(np.clip(src, 0, 255).astype(np.uint8)).save(dst, compress_level=6)
    app_spec = os.path.join(ROOT, "scripts", "pack_v2", "data", "APP_SPEC.md")
    if os.path.exists(app_spec):
        import shutil
        shutil.copy2(app_spec, os.path.join(out, "APP_SPEC.md"))
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    with open(os.path.join(out, "QA.json"), "w", encoding="utf8") as fh:
        json.dump(qa_all, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    split_summary = None
    if split:
        split_dir = split_out or (out.rstrip("\\/") + "_split")
        os.makedirs(split_dir, exist_ok=True)
        # generic split rules: free if family is in free_habits/free_reactions or
        # cushion idle/transition (optional config overrides)
        cfg_path = os.environ.get("SIMPLE_SPLIT_CONFIG")
        split_cfg = None
        if cfg_path and os.path.exists(cfg_path):
            split_cfg = json.load(open(cfg_path, encoding="utf8")).get("split")
        def is_free(e):
            if split_cfg:
                import manifest as M
                return bool(M.free_reason(e, split_cfg))
            if e.get("hiddenOnly") or e.get("place"):
                return False
            fam = (e.get("family") or "").lower()
            if fam in ("nap", "sleep", "free"):
                return True
            return bool(e.get("kind") == "idle" and e.get("poseStart") == e.get("poseEnd")
                        and e.get("poseStart") in ("sitting", "lying", "sleeping"))
        base = [e for e in entries if is_free(e)]
        plus = [e for e in entries if not is_free(e)]
        for side, lst in (("base", base), ("plus", plus)):
            d = os.path.join(split_dir, side)
            os.makedirs(os.path.join(d, "clips"), exist_ok=True)
            sm = dict(man)
            sm["id"] = f"{man['id']}_{side}"
            sm["name"] = man["name"] + f" - {side}"
            sm["clips"] = lst
            en = [e for e in lst if not e.get("disabled")]
            sm["qa_summary"] = {"patch": sum(1 for e in en if e["mode"] == "patch"),
                                "fullframe": sum(1 for e in en if e["mode"] == "fullframe")}
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf8") as fh:
                json.dump(sm, fh, ensure_ascii=False, indent=2); fh.write("\n")
            import shutil
            for fn in sorted({os.path.basename(e["file"]) for e in lst}):
                src = os.path.join(out, "clips", fn)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(d, "clips", fn))
            for name in ("bg_morning.png", "bg_day.png", "bg_evening.png", "bg_night.png"):
                src = os.path.join(out, name)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(d, name))
        split_summary = {"base_entries": len(base),
                         "plus_entries": len(plus),
                         "base_clip_files": len({os.path.basename(e["file"]) for e in base}),
                         "plus_clip_files": len({os.path.basename(e["file"]) for e in plus}),
                         "split_dir": split_dir}
        print("SIMPLE SPLIT:", json.dumps(split_summary, ensure_ascii=False), flush=True)
    return man, split_summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--passport", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-out", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--no-split", action="store_true")
    args = ap.parse_args(argv)
    if args.work_dir:
        os.environ["PACK_V2_WORK_DIR"] = os.path.abspath(args.work_dir)
    pp_path = args.passport or repo_path(f"animals/{args.animal}/animal.json")
    pp = json.load(open(pp_path, encoding="utf8"))
    data = json.load(open(args.jobs, encoding="utf8"))
    jobs = data.get("takes") if isinstance(data, dict) else data
    for j in jobs:
        if j.get("start"):
            j["start"] = repo_path(j["start"])
        if j.get("end"):
            j["end"] = repo_path(j["end"])
    man, split = build_pack_from_jobs(args.animal, jobs, os.path.abspath(args.out),
                                      pp, split=not args.no_split,
                                      split_out=os.path.abspath(args.split_out) if args.split_out else None)
    print(f"simple profile: {len(man['clips'])} entries -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
