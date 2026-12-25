#!/usr/bin/env python
"""Automatic checks for raw takes (stage 0 part 2, B1).

Usage:
  python scripts/qa/check_takes.py --animal mikki --ids MK-S-29,MK-V-10
  python scripts/qa/check_takes.py --animal mikki --run out/base-pack/b4/seedance/20261204T102833

Gives every raw take green / yellow / red with plain reasons. It only sorts
work for Pavel; it never accepts or rejects a take and never writes verdicts.

Checks: framing, ends, snaps, size, night, character (head crops compared with
approved takes using the free local MobileNetV2-7 ONNX model), extras as hints.
Outputs per run: checks.json + one sheet per take (worst first) in <out>/checks.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "pack_v2"))

import paths as P  # noqa: E402

FFMPEG = P.repo_path("node_modules/ffmpeg-static/ffmpeg.exe")
MODEL_PATH = os.environ.get(
    "CHECK_TAKES_CHARACTER_MODEL",
    os.path.join(ROOT, "build", "models", "mobilenetv2-7.onnx"))
MODEL_LAYER = "mobilenetv20_features_pool0_fwd"
SEEDANCE_ZOOM = os.path.join(ROOT, "scripts", "anchors", "seedance_zoom.json")
W, H = 720, 1280
SMALL_W, SMALL_H = 180, 320
REG_W, REG_H = 360, 640

# Thresholds: calibrated by scripts/qa/calibrate_check_takes.py with 5-fold
# cross-validation on the rated Mikki library takes (see report). Values are
# replaced by the calibration output.
DEFAULT_THRESHOLDS = {
    "framing": {
        # score = max(room_mae/mae, shift/shift, scale_pct/scale_pct,
        #             room_move/room_move); >soft -> yellow, >soft*hard_mult -> red
        "mae": 12.7, "shift": 6.1, "scale_pct": 0.85,
        "room_move": 1.35, "soft": 1.0, "hard_mult": 2.0,
    },
    "ends": {
        "start_soft": 21.0, "start_hard": 27.0,
        "end_soft": 21.0, "end_hard": 27.0,
        "seam_soft": 6.0, "seam_hard": 9.3,
    },
    "snaps": {
        # score = max(jerk_ratio/jerk_ratio, jerk_abs/jerk_abs,
        #             tail_share/tail_share, tail_ratio/tail_ratio,
        #             maxdiff/maxdiff when motion_total>motion_min);
        # >soft -> yellow, >soft*hard_mult -> red
        "jerk_ratio": 2.5, "jerk_abs": 4.5,
        "tail_share": 0.42, "tail_ratio": 2.4,
        "maxdiff": 3.2, "motion_min": 0.80, "soft": 1.0, "hard_mult": 1.5,
    },
    "size": {
        "head_soft_pct": 105.0, "head_hard_pct": 112.5,
        "growth_soft_pct": 2250.0, "growth_hard_pct": 3750.0,
    },
    "night": {
        "luma_soft": 14.0, "luma_hard": 28.0,
    },
    "character": {
        "sim_soft": 0.70, "sim_hard": 0.60,
    },
    "extras": {
        "object_area_soft": 300000, "object_area_hard": 350000,
        "object_change_soft": 15.5, "object_change_hard": 18.0,
    },
}


def _decode_small(path):
    """All frames at SMALL_W x SMALL_H, rgb24, smpte170m->pc like the builder."""
    fb = SMALL_W * SMALL_H * 3
    vf = ("scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          "out_color_matrix=smpte170m,scale=180:320:flags=area,format=rgb24")
    pr = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                         "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if pr.returncode != 0:
        raise RuntimeError(f"decode {path}: {pr.stderr.decode('utf8', 'replace')[-300:]}")
    n = len(pr.stdout) // fb
    if n < 1:
        raise RuntimeError(f"no frames in {path}")
    return np.frombuffer(pr.stdout[:n * fb], np.uint8).reshape(n, SMALL_H, SMALL_W, 3)


def _decode_selected(path, idxs, w=W, h=H):
    idxs = sorted(set(int(i) for i in idxs if int(i) >= 0))
    if not idxs:
        return []
    sel = "+".join(f"eq(n\\,{i})" for i in idxs)
    vf = (f"select='{sel}',scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          f"out_color_matrix=smpte170m,scale={w}:{h}:flags=area,format=rgb24")
    fb = w * h * 3
    pr = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                         "-fps_mode", "passthrough", "-f", "rawvideo",
                         "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if pr.returncode != 0 or len(pr.stdout) < fb:
        raise RuntimeError(f"decode selected {path}: {pr.stderr.decode('utf8', 'replace')[-200:]}")
    n = len(pr.stdout) // fb
    return [(idxs[k] if k < len(idxs) else idxs[-1],
             np.frombuffer(pr.stdout[k * fb:(k + 1) * fb], np.uint8).reshape(h, w, 3))
            for k in range(min(n, len(idxs)))]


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
    for _ in range(18):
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
        q[0] = np.clip(q[0], 0.95, 1.05)
        q[1] = np.clip(q[1], -40, 40); q[2] = np.clip(q[2], -40, 40)
        if np.abs(dq).max() < 1e-5:
            break
    return q, len(xs)


def _warp_coords(p, w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = p[0] * xx + p[1] * yy + p[2]
    v = p[3] * xx + p[4] * yy + p[5]
    valid = (u >= 0) & (v >= 0) & (u <= w - 1.001) & (v <= h - 1.001)
    uc = np.clip(u, 0, w - 1.001); vc = np.clip(v, 0, h - 1.001)
    x0 = np.floor(uc).astype(np.int32); y0 = np.floor(vc).astype(np.int32)
    tx = (uc - x0)[..., None]; ty = (vc - y0)[..., None]
    return x0, y0, tx, ty, valid


def _warp_bilinear(frame, coords):
    x0, y0, tx, ty, valid = coords
    tx1 = (1 - tx).astype(np.float64); ty1 = (1 - ty).astype(np.float64)
    f = frame.astype(np.float32)
    a = f[y0, x0]; b = f[y0, x0 + 1]; c = f[y0 + 1, x0]; d = f[y0 + 1, x0 + 1]
    out = a * tx1 * ty1 + b * tx * ty1 + c * tx1 * ty + d * tx * ty
    return out, valid


def _load_img(path, mode="RGB"):
    return Image.open(path).convert(mode)


def _plate_array(pp, phase):
    rel = (pp.get("plates") or {}).get(phase) or (pp.get("plates") or {}).get("day")
    if not rel:
        raise RuntimeError(f"no plate for phase {phase} in passport {pp.get('id')}")
    p = os.path.join(ROOT, rel) if not os.path.isabs(rel) else rel
    return np.asarray(_load_img(p, "RGB").resize((W, H), Image.Resampling.BILINEAR), np.float32)


def _anchor_array(path):
    if not path:
        return None
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(p):
        return None
    return np.asarray(_load_img(p, "RGB").resize((W, H), Image.Resampling.BILINEAR), np.float32)


def _mae(a, b, mask=None):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    if mask is not None and mask.any():
        return float(d[mask].mean())
    return float(d.mean())


def _normalized_mae(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    off = (b - a).reshape(-1, 3).mean(axis=0)
    return float(np.abs(a + off - b).mean())


def _animal_mask_bbox(frame, plate, contact=None, min_area=250):
    """Strong plate-difference mask + clean-up + component at the place."""
    import cv2
    diff = np.abs(frame.astype(np.float32) - plate)
    dmax = diff.max(axis=2); dsum = diff.sum(axis=2)
    strong = (dmax >= 38.0) & (dsum >= 85.0)
    k3 = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    cands = [i for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]
    if not cands:
        return None
    if contact is not None:
        cx, cy = float(contact[0]), float(contact[1])
        best = None; bestd = 1e9
        for i in cands:
            x, y, w, h, area = [int(v) for v in stats[i]]
            dx = max(x - cx, 0, cx - (x + w - 1)); dy = max(y - cy, 0, cy - (y + h - 1))
            d = math.hypot(dx, dy)
            if d < bestd:
                bestd = d; best = i
        if bestd > 60:
            best = max(cands, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    else:
        best = max(cands, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    x, y, w, h, area = [int(v) for v in stats[best]]
    if w * h > 0.40 * W * H:
        return None
    mask = lab == best
    return mask, {"x": x, "y": y, "w": w, "h": h, "area": area}


def _head_width(mask, box):
    x, y, w, h = box["x"], box["y"], box["w"], box["h"]
    top = mask[y:y + max(1, int(round(h * 0.25))), x:x + w]
    ys, xs = np.nonzero(top)
    if not len(xs):
        return None
    return int(xs.max() - xs.min() + 1)


def _motion_metrics(small):
    n = small.shape[0]
    f = small.astype(np.float32)
    diffs = np.array([0.0] + [float(np.abs(f[i] - f[i - 1]).mean()) for i in range(1, n)])
    body = diffs[2:n - 2] if n > 6 else diffs[1:]
    med = float(np.median(body)) if len(body) else 0.0
    # isolated snaps: interior frame, one-frame spike vs +-2 neighbours
    jerks = []
    edge = 4
    for i in range(edge, n - edge):
        d = float(diffs[i])
        neigh = max([float(diffs[j]) for j in range(max(1, i - 2), min(n, i + 3))
                     if j != i] + [0.0])
        ratio = d / max(neigh, 0.05)
        if d > 2.5 and (ratio > 2.5 or (d > 5.0 and ratio > 1.6)):
            jerks.append({"frame": i, "diff": round(d, 2), "ratio": round(ratio, 2)})
    tail_len = max(8, min(16, n // 8))
    tot = float(diffs[1:].sum()) + 1e-6
    tail_share = float(diffs[-tail_len:].sum()) / tot
    tail_mean = float(diffs[-tail_len:].mean())
    body_mean = float(diffs[4:max(5, n - tail_len)].mean()) if n > tail_len + 5 else med
    tail_ratio = tail_mean / max(body_mean, 0.08)
    max_jerk_ratio = float(max([j["ratio"] for j in jerks], default=0.0))
    max_jerk_abs = float(max([j["diff"] for j in jerks], default=0.0))
    # motion curve every 8th frame: changed pixels > 18 vs frame 0 after median shift
    idxs = list(range(0, n, 8))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    base = f[0]
    curve = []
    for i in idxs:
        fr = f[i]
        shift = np.median((fr - base).reshape(-1, 3), axis=0)
        d = np.abs(fr - base - shift).max(axis=2)
        curve.append(int((d > 18).sum()))
    jump = 0.0
    for a, b in zip(curve[:-1], curve[1:]):
        lo = min(a, b); hi = max(a, b)
        if lo > 50:
            jump = max(jump, hi / max(lo, 1))
    return {
        "motion_total": round(float(diffs[1:].mean()), 3),
        "motion_median": round(med, 3),
        "jerk_count": len(jerks),
        "jerk_max_ratio": round(max_jerk_ratio, 2),
        "jerk_max_abs": round(max_jerk_abs, 2),
        "jerks": jerks[:5],
        "tail_share": round(tail_share, 3),
        "tail_ratio": round(tail_ratio, 2),
        "curve_jump": round(jump, 2),
        "curve": curve,
        "diffs": [round(float(x), 3) for x in diffs],
    }


def _framing_metrics(reg_frames, plate, small, n):
    pl = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).resize(
        (REG_W, REG_H), Image.Resampling.BILINEAR)
    plate_l = _luma(np.asarray(pl, np.float32))
    lums = np.stack([_luma(f) for _, f in reg_frames], 0)
    med = np.median(lums, axis=0)
    rng = lums.max(axis=0) - lums.min(axis=0)
    moving = rng > 18.0
    room = ~_dilate(moving, 16)
    if room.mean() < 0.15:
        room = np.ones_like(room)
    q, npts = _fit_isotropic(med, plate_l, room)
    scale = float(q[0]); tx = float(q[1]) * (W / REG_W); ty = float(q[2]) * (H / REG_H)
    mae_before = float(np.mean([np.abs(_luma(f) - plate_l)[room].mean() for _, f in reg_frames]))
    # after: recompute with u = a*x+tx, v = a*y+ty
    acc = []
    yy, xx = np.mgrid[0:REG_H, 0:REG_W].astype(np.float32)
    for _, f in reg_frames:
        val = _bilinear(_luma(f), q[0] * xx + q[1], q[0] * yy + q[2])
        acc.append(float(np.abs(val - plate_l)[room].mean()))
    mae_after = float(np.mean(acc))
    # expected transforms: identity (prepared input) or Seedance zoom (legacy)
    exp = None
    if os.path.exists(SEEDANCE_ZOOM):
        z = json.load(open(SEEDANCE_ZOOM, encoding="utf8"))
        exp = (float(z.get("scale", 1.021)), float(z.get("shift", [-7.12, -13.49])[0]),
               float(z.get("shift", [-7.12, -13.49])[1]))
    cases = [("identity", (1.0, 0.0, 0.0))]
    if exp:
        cases.append(("seedance_zoom", exp))
    best = None
    for name, (es, etx, ety) in cases:
        sc_err = abs(scale - es) / es * 100.0
        sh_err = max(abs(tx - etx), abs(ty - ety))
        if best is None or sc_err * 2 + sh_err < best[1] * 2 + best[2]:
            best = (name, sc_err, sh_err)
    # room movement inside clip (small frames, static room)
    sf = small.astype(np.float32)
    sl = np.stack([_luma(x) for x in sf], 0)
    smed = np.median(sl, axis=0)
    srng = sl.max(axis=0) - sl.min(axis=0)
    sroom = ~_dilate(srng > 16.0, 6)
    if sroom.mean() < 0.15:
        sroom = np.ones_like(sroom)
    frame_room_mae = [float(np.abs(l - smed)[sroom].mean()) for l in sl]
    room_move = float(np.percentile(frame_room_mae, 95)) if frame_room_mae else 0.0
    room_drift = float(max(frame_room_mae)) if frame_room_mae else 0.0
    return {
        "scale": round(scale, 5), "tx_px": round(tx, 2), "ty_px": round(ty, 2),
        "max_disp_px": round(max(abs(tx), abs(ty), abs(scale - 1) * max(W, H)), 2),
        "expected_case": best[0], "scale_err_pct": round(best[1], 2),
        "shift_err_px": round(best[2], 2),
        "room_mae_before": round(mae_before, 2), "room_mae_after": round(mae_after, 2),
        "room_move": round(room_move, 2), "room_drift": round(room_drift, 2),
        "room_px": int(room.sum()), "fit_points": npts,
    }


def _character_embedding(crops):
    if not os.path.exists(MODEL_PATH):
        return None
    import cv2
    if not hasattr(_character_embedding, "_net"):
        _character_embedding._net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    net = _character_embedding._net
    embs = []
    for rgb in crops:
        blob = cv2.dnn.blobFromImage(rgb, 1 / 255.0, (224, 224),
                                     (0.485, 0.456, 0.406), swapRB=True, crop=False)
        net.setInput(blob)
        o = net.forward(MODEL_LAYER).ravel().astype(np.float32)
        n = float(np.linalg.norm(o)) + 1e-8
        embs.append(o / n)
    if not embs:
        return None
    e = np.mean(embs, axis=0)
    return e / (float(np.linalg.norm(e)) + 1e-8)


def _head_crop(frame, box, pad=14):
    if box is None:
        x, y, w, h = int(W * 0.2), int(H * 0.5), int(W * 0.6), int(H * 0.35)
    else:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        h = max(40, int(h * 0.20))
    x0 = max(0, x - pad); y0 = max(0, y - pad)
    x1 = min(W, x + w + pad); y1 = min(H, y + h + pad)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    crop = Image.fromarray(frame[y0:y1, x0:x1].astype(np.uint8))
    return np.asarray(crop.resize((224, 224), Image.Resampling.BILINEAR), np.uint8)


def _extras_metrics(selected, box, plate, small):
    # room / new object persistence outside the animal box, after level match
    out = {"breath_hint": False, "tag_text_hint": False,
           "object_area": 0, "object_change": 0.0}
    if not selected:
        return out
    (i0, f0), (i1, f1) = selected[0], selected[-1]
    def adj(f):
        off = (plate - f.astype(np.float32)).reshape(-1, 3).mean(axis=0)
        return f.astype(np.float32) + off
    a0 = adj(f0); a1 = adj(f1)
    mask_ok = np.ones((H, W), bool)
    if box is not None:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        bx = np.zeros((H, W), bool)
        bx[max(0, y - 40):min(H, y + h + 40), max(0, x - 40):min(W, x + w + 40)] = True
        mask_ok = ~bx
    d = np.abs(a1 - a0).max(axis=2)
    out["object_change"] = round(float(d[mask_ok].mean()), 2) if mask_ok.any() else 0.0
    d0 = np.abs(a0 - plate).max(axis=2)
    strong = (d0 > 42) & mask_ok
    try:
        import cv2
        n, lab, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), 8)
        out["object_area"] = int(sum(int(stats[i, cv2.CC_STAT_AREA])
                                     for i in range(1, n)
                                     if int(stats[i, cv2.CC_STAT_AREA]) >= 300))
    except Exception:
        pass
    # breath heuristic: bright low-saturation pixels above the head in the middle
    if box is not None:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        ry0 = max(0, y - 60); ry1 = y + 10
        rx0 = max(0, x); rx1 = min(W, x + w)
        if ry1 > ry0 + 4 and rx1 > rx0 + 4:
            mids = selected[1:-1] or selected
            vals = []
            for _, fr in mids:
                reg = fr[ry0:ry1, rx0:rx1].astype(np.float32)
                l = _luma(reg); sat = reg.max(axis=2) - reg.min(axis=2)
                vals.append(float(((l > 205) & (sat < 22)).mean()))
            out["breath_score"] = round(max(vals) if vals else 0.0, 4)
            out["breath_hint"] = bool(vals and max(vals) > 0.18)
    # tag text heuristic: high contrast small bright edges below the head
    if box is not None:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        ty0 = min(H - 2, y + max(1, int(h * 0.16)))
        ty1 = min(H, y + max(8, int(h * 0.34)))
        tx0 = max(0, x + max(0, int(w * 0.25)))
        tx1 = min(W, x + max(8, int(w * 0.75)))
        if ty1 > ty0 + 2 and tx1 > tx0 + 2:
            reg = _luma(f0[ty0:ty1, tx0:tx1])
            gx = np.abs(np.diff(reg, axis=1)); gy = np.abs(np.diff(reg, axis=0))
            edges = ((gx[:-1, :] if gx.shape[0] > gy.shape[0] else gx) +
                     (gy[:, :-1] if gy.shape[1] > gx.shape[1] else gy))
            bright = float(((reg > 170)).mean()) if reg.size else 0.0
            edge_ratio = float((gx > 45).mean()) if gx.size else 0.0
            out["tag_edge"] = round(edge_ratio, 4)
            out["tag_text_hint"] = bool(bright > 0.08 and edge_ratio > 0.06)
    return out


def compute_metrics(path, meta, pp, ref_embeddings=None):
    """All raw metric values for one take (no thresholds applied)."""
    phase = meta.get("phase") or "day"
    plate = _plate_array(pp, phase)
    small = _decode_small(path)
    n = small.shape[0]
    idxs_reg = sorted(set(int(round(x)) for x in np.linspace(
        max(1, int(n * 0.08)), max(2, int(n * 0.92) - 1), 13)))
    idxs_reg = [min(max(0, i), n - 1) for i in idxs_reg]
    reg_small = _decode_selected(path, idxs_reg, REG_W, REG_H)
    framing = _framing_metrics(reg_small, plate, small, n)
    # full frames for ends/size/character/sheet
    picks = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    sel_full = _decode_selected(path, picks, W, H)
    frame_by_idx = {i: f for i, f in sel_full}
    p = [framing["scale"], 0.0, framing["tx_px"], 0.0, framing["scale"], framing["ty_px"]]
    use_p = abs(framing["scale"] - 1.0) < 0.06 and abs(framing["tx_px"]) < 60 and abs(framing["ty_px"]) < 60
    coords = _warp_coords(p, W, H) if use_p else None
    def aligned(fr):
        if coords is None:
            return fr.astype(np.float32)
        out, valid = _warp_bilinear(fr, coords)
        out[~valid] = plate[~valid]
        return out
    aligned_frames = [(i, aligned(f)) for i, f in sel_full]
    first = aligned_frames[0][1]; last = aligned_frames[-1][1]
    start_a = _anchor_array(meta.get("start"))
    end_a = _anchor_array(meta.get("end"))
    ends = {}
    if start_a is not None:
        ends["start_mae"] = round(_normalized_mae(first, start_a), 2)
        ends["start_mae_raw"] = round(_mae(first, start_a), 2)
    if end_a is not None:
        ends["end_mae"] = round(_normalized_mae(last, end_a), 2)
        ends["end_mae_raw"] = round(_mae(last, end_a), 2)
    loop = bool(meta.get("loop"))
    if loop or (start_a is None and end_a is None and meta.get("poseStart") == meta.get("poseEnd")):
        ends["seam_mae"] = round(_normalized_mae(last, first), 2)
        ends["seam_mae_raw"] = round(_mae(last, first), 2)
    # size + head boxes on selected aligned frames
    contact = None
    place = meta.get("place") or "cushion"
    rec_place = (pp.get("places") or {}).get(place) or {}
    contact = rec_place.get("contactPoint")
    boxes = []; heads = []; masks = []
    for idx, fr in aligned_frames:
        off = np.median((plate - fr).reshape(-1, 3), axis=0)
        adjf = fr + off[None, None, :]
        res = _animal_mask_bbox(adjf, plate, contact=contact)
        if res is None:
            boxes.append(None); heads.append(None); masks.append(None)
            continue
        m, b = res
        boxes.append(b); masks.append(m)
        heads.append(_head_width(m, b))
    head_vals = [v for v in heads if v]
    head_canon = ((pp.get("headWidthCanon") or {}).get(place) or {})
    canon_px = head_canon.get("px")
    head_median = float(np.median(head_vals)) if head_vals else None
    size_ratio = ((head_median / canon_px - 1.0) * 100.0
                  if head_median and canon_px else None)
    if len(head_vals) >= 2:
        growth = (max(head_vals) / max(1.0, min(head_vals)) - 1.0) * 100.0
    else:
        growth = None
    areas = [b["area"] for b in boxes if b]
    area_growth = ((max(areas) / max(1.0, min(areas)) - 1.0) * 100.0
                   if len(areas) >= 2 else None)
    size = {"place": place, "head_width_px": round(head_median, 1) if head_median else None,
            "head_canon_px": canon_px, "size_ratio_pct": round(size_ratio, 2) if size_ratio is not None else None,
            "head_growth_pct": round(growth, 2) if growth is not None else None,
            "area_growth_pct": round(area_growth, 2) if area_growth is not None else None,
            "boxes": boxes}
    snaps = _motion_metrics(small)
    # night brightness
    night = {"phase": phase}
    if phase == "night":
        sl = np.stack([_luma(x) for x in small.astype(np.float32)], 0)
        smed = np.median(sl, axis=0)
        srng = sl.max(axis=0) - sl.min(axis=0)
        sroom = ~_dilate(srng > 16.0, 6)
        if sroom.mean() < 0.1:
            sroom = np.ones_like(sroom)
        pl_small = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).resize(
            (SMALL_W, SMALL_H), Image.Resampling.BILINEAR)
        plate_l = _luma(np.asarray(pl_small, np.float32))
        clip_l = float(np.median(sl[:, sroom]))
        plate_mean = float(plate_l[sroom].mean())
        night.update({"clip_luma": round(clip_l, 2), "plate_luma": round(plate_mean, 2),
                      "luma_delta": round(clip_l - plate_mean, 2)})
    # character head crops (3 positions)
    crops = []
    for k in (1, 2, 3):
        if k < len(aligned_frames):
            idx, fr = aligned_frames[k]
            box = boxes[k] if k < len(boxes) else None
            c = _head_crop(fr, box)
            if c is not None:
                crops.append(c)
    if not crops:
        c = _head_crop(first, boxes[0] if boxes else None)
        if c is not None:
            crops.append(c)
    emb = _character_embedding(crops)
    character = {"model": "MobileNetV2-7 ONNX (pool0, 1280-d)",
                 "embedding": [round(float(x), 5) for x in emb] if emb is not None else None}
    extras = _extras_metrics(aligned_frames, boxes[0] if boxes else None, plate, small)
    return {
        "frames": n, "phase": phase,
        "framing": framing, "ends": ends, "snaps": snaps, "size": size,
        "night": night, "character": character, "extras": extras,
        "context": {"place": place, "poseStart": meta.get("poseStart"),
                    "poseEnd": meta.get("poseEnd"), "loop": loop},
    }


def _verdict(metrics, thr, sim=None):
    """Assign per-check status green/yellow/red + plain reasons (sorting only)."""
    checks = {}
    reasons = []
    def add(name, status, reason):
        checks[name] = status
        if reason:
            reasons.append(reason)

    f = metrics["framing"]; t = thr["framing"]
    f_score = max(
        f["room_mae_after"] / max(t["mae"], 1e-6),
        f["shift_err_px"] / max(t["shift"], 1e-6),
        f["scale_err_pct"] / max(t["scale_pct"], 1e-6),
        f["room_move"] / max(t["room_move"], 1e-6),
    )
    if f_score > t["soft"] * t["hard_mult"]:
        checks["framing"] = "red"
        reasons.append(f"framing: room does not sit on the plate (scale {f['scale']:.3f}, shift {f['shift_err_px']:.1f} px, room MAE {f['room_mae_after']:.1f})")
    elif f_score > t["soft"]:
        checks["framing"] = "yellow"
        reasons.append(f"framing: room slightly off (scale {f['scale']:.3f}, shift {f['shift_err_px']:.1f} px, room MAE {f['room_mae_after']:.1f})")
    else:
        checks["framing"] = "green"
        reasons.append(f"framing: room matches plate (scale {f['scale']:.3f}, shift {f['shift_err_px']:.1f} px)")

    e = metrics["ends"]; t = thr["ends"]
    sev = "green"; msgs = []
    for key, label in (("start_mae", "first frame vs start anchor"),
                       ("end_mae", "last frame vs end anchor/pose B"),
                       ("seam_mae", "loop seam first vs last")):
        if key not in e:
            continue
        base = key.replace("_mae", "")
        soft = t.get(base + "_soft", 1e9); hard = t.get(base + "_hard", 1e9)
        v = e[key]
        if v > hard:
            sev = "red"; msgs.append(f"ends: {label} differs (MAE {v:.1f})")
        elif v > soft:
            sev = max(sev, "yellow", key=lambda x: {"green": 0, "yellow": 1, "red": 2}[x])
            msgs.append(f"ends: {label} slightly off (MAE {v:.1f})")
    checks["ends"] = sev
    reasons.extend(msgs or ["ends: first/last frames match anchor / seam"])

    s = metrics["snaps"]; t = thr["snaps"]
    maxdiff = max(s["diffs"]) if s["diffs"] else 0.0
    parts = [s["tail_share"] / t["tail_share"], s["tail_ratio"] / t["tail_ratio"]]
    if s["jerk_count"] > 0:
        parts.append(s["jerk_max_ratio"] / t["jerk_ratio"])
        parts.append(s["jerk_max_abs"] / t["jerk_abs"])
    if s["motion_total"] > t["motion_min"]:
        parts.append(maxdiff / t["maxdiff"])
    s_score = max(parts)
    msgs = []
    if s_score > t["soft"] * t["hard_mult"]:
        sev = "red"
        if s["jerk_count"] > 0 and (s["jerk_max_ratio"] / t["jerk_ratio"] > t["soft"] * t["hard_mult"]
                                    or s["jerk_max_abs"] / t["jerk_abs"] > t["soft"] * t["hard_mult"]):
            msgs.append(f"snaps: motion jump at frame(s) {[j['frame'] for j in s['jerks']]} (ratio {s['jerk_max_ratio']}, diff {s['jerk_max_abs']})")
        elif s["tail_share"] / t["tail_share"] > t["soft"] * t["hard_mult"] or s["tail_ratio"] / t["tail_ratio"] > t["soft"] * t["hard_mult"]:
            msgs.append(f"snaps: action squeezed into last frames (tail share {s['tail_share']:.2f}, ratio {s['tail_ratio']:.1f})")
        else:
            msgs.append(f"snaps: large motion jump (max frame diff {maxdiff:.2f}, motion {s['motion_total']:.2f})")
    elif s_score > t["soft"]:
        sev = "yellow"
        if s["jerk_count"] > 0:
            msgs.append(f"snaps: possible motion jump (ratio {s['jerk_max_ratio']}, diff {s['jerk_max_abs']})")
        elif s["tail_share"] > t["tail_share"] or s["tail_ratio"] > t["tail_ratio"]:
            msgs.append(f"snaps: action mostly at the end (tail share {s['tail_share']:.2f}, ratio {s['tail_ratio']:.1f})")
        else:
            msgs.append(f"snaps: motion peak is high for this animal (max frame diff {maxdiff:.2f}, motion {s['motion_total']:.2f})")
    else:
        sev = "green"
    checks["snaps"] = sev
    reasons.extend(msgs or ["snaps: motion curve smooth, no late squeeze"])
    if s["curve_jump"] > 3.2 and sev == "green":
        reasons.append(f"snaps: motion curve jump hint ({s['curve_jump']:.1f}x)")

    z = metrics["size"]; t = thr["size"]
    sev = "green"; msgs = []
    if z.get("size_ratio_pct") is not None:
        az = abs(z["size_ratio_pct"])
        if az > t["head_hard_pct"]:
            sev = "red"; msgs.append(f"size: head {z['head_width_px']} px vs canon {z['head_canon_px']} px ({z['size_ratio_pct']:+.1f}%, spec +/-5%, calibrated flag >{t['head_hard_pct']:.0f}%)")
        elif az > t["head_soft_pct"]:
            sev = "yellow"; msgs.append(f"size: head box far from canon ({z['size_ratio_pct']:+.1f}%)")
        else:
            msgs.append(f"size: head box within calibrated tolerance ({z['size_ratio_pct']:+.1f}%; spec +/-5%, noisy estimator)")
    else:
        msgs.append(f"size: head canon n/a for place {z.get('place')!r} / unreliable box")
    gb = max([v for v in (z.get("head_growth_pct"), z.get("area_growth_pct")) if v is not None] or [0.0])
    if gb > t["growth_hard_pct"]:
        sev = "red" if sev == "red" else "yellow"
        msgs.append(f"size: animal grows/shrinks inside the clip by {gb:.1f}% (spec hint +/-7%, calibrated >{t['growth_hard_pct']:.0f}%)")
    elif gb > t["growth_soft_pct"]:
        sev = max(sev, "yellow", key=lambda x: {"green": 0, "yellow": 1, "red": 2}[x])
        msgs.append(f"size: growth inside the clip {gb:.1f}% (calibrated hint >{t['growth_soft_pct']:.0f}%)")
    checks["size"] = sev
    reasons.extend(msgs or ["size: on canon"])

    ncheck = metrics["night"]; t = thr["night"]
    if ncheck.get("luma_delta") is not None:
        d = ncheck["luma_delta"]
        if d > t["luma_hard"]:
            checks["night"] = "red"; reasons.append(f"night: brighter than night plate by {d:.1f} luma")
        elif d > t["luma_soft"]:
            checks["night"] = "yellow"; reasons.append(f"night: slightly brighter than night plate by {d:.1f} luma")
        else:
            checks["night"] = "green"; reasons.append(f"night: brightness matches night plate ({d:+.1f})")
    else:
        checks["night"] = "green"

    t = thr["character"]
    if sim is None:
        checks["character"] = "green"
        reasons.append("character: local model/reference missing; skipped (not flagged)")
    else:
        if sim < t["sim_hard"]:
            checks["character"] = "red"
            reasons.append(f"character: head does not look like approved takes (similarity {sim:.2f})")
        elif sim < t["sim_soft"]:
            checks["character"] = "yellow"
            reasons.append(f"character: head weakly similar to approved takes ({sim:.2f})")
        else:
            checks["character"] = "green"
            reasons.append(f"character: matches approved takes ({sim:.2f})")

    x = metrics["extras"]; t = thr["extras"]
    xsev = "green"; xmsgs = []
    if x.get("object_area", 0) > t["object_area_hard"] or x.get("object_change", 0) > t["object_change_hard"]:
        xsev = "yellow"; xmsgs.append(f"hint: room/object change outside the animal (area {x.get('object_area')}, change {x.get('object_change')})")
    elif x.get("object_area", 0) > t["object_area_soft"] or x.get("object_change", 0) > t["object_change_soft"]:
        xsev = "yellow"; xmsgs.append(f"hint: possible new object / room change (area {x.get('object_area')}, change {x.get('object_change')})")
    if x.get("breath_hint"):
        xsev = "yellow"; xmsgs.append("hint: visible breath/steam-like bright pixels near the nose")
    if x.get("tag_text_hint"):
        xsev = "yellow"; xmsgs.append("hint: text-like contrast on the tag area (manual check)")
    checks["extras"] = xsev
    if xsev != "green":
        reasons.extend(xmsgs)
    order = {"red": 2, "yellow": 1, "green": 0}
    color = max([checks.get(k, "green") for k in
                 ("framing", "ends", "snaps", "size", "night", "character", "extras")],
                key=lambda v: order[v])
    return color, checks, reasons


def _font(size=14):
    win = os.environ.get("WINDIR", r"C:\Windows")
    try:
        return ImageFont.truetype(os.path.join(win, "Fonts", "arial.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def _make_sheet(take, path, metrics, color, reasons, sheet_path, picks):
    """One sheet: 5 animal frames 1:1, first/last at 2x, motion curve, reasons."""
    plate = metrics.get("_plate")
    # frames are decoded again here only if needed (cheap selected frames)
    frames = _decode_selected(path, picks, W, H)
    boxes = metrics["size"].get("boxes") or []
    # union animal box for a consistent 1:1 crop
    valid = [b for b in boxes if b]
    if valid:
        x0 = min(b["x"] for b in valid); y0 = min(b["y"] for b in valid)
        x1 = max(b["x"] + b["w"] for b in valid); y1 = max(b["y"] + b["h"] for b in valid)
    else:
        x0, y0, x1, y1 = 60, 700, 660, 1240
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cw = max(220, min(460, (x1 - x0) + 90))
    ch = max(180, min(420, (y1 - y0) + 70))
    lx = max(0, min(W - cw, cx - cw // 2)); ly = max(0, min(H - ch, cy - ch // 2))
    color_rgb = {"green": (30, 150, 70), "yellow": (200, 150, 0), "red": (200, 40, 40)}[color]
    pad = 12
    title_h = 58
    strip_h = ch + 28
    end_h = ch * 2 + 28
    curve_h = 150
    text_lines = []
    for r in reasons:
        text_lines.append(r)
    # wrap reasons to sheet width
    sheet_w = max(cw * 5 + 4 * 6 + 2 * pad, cw * 4 + 3 * pad, 900)
    f_title = _font(18); f_small = _font(13); f_med = _font(12)
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    wrapped = []
    for line in text_lines:
        words = line.split(); cur = ""
        for w in words:
            cand = (cur + " " + w).strip()
            if dummy.textbbox((0, 0), cand, font=f_small)[2] - dummy.textbbox((0, 0), cand, font=f_small)[0] <= sheet_w - 2 * pad:
                cur = cand
            else:
                if cur: wrapped.append(cur)
                cur = w
        if cur: wrapped.append(cur)
    text_h = max(60, len(wrapped) * 16 + 12)
    sheet_h = title_h + strip_h + end_h + curve_h + text_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (244, 244, 246))
    d = ImageDraw.Draw(sheet)
    d.rectangle([0, 0, sheet_w, title_h - 8], fill=color_rgb)
    d.text((pad, 8), f"{take} · {color.upper()} · place {metrics['size'].get('place')} · phase {metrics['phase']}",
           fill=(255, 255, 255), font=f_title)
    y = title_h
    d.text((pad, y), "5 frames of the animal, 1:1", fill=(20, 20, 20), font=f_small)
    y += 20
    for k, (idx, fr) in enumerate(frames[:5]):
        crop = Image.fromarray(fr[ly:ly + ch, lx:lx + cw])
        xpos = pad + k * (cw + 6)
        sheet.paste(crop, (xpos, y))
        d.text((xpos + 4, y + ch + 2), f"f{idx}", fill=(20, 20, 20), font=f_med)
    y += strip_h + 4
    d.text((pad, y), "first and last frame, 2x around the animal", fill=(20, 20, 20), font=f_small)
    y += 20
    for k, (label, fr) in enumerate((("first", frames[0][1]), ("last", frames[-1][1]))):
        crop = Image.fromarray(fr[ly:ly + ch, lx:lx + cw]).resize((cw * 2, ch * 2), Image.Resampling.LANCZOS)
        xpos = pad + k * (cw * 2 + 10)
        sheet.paste(crop, (xpos, y))
        d.text((xpos + 4, y + crop.height + 2), label + " 2x", fill=(20, 20, 20), font=f_med)
    y += end_h + 4
    # motion curve
    d.text((pad, y), f"motion curve: diff per frame (max {max(metrics['snaps']['diffs']):.1f}, tail share {metrics['snaps']['tail_share']:.2f})",
           fill=(20, 20, 20), font=f_small)
    y += 20
    diffs = metrics["snaps"]["diffs"]
    if diffs:
        dmax = max(diffs) or 1.0
        gw = sheet_w - 2 * pad - 20; gh = curve_h - 30
        pts = []
        for i, v in enumerate(diffs):
            px = pad + (i / max(1, len(diffs) - 1)) * gw
            py = y + gh - (v / dmax) * gh
            pts.append((px, py))
        if len(pts) > 1:
            d.line(pts, fill=(40, 90, 200), width=2)
        for j in metrics["snaps"].get("jerks", []):
            fi = j.get("frame", 0)
            if 0 <= fi < len(diffs):
                px = pad + (fi / max(1, len(diffs) - 1)) * gw
                py = y + gh - (diffs[fi] / dmax) * gh
                d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=(200, 40, 40), width=2)
    y += curve_h - 6
    for line in wrapped:
        d.text((pad, y), line, fill=(30, 30, 30), font=f_small)
        y += 16
    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    sheet.save(sheet_path, quality=90)


def _load_passport(animal):
    p = os.path.join(ROOT, "animals", animal, "animal.json")
    return json.load(open(p, encoding="utf8"))


def _library_index():
    lib_dir = os.path.join(ROOT, "prompts", "library")
    takes = {}
    entries = {}
    for animal_dir in sorted(glob.glob(os.path.join(lib_dir, "*"))):
        if not os.path.isdir(animal_dir):
            continue
        animal = os.path.basename(animal_dir)
        for f in sorted(glob.glob(os.path.join(animal_dir, "*.json"))):
            try:
                d = json.load(open(f, encoding="utf8"))
            except Exception:
                continue
            entries[(animal, d.get("id"))] = d
            for t in d.get("takes", []):
                stem = os.path.splitext(os.path.basename(t.get("file") or ""))[0]
                if stem:
                    takes[(animal, stem)] = (d, t)
    return entries, takes


def _meta_from_library(entry, take, pp):
    anchor = entry.get("anchor")
    rec = (pp.get("anchors") or {}).get(anchor) or {}
    phase = rec.get("phase") or "day"
    anchor_file = rec.get("file")
    start = entry.get("start") or anchor_file
    end = entry.get("end") or anchor_file
    kind = entry.get("type") or "idle"
    place = entry.get("place") or "cushion"
    pose_s = rec.get("pose") or "standing"
    pose_e = pose_s
    if kind == "transition":
        for k, r in (pp.get("anchors") or {}).items():
            if r.get("file") == end:
                pose_e = r.get("pose")
        for k, r in (pp.get("anchors") or {}).items():
            if r.get("file") == start:
                pose_s = r.get("pose")
    return {
        "id": entry.get("id"), "phase": phase, "place": place,
        "start": start, "end": end, "kind": kind,
        "poseStart": pose_s, "poseEnd": pose_e,
        "loop": pose_s == pose_e and kind != "transition",
        "family": entry.get("family"),
    }


def resolve_inputs(args, pp):
    entries, takes = _library_index()
    animal = args.animal
    jobs = []
    if args.run:
        folder = os.path.abspath(args.run)
        if not os.path.isdir(folder):
            raise SystemExit(f"run folder not found: {folder}")
        for fp in sorted(glob.glob(os.path.join(folder, "*.mp4"))):
            stem = os.path.splitext(os.path.basename(fp))[0]
            hit = takes.get((animal, stem))
            if hit:
                entry, take = hit
                meta = _meta_from_library(entry, take, pp)
            else:
                meta = {"id": stem, "phase": "day", "place": "cushion",
                        "start": None, "end": None, "kind": "idle",
                        "poseStart": "standing", "poseEnd": "standing",
                        "loop": True}
            meta.update({"take": stem, "file": fp})
            jobs.append(meta)
    else:
        for raw in [x.strip() for x in (args.ids or "").split(",") if x.strip()]:
            hit_take = takes.get((animal, raw))
            if hit_take:
                entry, take = hit_take
                fp = take.get("file")
                if fp and not os.path.isabs(fp):
                    fp = os.path.join(ROOT, fp)
                if fp and os.path.exists(fp):
                    meta = _meta_from_library(entry, take, pp)
                    meta.update({"take": raw, "file": fp})
                    jobs.append(meta)
                continue
            entry = entries.get((animal, raw))
            if entry:
                for take in entry.get("takes", []):
                    fp = take.get("file")
                    if fp and not os.path.isabs(fp):
                        fp = os.path.join(ROOT, fp)
                    if fp and os.path.exists(fp):
                        meta = _meta_from_library(entry, take, pp)
                        stem = os.path.splitext(os.path.basename(fp))[0]
                        meta.update({"take": stem, "file": fp})
                        jobs.append(meta)
                continue
            # allow path or take id with phase suffix
            base = raw
            for suf in ("__day", "__morning", "__evening", "__night", "__bedtime"):
                if base.endswith(suf):
                    base = base[:-len(suf)]
            hit = takes.get((animal, base))
            if hit:
                entry, take = hit
                fp = take.get("file")
                if fp and not os.path.isabs(fp):
                    fp = os.path.join(ROOT, fp)
                if fp and os.path.exists(fp):
                    meta = _meta_from_library(entry, take, pp)
                    meta.update({"take": base, "file": fp})
                    jobs.append(meta)
                    continue
            fp = raw if os.path.isabs(raw) else os.path.join(ROOT, raw)
            if os.path.exists(fp) and os.path.isfile(fp):
                stem = os.path.splitext(os.path.basename(fp))[0]
                meta = {"id": stem, "phase": "day", "place": "cushion",
                        "start": None, "end": None, "kind": "idle",
                        "poseStart": "standing", "poseEnd": "standing", "loop": True,
                        "take": stem, "file": fp}
                jobs.append(meta)
    return jobs


def _reference_similarity(all_metrics, jobs, thr_unused=None):
    """Placeholder for single-run similarity using cached approved references."""
    return None


def _ref_cache_path(animal):
    return os.path.join(ROOT, "build", "check_takes", f"ref_{animal}.json")


def build_reference(animal, pp, limit=None, workers=0):
    """Embeddings of approved library takes with existing raw files (cached)."""
    entries, takes = _library_index()
    ref = {}
    cache = _ref_cache_path(animal)
    if os.path.exists(cache):
        try:
            ref = json.load(open(cache, encoding="utf8"))
        except Exception:
            ref = {}
    todo = []
    for (a, stem), (entry, take) in sorted(takes.items()):
        if a != animal:
            continue
        if stem in ref:
            continue
        v = (take.get("verdict") or "").strip()
        if v not in ("годен", "с оговоркой"):
            continue
        fp = take.get("file")
        if not fp:
            continue
        fp = fp if os.path.isabs(fp) else os.path.join(ROOT, fp)
        if not os.path.exists(fp):
            continue
        meta = _meta_from_library(entry, take, pp)
        meta.update({"take": stem, "file": fp})
        todo.append((stem, meta))
    if limit and len(todo) > limit:
        step = max(1, len(todo) // limit)
        todo = todo[::step][:limit]
    for stem, meta in todo:
        try:
            m = compute_metrics(meta["file"], meta, pp)
            emb = m["character"].get("embedding")
            if emb is not None:
                ref[stem] = emb
        except Exception as exc:
            print(f"[ref] {stem}: {exc}", file=sys.stderr)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(ref, open(cache, "w", encoding="utf8"))
    return ref


def similarity_to_ref(emb, ref, exclude=None):
    if emb is None or not ref:
        return None
    vecs = []
    for k, v in ref.items():
        if exclude and k == exclude:
            continue
        e = np.asarray(v, np.float32)
        n = float(np.linalg.norm(e))
        if n > 1e-6:
            vecs.append(e / n)
    if not vecs:
        return None
    mean = np.mean(np.stack(vecs, 0), axis=0)
    mean /= (np.linalg.norm(mean) + 1e-8)
    e = np.asarray(emb, np.float32)
    e /= (np.linalg.norm(e) + 1e-8)
    sims = [float(e @ v) for v in vecs]
    return {"mean": float(e @ mean), "max": max(sims),
            "top5": float(np.mean(sorted(sims, reverse=True)[:5]))}


def run_check(args):
    pp = _load_passport(args.animal)
    thresholds = json.loads(json.dumps(DEFAULT_THRESHOLDS))
    if args.thresholds:
        override = json.load(open(args.thresholds, encoding="utf8"))
        for k, v in override.items():
            thresholds.setdefault(k, {}).update(v)
    jobs = resolve_inputs(args, pp)
    if not jobs:
        raise SystemExit("no raw takes found")
    ref = build_reference(args.animal, pp, limit=args.ref_limit)
    out_dir = os.path.abspath(args.out) if args.out else (
        os.path.abspath(args.run) if args.run else
        os.path.join(ROOT, "build", "check_takes", args.animal,
                     datetime.now().strftime("%Y%m%d_%H%M%S")))
    os.makedirs(out_dir, exist_ok=True)
    sheets_dir = os.path.join(out_dir, "checks")
    results = []
    for meta in jobs:
        try:
            metrics = compute_metrics(meta["file"], meta, pp)
            sim_data = similarity_to_ref(metrics["character"].get("embedding"), ref,
                                         exclude=meta["take"] if meta["take"] in ref else None)
            sim = sim_data["mean"] if sim_data else None
            metrics["character"]["similarity"] = sim_data
            color, checks, reasons = _verdict(metrics, thresholds, sim=sim)
            score = {"green": 0, "yellow": 1, "red": 2}[color]
            # severity secondary: number of non-green checks + metric strength
            nbad = sum(1 for v in checks.values() if v != "green")
            results.append({"take": meta["take"], "file": meta["file"],
                            "phase": meta["phase"], "place": meta["place"],
                            "color": color, "checks": checks, "reasons": reasons,
                            "score": score * 100 + nbad,
                            "metrics": metrics, "_meta": meta})
        except Exception as exc:
            results.append({"take": meta["take"], "file": meta["file"],
                            "phase": meta.get("phase"), "place": meta.get("place"),
                            "color": "red", "checks": {"error": "red"},
                            "reasons": [f"check failed: {exc}"], "score": 999,
                            "metrics": {}, "_meta": meta})
    results.sort(key=lambda r: (-r["score"], r["take"]))
    for rank, r in enumerate(results, 1):
        r["rank"] = rank
        r.pop("_meta", None)
        if not args.no_sheets:
            sp = os.path.join(sheets_dir, f"{rank:02d}_{r['take']}_sheet.jpg")
            try:
                metrics = r["metrics"]
                # decode picked frames for sheet inside maker
                small_n = metrics.get("frames") or 1
                picks = sorted(set([0, small_n // 4, small_n // 2, (3 * small_n) // 4, small_n - 1]))
                metrics_with_plate = metrics
                _make_sheet(r["take"], r["file"], metrics_with_plate, r["color"],
                            r["reasons"], sp, picks)
                r["sheet"] = os.path.relpath(sp, out_dir).replace("\\", "/")
            except Exception as exc:
                r["sheet_error"] = str(exc)
    summary = {"green": sum(1 for r in results if r["color"] == "green"),
               "yellow": sum(1 for r in results if r["color"] == "yellow"),
               "red": sum(1 for r in results if r["color"] == "red"),
               "total": len(results)}
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "animal": args.animal,
        "run": os.path.basename(out_dir),
        "model": "MobileNetV2-7 ONNX (ONNX Model Zoo, pool0 1280-d) via OpenCV DNN",
        "note": "Sorts work only; never accepts or rejects a take. Verdicts stay with Pavel.",
        "thresholds": thresholds,
        "summary": summary,
        "takes": results,
    }
    cpath = os.path.join(out_dir, "checks.json")
    json.dump(payload, open(cpath, "w", encoding="utf8"), ensure_ascii=False, indent=2)
    for r in results:
        print(f"{r['rank']:>3} {r['color']:<6} {r['take']}: " + "; ".join(r["reasons"][:4]))
    print(f"summary: {summary}; wrote {cpath}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids", default="")
    g.add_argument("--run", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--thresholds", default="")
    ap.add_argument("--ref-limit", type=int, default=40)
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args(argv)
    run_check(args)


if __name__ == "__main__":
    main()
