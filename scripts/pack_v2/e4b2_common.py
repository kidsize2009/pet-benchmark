"""E4b-raw v2 helpers (adapted): patch from raw, decoded-trial 3x3 field.

Only the algorithms used by the pack v2.2.3 builder are kept; the numeric code
is unchanged from out/exp/_work/e4b_raw_v2/e4b2_common.py.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np

import paths as P
import cf4_common as C

BASE_CFG = P.cfg()["paths"]["base"]
OUT = str(P.work_root() / "e4b_raw_v2")
WORK = OUT
FPS = C.FPS
W, H = C.W, C.H

RECTS = {k: tuple(v) for k, v in P.cfg()["rects"].items()}
ZONES = C.ZONES

CENSUS = {}
with open(P.repo_path(BASE_CFG["census_csv"]), encoding="utf8") as fh:
    for row in csv.DictReader(fh):
        CENSUS[row["stem"]] = row


def rect_of(stem, moved=False):
    rn = CENSUS[stem]["patch_rect"]
    if rn == "FULL":
        return None, "FULL"
    if moved and rn in ("R1", "R2"):
        return RECTS[rn + "n"], rn + "n"
    return RECTS[rn], rn


def alpha_dist(rect, feather):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inf = 1e6
    dl = xx if x0 > 0 else np.full((h, w), inf, np.float32)
    dr = (w - 1 - xx) if x1 < W else np.full((h, w), inf, np.float32)
    dt = yy if y0 > 0 else np.full((h, w), inf, np.float32)
    db = (h - 1 - yy) if y1 < H else np.full((h, w), inf, np.float32)
    dist = np.minimum(np.minimum(dl, dr), np.minimum(dt, db)).astype(np.float32)
    t = np.clip(dist / float(feather), 0.0, 1.0)
    a = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return a, dist


def enc_start(path, w, h, crf=20):
    cc = [C.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
          "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
          "-r", str(FPS), "-i", "-",
          "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
          "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
          "-x264-params", "chroma-qp-offset=-9:aq-mode=3",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
          "-color_range", "tv", "-movflags", "+faststart", "-an", path]
    return subprocess.Popen(cc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def enc_finish(proc, out_path, tmp_path):
    proc.stdin.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode {out_path}: {err[-500:]}")
    os.replace(tmp_path, out_path)


def grid3(cm, valid, w, h, clamp=16.0, sigma=8.0, rows=None, cols=None):
    rows = cm.shape[0] if rows is None else rows
    cols = cm.shape[1] if cols is None else cols
    cm = cm.copy(); valid = valid.copy()
    for _ in range(8):
        if valid.all():
            break
        for gy in range(rows):
            for gx in range(cols):
                if valid[gy, gx]:
                    continue
                acc = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = gy + dy, gx + dx
                        if 0 <= yy < rows and 0 <= xx < cols and valid[yy, xx]:
                            acc.append(cm[yy, xx])
                if acc:
                    cm[gy, gx] = np.mean(acc, axis=0); valid[gy, gx] = True
    if not valid.any():
        return np.zeros((h, w, 3), np.float32), np.zeros((rows, cols, 3), np.float32)
    if not valid.all():
        cm[~valid] = np.median(cm[valid], axis=0)
    cm = np.clip(cm, -clamp, clamp)
    u = np.clip((np.arange(w, dtype=np.float32) + 0.5) / w * cols - 0.5, 0, cols - 1)
    v = np.clip((np.arange(h, dtype=np.float32) + 0.5) / h * rows - 0.5, 0, rows - 1)
    x0 = np.minimum(np.floor(u).astype(int), cols - 2); y0 = np.minimum(np.floor(v).astype(int), rows - 2)
    fx = (u - x0)[None, :, None]; fy = (v - y0)[:, None, None]
    top = cm[y0][:, x0] * (1 - fx) + cm[y0][:, x0 + 1] * fx
    bot = cm[y0 + 1][:, x0] * (1 - fx) + cm[y0 + 1][:, x0 + 1] * fx
    f = (top * (1 - fy) + bot * fy).astype(np.float32)
    if sigma > 0:
        import colourfix2_common as C2
        f = C2.blur_f32(f, sigma)
    return f, cm


def estimate_field(stem, rect, trial_path, edge_k=0.0):
    """Fit plate - decoded_trial on static room, 3x3 per channel.
    edge_k > 0 gives pixels within 32 px of an interior edge weight 1+edge_k."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    plate = C.load_plate(C.phase_of(stem))[y0:y1, x0:x1]
    static = C.load_static(stem)[y0:y1, x0:x1]
    union = C.load_union(stem)[y0:y1, x0:x1]
    room = static & ~C.dilate(union, 24)
    _, dist = alpha_dist(rect, 32)
    wgt = np.ones((h, w), np.float32)
    if edge_k > 0:
        wgt = np.where(dist <= 32, 1.0 + float(edge_k), 1.0).astype(np.float32)
    n = C.frames_of(stem)
    idxs = set(np.linspace(C.BODY, n - C.BODY - 1, min(24, n - 2 * C.BODY)).round().astype(int).tolist())
    sums = np.zeros((3, 3, 3), np.float64); wsum = np.zeros((3, 3), np.float64)
    body_means = []
    t = 0
    for f in C.decode_wh(trial_path, w, h, "bt709"):
        if t in idxs:
            ff = f.astype(np.float32)
            body_means.append(ff[room].mean(axis=0))
            d = plate - ff
            m = room
            for gy in range(3):
                ys = slice(gy * h // 3, (gy + 1) * h // 3 if gy < 2 else h)
                for gx in range(3):
                    xs = slice(gx * w // 3, (gx + 1) * w // 3 if gx < 2 else w)
                    mm = np.zeros((h, w), bool); mm[ys, xs] = True; mm &= m
                    if mm.any():
                        ww = wgt[mm][:, None]
                        sums[gy, gx] += (d[mm] * ww).sum(axis=0)
                        wsum[gy, gx] += ww.sum()
        t += 1
        if t >= n:
            break
    cm = np.zeros((3, 3, 3), np.float32); valid = wsum >= 200
    for gy in range(3):
        for gx in range(3):
            if wsum[gy, gx] > 0:
                cm[gy, gx] = (sums[gy, gx] / wsum[gy, gx]).astype(np.float32)
    raw = cm.copy()
    f, cmc = grid3(cm, valid, w, h)
    body_room = (np.median(np.stack(body_means, 0), axis=0) if body_means
                 else np.array([np.nan, np.nan, np.nan], np.float32))
    return f.astype(np.float32), {"cell_weight": wsum.round(1).tolist(),
                                  "offsets_raw": np.round(raw, 3).tolist(),
                                  "offsets_clamped": np.round(cmc, 3).tolist(),
                                  "trial_body_room": [round(float(v), 3) for v in body_room]}
