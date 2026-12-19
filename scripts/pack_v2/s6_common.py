"""Stage 6 build helpers: locomotion episodes into pack v2.2.

packs v2.1b + the 5 accepted A1 takes.  The 5 takes start and end on the day
sitting anchor, so they are built exactly like the other day episodes:

  * per-take registration against the day plate (static room, median body
    frame, robust isotropic scale+translation), identity when <= 0.5 px;
  * 5c feathered plate fill of the no-source warp band when a transform is
    applied, on the raw frames AND on the sitting canon;
  * bookend.mjs method: first/last 4 frames blend to the sitting canon;
  * one global per-channel level offset (gain 1.0, no spatial field) and the
    16-frame per-frame exposure match;
  * patch mode only if the stage-5 patch gate passes, otherwise full frame.

No files outside build/stage6 are touched here.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from functools import lru_cache

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paths as P
import s5_common as W          # patches C.raw_for/masks for the v2.1 stems
import e4b2_common as E
import rebuild_exact as R
import rebuild_join as J
import s6_spec as S6

C = E.C
_CFG = P.cfg()
_RENDER = _CFG["render"]
_T6 = _CFG["thresholds"]["a1"]
MASKS = str(P.work_root() / "stage6" / "masks")
TMP = str(P.work_root() / "stage6" / "tmp")
REG = str(P.work_root() / "stage6" / "registration.json")
RECTS = str(P.work_root() / "stage6" / "rects.json")
DONE = str(P.work_root() / "stage6" / "done.json")
os.makedirs(MASKS, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

FEATHER = int(_RENDER["feather"])
EDGE_FEATHER = int(_RENDER["edge_feather"])
EXPOSURE = R.EXPOSURE
WL = np.array([0.299, 0.587, 0.114], np.float32)

TAKE_META = {}
STEM_META = {}
for _eid, _take in S6.TAKES:
    TAKE_META[_take] = {
        "entry_id": _eid,
        "family": S6.family_of(_take),
        "frames": S6.frames_from_metrics(_take),
        "raw": S6.take_raw(_take),
    }
    for _suffix, _phase in S6.PHASES:
        _stem = _take + _suffix
        STEM_META[_stem] = {"take": _take, "phase": _phase,
                            "frames": TAKE_META[_take]["frames"],
                            "family": TAKE_META[_take]["family"]}
        C.CLIPS[_stem] = {"stem": _stem, "phase": _phase,
                          "frames": TAKE_META[_take]["frames"],
                          "poseStart": S6.POSE, "poseEnd": S6.POSE,
                          "family": TAKE_META[_take]["family"],
                          "in_manifest": True}
        W.MASK_KEY[_stem] = _take
        E.CENSUS[_stem] = {"stem": _stem, "patch_rect": "FULL",
                           "bbox_y0": "0", "patch_rect_source": "stage6"}

if os.path.exists(RECTS):
    _rects = json.load(open(RECTS, encoding="utf8"))
    for _stem, _meta in STEM_META.items():
        _rn = _rects.get(_meta["take"], "FULL")
        E.CENSUS[_stem]["patch_rect"] = _rn
        W.RECTS_MAP[_stem] = _rn


@lru_cache(maxsize=1)
def registry():
    if not os.path.exists(REG):
        return {}
    return json.load(open(REG, encoding="utf8"))


def transform(take):
    r = registry().get(take)
    if not r:
        return None
    return r.get("transform") if r.get("applied") == "measured" else None


_orig_raw_for = C.raw_for


def raw_for(stem):
    meta = STEM_META.get(stem)
    if meta is None:
        return _orig_raw_for(stem)
    take = meta["take"]
    p = TAKE_META[take]["raw"]
    if not os.path.exists(p):
        return None, None, "missing locomotion-a1 raw"
    return p, transform(take), "locomotion-a1 registered"


C.raw_for = raw_for


# ------------------------------------------------------------------ masks
def mask_path(take):
    return os.path.join(MASKS, C.safe(take) + ".bits")


def mask_take(take):
    bits = np.fromfile(mask_path(take), dtype=np.uint8)
    return np.unpackbits(bits)[: C.W * C.H].reshape(C.H, C.W).astype(bool)


_prev_load_union = C.load_union
_prev_load_static = C.load_static


def load_union(stem):
    meta = STEM_META.get(stem)
    if meta is not None:
        return mask_take(meta["take"])
    return _prev_load_union(stem)


def load_static(stem):
    if stem in STEM_META:
        return ~load_union(stem)
    return _prev_load_static(stem)


C.load_union = load_union
C.load_static = load_static


def prepared():
    return all(os.path.exists(mask_path(t)) for t in TAKE_META)


# --------------------------------------------------------------- edge fill
_ALPHA = {}


def feather_alpha(take):
    """1 inside the no-source band, linear 1 - i/9 over 8 px outside."""
    if take in _ALPHA:
        return _ALPHA[take]
    p = transform(take)
    a = None
    if p is not None:
        valid = C.warp_coords(np.array(p, np.float32))[4]
        inv = ~valid
        if inv.any():
            a = inv.astype(np.float32)
            prev = inv.copy()
            for i in range(1, EDGE_FEATHER + 1):
                cur = C.dilate(inv, i)
                a[cur & ~prev] = 1.0 - i / float(EDGE_FEATHER + 1)
                prev = cur
            a = a[..., None].astype(np.float32)
    _ALPHA[take] = a
    return a


def plate_fill(f, take, phase):
    a = feather_alpha(take)
    if a is None:
        return f
    pl = C.load_plate(phase)
    return (f.astype(np.float32) * (1.0 - a) + pl * a).astype(np.float32)


class FrameStream:
    """Aligned clip frames (warp + phase ratio + 5c feathered fill), closable."""

    def __init__(self, stem, phase=None):
        meta = STEM_META[stem]
        self.take = meta["take"]
        self.phase = phase or C.phase_of(stem)
        self.path = TAKE_META[self.take]["raw"]
        p = transform(self.take)
        self.coords = C.warp_coords(np.array(p, np.float32)) if p is not None else None
        self.ratio = (C.phase_ratio(self.phase)
                      if self.phase in ("morning", "evening") else None)
        self.fb = C.W * C.H * 3
        cmd = [C.FFMPEG, "-v", "error", "-i", self.path,
               "-vf", ("scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
                       "out_color_matrix=smpte170m,format=rgb24"),
               "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=self.fb)
        self.n = 0
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        chunk = self.proc.stdout.read(self.fb)
        if len(chunk) < self.fb:
            self.close()
            raise StopIteration
        frame = np.frombuffer(chunk, np.uint8).reshape(C.H, C.W, 3)
        if self.coords is not None:
            f, _valid = C.warp_frame(frame, self.coords)
            f = f.astype(np.float32)
        else:
            f = frame.astype(np.float32)
        if self.ratio is not None:
            f = f * self.ratio
        f = plate_fill(f, self.take, self.phase)
        self.n += 1
        return f, None

    def close(self):
        if self.closed:
            return
        self.closed = True
        for fn in (self.proc.kill, self.proc.stdout.close, self.proc.stderr.close):
            try:
                fn()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def frames6(stem, phase=None):
    return FrameStream(stem, phase)


# ------------------------------------------------------------------ canons
@lru_cache(maxsize=8)
def sitting_canon(phase, take):
    """The pack's bookend canon for the sitting pose (out/base-pack/b1/bookend),
    phase-graded like build_pack does.  base_day_sitting_S18_c2.png is the
    pre-bookend anchor and sits ~3 levels away from the raw; the pack canon is
    the frame the sitting idles actually use and matches the A1 raw first frame
    (MAE ~2.9 over the swept mask, ~2.4 on the dog box)."""
    img = W.B.canon_for(phase, S6.POSE)
    if img is None:
        raise RuntimeError(f"no sitting canon for phase {phase}")
    return plate_fill(img, take, phase)


# ------------------------------------------------------------ global offset
def fit_global6(stem, phase, n):
    pl = C.load_plate(phase)
    static = C.load_static(stem)
    room = static & ~C.dilate(~static, 24)
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    k = min(12, max(1, hi - lo))
    idxs = set(np.linspace(lo, hi - 1, k).round().astype(int).tolist())
    tmpd = tempfile.mkdtemp(prefix="s6g_", dir=TMP)
    try:
        trial = os.path.join(tmpd, "trial.mp4")
        proc = E.enc_start(trial + ".tmp.mp4", C.W, C.H)
        written = 0
        stop = max(idxs)
        for t, (f, _v) in enumerate(frames6(stem, phase)):
            if t in idxs:
                C.write_frame(proc, f)
                written += 1
            if t >= stop:
                break
        if written != len(idxs):
            raise RuntimeError(f"{stem}: trial wrote {written}/{len(idxs)}")
        E.enc_finish(proc, trial, trial + ".tmp.mp4")
        acc = np.zeros(3, np.float64)
        cnt = 0
        for f in C.decode_wh(trial, C.W, C.H, "bt709"):
            acc += (pl - f.astype(np.float32))[room].mean(axis=0)
            cnt += 1
        d = (acc / max(cnt, 1)).astype(np.float32)
        field = np.broadcast_to(d, (C.H, C.W, 3)).astype(np.float32).copy()
        return field, {"frames": cnt, "offset": [round(float(v), 3) for v in d],
                       "field_mean": [round(float(v), 3) for v in d],
                       "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                       "room_px": int(room.sum())}
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


# ------------------------------------------------------------------ builds
def build_fullframe(stem, out):
    phase = C.phase_of(stem)
    n = int(STEM_META[stem]["frames"])
    canon = sitting_canon(phase, STEM_META[stem]["take"])
    room = C.load_static(stem) & ~C.dilate(~C.load_static(stem), 24)
    field, fstats = fit_global6(stem, phase, n)
    col = []
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    J._write_frames(proc, frames6(stem, phase), phase, n,
                    canon_first=canon, canon_last=canon, field=field,
                    collect=col, collect_room=room)
    E.enc_finish(proc, out, out + ".tmp.mp4")
    g = R.gate_fullframe(stem, out, False, pre_seam=(col, col))
    return {"mode": "fullframe", "hardJoin": False, "frames": n,
            "reason": "sitting canon bookend + global level match",
            "ff_gate": g, "join_field": fstats,
            "align": {"max_abs": None}}


def _crop(f, rect):
    x0, y0, x1, y1 = rect
    return f[y0:y1, x0:x1]


def _offset_patch(stem, rect, n, tmpd):
    """Constant per-channel offset on the patch, fitted on the decoded trial."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    phase = C.phase_of(stem)
    pl = C.load_plate(phase)[y0:y1, x0:x1]
    static = C.load_static(stem)[y0:y1, x0:x1]
    union = C.load_union(stem)[y0:y1, x0:x1]
    room = static & ~C.dilate(union, 24)
    if room.sum() < 200:
        return None, {"room_px": int(room.sum())}, None
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    k = min(12, max(1, hi - lo))
    idxs = sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))
    trial = os.path.join(tmpd, "trial.mp4")
    proc = E.enc_start(trial + ".tmp.mp4", w, h)
    for t, (f, _v) in enumerate(frames6(stem, phase)):
        if t in idxs:
            C.write_frame(proc, _crop(f, rect))
        if t >= idxs[-1]:
            break
    E.enc_finish(proc, trial, trial + ".tmp.mp4")
    acc = np.zeros(3, np.float64)
    body = []
    cnt = 0
    for f in C.decode_wh(trial, w, h, "bt709"):
        ff = f.astype(np.float32)
        acc += (pl - ff)[room].mean(axis=0)
        body.append(ff[room].mean(axis=0))
        cnt += 1
    off = (acc / max(cnt, 1)).astype(np.float32)
    target = np.median(np.stack(body, 0), axis=0).astype(np.float32) + off
    return off, {"mode": "global_offset", "offset": [round(float(v), 3) for v in off],
                 "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                 "room_px": int(room.sum()), "frames": cnt,
                 "_target": target}, trial


def build_patch(stem, rect, out):
    phase = C.phase_of(stem)
    n = int(STEM_META[stem]["frames"])
    take = STEM_META[stem]["take"]
    canon = sitting_canon(phase, take)
    tmpd = tempfile.mkdtemp(prefix="s6p_", dir=TMP)
    try:
        off, stats, trial = _offset_patch(stem, rect, n, tmpd)
        if off is None:
            return None, None, stats
        target = stats.pop("_target")
        field = np.broadcast_to(off, (rect[3] - rect[1], rect[2] - rect[0], 3)) \
            .astype(np.float32).copy()
        col = []

        def crops():
            for t, (f, _v) in enumerate(frames6(stem, phase)):
                wgt = C.bookend_weight(t, n)
                if wgt > 0:
                    f = f * (1.0 - wgt) + canon * wgt
                yield _crop(f, rect), None

        R.encode_patch_frames(stem, rect, crops(), field, out, exposure=True,
                              exposure_target=target, n_eff=n, room_collect=col)
        g = R.gate_patch(stem, rect, out, trial, n_eff=n, pre_seam=col)
        return g["ok"], g, stats
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def rect_for(stem):
    rn = E.CENSUS[stem]["patch_rect"]
    if rn == "FULL":
        return None
    return E.RECTS[rn]


def build_one(stem):
    t0 = time.time()
    out = os.path.join(S6.PACK_22, "clips", stem + ".mp4")
    phase = C.phase_of(stem)
    rect = rect_for(stem)
    patch_reason = ""
    if rect is not None and phase != "morning":
        try:
            ok, g, stats = build_patch(stem, rect, out)
        except Exception as exc:
            ok, g, stats = False, {"reasons": [f"patch build error {exc!r}"]}, {}
        if ok:
            return stem, {"mode": "patch", "hardJoin": False, "gate": g,
                          "field": stats, "frames": int(STEM_META[stem]["frames"]),
                          "rect_name": E.CENSUS[stem]["patch_rect"],
                          "sec": round(time.time() - t0, 1)}
        patch_reason = "patch failed: " + ";".join(g.get("reasons") or [])
        try:
            os.remove(out)
        except OSError:
            pass
    elif phase == "morning":
        patch_reason = "morning is full-frame per the v2 rule"

    rec = build_fullframe(stem, out)
    if patch_reason:
        rec["reason"] = patch_reason
    rec["sec"] = round(time.time() - t0, 1)
    return stem, rec
