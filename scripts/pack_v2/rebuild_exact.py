"""Exact-affine rebuild of the e4b_raw_v2 pack.

Rebuilds every unique clip from the raw generation with the exact pipeline
alignment (cf4_common.raw_aligned_frames / warp_frame, the path used for the
validated 10-clip build and the phone check), instead of the fast PIL affine
used for the first full pack.

* Resumable: per-clip output plus a done-list (rebuild_done.json). Finished
  clips are skipped on restart.
* Process pool, one clip per worker, all logical cores.
* Progress and ETA are appended to rebuild.log.
* Same gates as v2 over ALL frames: patch edge, loop, flicker, near-dog
  (in-patch ring/far contrast vs the once-encoded raw), ramp/ghost/fade.
* Fallback for a failing clip: patch -> full-frame R1 (self-canon for loops,
  place-aware canon or raw-end hardJoin otherwise) -> exclude (listed).
* The first/last-4-frame whole-frame exposure correction is applied to the
  full-frame R1 fallbacks too.

The patch crop is decoded and warped directly at the patch rectangle: the affine
is evaluated at the crop pixel coordinates, so the result is identical to the
full-frame warp cropped, only cheaper. The raw trial used for the field and for
the gate references is encoded from the same aligned crop.
"""
import os, sys, io, re, json, time, shutil, tempfile, subprocess, traceback, collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P
import e4b2_common as E
import canon as B
import ramp_gate as R
import resample as RS
C = E.C

_CFG = P.cfg()
_RENDER = _CFG["render"]
_THR = _CFG["thresholds"]["base"]
PACK = str(P.work_root() / "unused_pack")
CLIPS = os.path.join(PACK, "clips")
DONE = str(P.work_root() / "rebuild_done.json")
LOG = str(P.work_root() / "rebuild.log")
TMPROOT = str(P.work_root() / "rebuild")
FEATHER = int(_RENDER["feather"])
RAMP = int(_RENDER["bookend_frames"])  # canon/bookend blend length (unchanged)
EXPOSURE = int(_RENDER["exposure_frames"])  # whole-frame exposure match window
EXPOSURE_MAX_STEP = float(_THR["exposure_max_step"])

EDGE_MAX = float(_THR["edge_max"])
LOOP_MAX = float(_THR["loop_max"])
LOOP_WRAP_MAX = float(_THR["loop_wrap_max"])
FLICKER_SLACK = float(_THR["flicker_slack"])
NEAR_TARGET = float(_THR["near_target"])
NEAR_MAX = float(_THR["near_max"])

# The 17 clips excluded after the exact rebuild because the shared canon ramp
# failed the ghost gate. They are rebuilt with a relaxed patch rectangle
# (swept dog+shadow area + 24 px) and, if that fails, as raw full-frame clips
# with only the exposure ramp (no canon blend, hardJoin: true).
RESTORE = {
    "MK-H-05", "MK-H-05__evening", "MK-H-05__morning",
    "MK-H-09", "MK-H-09__evening", "MK-H-09__morning",
    "MK-R-04",
    "MK-S-16b", "MK-S-16c", "MK-S-16d",
    "MK-S-17b", "MK-S-17d",
    "MK-S-23", "MK-S-23__evening", "MK-S-23__morning",
    "MK-S-29__morning", "MK-S-32__morning",
    # borderline edge 0.800 / intrinsic body-level loop drift on the census rect
    "MK-V-05",
}

_PLATE = {}
_ZONES = None
_COUNT = {}


def raw_frame_count(stem):
    """Actual frame count of the raw generation. A few raws are a little shorter
    than the colourfix1 clip that declared the duration; using the real length
    avoids padding a loop with a stale last frame."""
    if stem in _COUNT:
        return _COUNT[stem]
    path, p, note = C.raw_for(stem)
    try:
        r = subprocess.run([C.FFMPEG, "-hide_banner", "-loglevel", "info", "-i", path,
                            "-an", "-vf", "showinfo", "-f", "null", "-"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ns = [int(x) for x in re.findall(r"\bn:\s*(\d+)\b", r.stderr.decode("utf8", "replace"))]
        cnt = (max(ns) + 1) if ns else C.frames_of(stem)
    except Exception:
        cnt = C.frames_of(stem)
    _COUNT[stem] = min(C.frames_of(stem), max(1, cnt))
    return _COUNT[stem]


def plate(phase):
    if phase not in _PLATE:
        _PLATE[phase] = C.load_plate(phase)
    return _PLATE[phase]


def zones():
    global _ZONES
    if _ZONES is None:
        _ZONES = C.zones()
    return _ZONES


def rect_for(stem):
    rn = E.CENSUS[stem]["patch_rect"]
    if rn == "FULL":
        return None, "FULL"
    by0 = int(float(E.CENSUS[stem]["bbox_y0"]))
    moved = rn in ("R1", "R2") and by0 >= 810
    return E.rect_of(stem, moved)


def swept_rect(stem):
    """Per-clip relaxed patch rectangle: the dog+shadow swept area + 24 px."""
    u = C.load_union(stem)
    ys, xs = np.nonzero(u)
    if len(xs) == 0:
        return None
    x0 = max(0, int(xs.min()) - 24); y0 = max(0, int(ys.min()) - 24)
    x1 = min(C.W, int(xs.max()) + 25); y1 = min(C.H, int(ys.max()) + 25)
    x0 -= x0 % 2; y0 -= y0 % 2
    x1 = min(C.W, x1 + (x1 % 2)); y1 = min(C.H, y1 + (y1 % 2))
    if x1 - x0 < 64 or y1 - y0 < 64:
        return None
    return (x0, y0, x1, y1)


def _step_series(luma):
    """Frame-mean steps. A 5-frame [.1 .2 .4 .2 .1] average suppresses the
    one-frame codec/encoder brightness spikes at the first/last GOP frames; the
    exposure step defect is 4 frames wide and survives it."""
    luma = np.asarray(luma, np.float32)
    k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], np.float32)
    sm = np.convolve(np.pad(luma, (2, 2), mode="edge"), k, mode="valid")
    return np.abs(np.diff(sm)), np.abs(np.diff(luma))


def _step_gate(diffs, raw_diffs):
    body = diffs[EXPOSURE:-EXPOSURE] if len(diffs) > 2 * EXPOSURE else diffs
    body_step = float(np.median(body)) if len(body) else 0.0
    head_step = float(diffs[:EXPOSURE - 1].max())
    tail_step = float(diffs[-(EXPOSURE - 1):].max())
    raw_head = float(raw_diffs[:EXPOSURE - 1].max())
    raw_tail = float(raw_diffs[-(EXPOSURE - 1):].max())
    thr = 2.0 * body_step + EXPOSURE_MAX_STEP
    return {"head": head_step, "tail": tail_step, "body": body_step,
            "raw_head": raw_head, "raw_tail": raw_tail, "thr": thr,
            "ok": head_step <= thr and tail_step <= thr}


def is_loop(stem):
    return C.CLIPS[stem].get("poseStart") == C.CLIPS[stem].get("poseEnd")


def clip_allowance(stem):
    """Per-clip gate allowance from config clip_allowances (global thresholds stay)."""
    allow = P.cfg().get("clip_allowances") or {}
    rec = allow.get(stem)
    if rec is None and not stem.endswith("__day"):
        rec = allow.get(stem + "__day")
    return dict(rec) if rec else {}


# ------------------------------------------------------------------ decoders
def decode_crop(path, rect, matrix="bt709"):
    """Decode a crop straight from ffmpeg (crop on the yuv frame, then range /
    matrix conversion). Pixel-identical to a full decode, cropped."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    fb = w * h * 3
    vf = (f"crop={w}:{h}:{x0}:{y0},"
          f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24")
    proc = subprocess.Popen([C.FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                             "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb)
    try:
        while True:
            chunk = proc.stdout.read(fb)
            if len(chunk) < fb:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf8", "replace")
        proc.stderr.close()
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"decode {path}: {err[-500:]}")


def crop_coords(p, rect):
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    u = p[0] * xx + p[1] * yy + p[2]
    v = p[3] * xx + p[4] * yy + p[5]
    valid = (u >= 0) & (v >= 0) & (u <= C.W - 1.001) & (v <= C.H - 1.001)
    uc = np.clip(u, 0, C.W - 1.001); vc = np.clip(v, 0, C.H - 1.001)
    ix = np.floor(uc).astype(np.int32); iy = np.floor(vc).astype(np.int32)
    tx = (uc - ix)[..., None]; ty = (vc - iy)[..., None]
    return ix, iy, tx, ty, valid


def raw_crop_frames(stem, rect, phase=None, path=None, p=None):
    """Exact pipeline alignment of the raw, warped at the crop rectangle.

    With an affine the source pixels for the output crop come from a shifted
    region of the full frame, so the full frame is decoded and only the crop
    pixels are warped (the expensive part). Without an affine the crop is
    decoded directly by ffmpeg.
    """
    if path is None:
        path, p, note = C.raw_for(stem)
        if path is None:
            raise RuntimeError(f"{stem}: no raw generation")
    ph = phase or C.phase_of(stem)
    ratio = C.phase_ratio(ph) if ph in ("morning", "evening") else None
    x0, y0, x1, y1 = rect
    ratio_c = ratio[y0:y1, x0:x1] if ratio is not None else None
    if p is not None:
        coords = crop_coords(p, rect)
        if RS.current_mode() == "lanczos":
            for frame in C.decode_rgb(path, "smpte170m"):
                f, valid = RS.warp_lanczos(frame, coords)
                if ratio_c is not None:
                    f = f * ratio_c
                yield f, valid
        else:
            _ix, _iy, _tx, _ty, _valid = coords
            _tx1 = np.asarray(1 - _tx, dtype=np.float64, order="C")
            _ty1 = np.asarray(1 - _ty, dtype=np.float64, order="C")
            for frame in C.decode_rgb(path, "smpte170m"):
                ix, iy, tx, ty, valid = coords
                a = frame[iy, ix]; b = frame[iy, ix + 1]
                c = frame[iy + 1, ix]; d = frame[iy + 1, ix + 1]
                f = np.multiply(a, _tx1)
                f *= _ty1
                tt = np.multiply(b, tx)
                tt *= _ty1
                f += tt
                tt = np.multiply(c, _tx1)
                tt *= ty
                f += tt
                tt = np.multiply(d, tx)
                tt *= ty
                f += tt
                if ratio_c is not None:
                    f = f * ratio_c
                yield f, valid
    else:
        for frame in decode_crop(path, rect, "smpte170m"):
            f = frame.astype(np.float32)
            if ratio_c is not None:
                f = f * ratio_c
            yield f, None


def first_aligned_frame(stem, phase):
    """Exact first aligned frame (used for the loop self-canon)."""
    path, p, note = C.raw_for(stem)
    if path is None:
        return None
    cmd = [C.FFMPEG, "-v", "error", "-i", path,
           "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:out_color_matrix=smpte170m,format=rgb24",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    fb = C.W * C.H * 3
    if len(out.stdout) < fb:
        return None
    raw = np.frombuffer(out.stdout[:fb], np.uint8).reshape(C.H, C.W, 3)
    ph = phase
    if p is not None:
        f, valid = C.warp_frame(raw, C.warp_coords(p))
        if phase in ("morning", "evening"):
            f = f * C.phase_ratio(phase)
        f[~valid] = plate(phase)[~valid]
    else:
        f = raw.astype(np.float32)
        if phase in ("morning", "evening"):
            f = f * C.phase_ratio(phase)
    return f


# --------------------------------------------------------------- patch encode
def encode_patch_frames(stem, rect, frames, field, out_path, exposure=False, exposure_target=None,
                        n_eff=None, room_collect=None, tail_shift=None):
    """Encode a patch crop. exposure_target is the per-channel static-room level
    of the clip body (measured on the same raw+field stream). The whole frame is
    offset per frame over the first/last EXPOSURE frames so the room level equals
    the body level; because each end frame is measured individually the output
    level is continuous (no 4-frame step), while a raw end block is mirrored by
    the correction instead of producing a pop."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    n = n_eff or C.frames_of(stem)
    ph = C.phase_of(stem)
    pl = plate(ph)
    pl_r = pl[y0:y1, x0:x1]
    static = C.load_static(stem); union = C.load_union(stem)
    room_c = (static & ~C.dilate(union, 24))[y0:y1, x0:x1]
    tmp = out_path + ".tmp.mp4"
    proc = E.enc_start(tmp, w, h)
    t = 0; last = None
    for f, valid in frames:
        crop = f.astype(np.float32, copy=False)
        if field is not None:
            crop = crop + field
        if valid is not None:
            crop[~valid] = pl_r[~valid]
        if exposure and exposure_target is not None and (t < EXPOSURE or t >= n - EXPOSURE):
            if room_c.sum() >= 200:
                m = crop[room_c].mean(axis=0)
                off = np.clip(np.asarray(exposure_target, np.float32) - m, -8.0, 8.0)
                crop = crop + off[None, None, :]
        if tail_shift is not None and t >= n - EXPOSURE:
            w = (t - (n - EXPOSURE) + 1) / float(EXPOSURE)
            crop = crop + (np.asarray(tail_shift, np.float32) * w)[None, None, :]
        if room_collect is not None and room_c.sum() >= 200:
            room_collect.append(crop[room_c].mean(axis=0))
        C.write_frame(proc, crop)
        last = crop
        t += 1
        if t >= n:
            break
    while t < n and last is not None:
        C.write_frame(proc, last); t += 1
    if t != n:
        raise RuntimeError(f"{stem}: {t} != {n}")
    E.enc_finish(proc, out_path, tmp)
    return t


# ------------------------------------------------------------------- R1 (full)
def build_r1(stem, out, force_hard=False, n_eff=None, tail_shift=None, room_collect=None):
    """Full-frame R1 with the same ramp policy as v2, plus a whole-frame
    exposure match over the first/last EXPOSURE frames. The body room level is
    measured from the buffered first body frames, so the correction targets the
    clip's own body (not the plate) and is per-frame: the room level is
    continuous at both ends instead of stepping after frame 4.
    force_hard skips every canon and keeps the raw ends (hard cut)."""
    phase = C.phase_of(stem); n = n_eff or C.frames_of(stem)
    pose_s = C.CLIPS[stem].get("poseStart"); pose_e = C.CLIPS[stem].get("poseEnd")
    loop = is_loop(stem)
    hard = False
    a_s = a_e = None
    if force_hard:
        hard = True
    elif loop:
        a_s = a_e = first_aligned_frame(stem, phase)
        hard = a_s is None
    else:
        if pose_s in B.CUSHION_POSES:
            a_s = B.canon_for(phase, pose_s)
        if pose_e in B.CUSHION_POSES:
            a_e = B.canon_for(phase, pose_e)
        hard = (a_s is None) or (a_e is None)
    pl = plate(phase)
    static = C.load_static(stem); union = ~static
    room = static & ~C.dilate(union, 24)
    tmp = out + ".tmp.mp4"
    proc = E.enc_start(tmp, C.W, C.H)
    t = 0; last = None
    target = None
    buf = []

    def apply_exposure(f):
        if target is None or room.sum() < 500:
            return f
        m = f[room].mean(axis=0)
        off = np.clip(target - m, -8.0, 8.0)
        return f + off[None, None, :]

    gen = C.raw_aligned_frames(stem, phase)
    try:
        for f, valid in gen:
            if valid is not None:
                f[~valid] = pl[~valid]
            w = C.bookend_weight(t, n)
            if w > 0:
                tgt_img = a_s if t < C.RAMP else a_e
                if tgt_img is not None:
                    f = f * (1.0 - w) + tgt_img * w
            if t < EXPOSURE:
                buf.append(f.copy())
                last = buf[-1]
                if t == EXPOSURE - 1:
                    bm = np.stack([b[room].mean(axis=0) for b in buf[EXPOSURE // 2:]], 0)
                    target = np.median(bm, axis=0)
                    for b in buf:
                        bb = apply_exposure(b)
                        if room_collect is not None and room.sum() >= 500:
                            room_collect.append(bb[room].mean(axis=0))
                        C.write_frame(proc, bb)
                    buf = []
            elif t >= n - EXPOSURE:
                f = apply_exposure(f)
                if tail_shift is not None:
                    w = (t - (n - EXPOSURE) + 1) / float(EXPOSURE)
                    f = f + np.asarray(tail_shift, np.float32)[None, None, :] * w
                if room_collect is not None and room.sum() >= 500:
                    room_collect.append(f[room].mean(axis=0))
                C.write_frame(proc, f)
                last = f
            else:
                if room_collect is not None and room.sum() >= 500:
                    room_collect.append(f[room].mean(axis=0))
                C.write_frame(proc, f)
                last = f
            t += 1
            if t >= n:
                break
    finally:
        try:
            gen.close()
        except Exception:
            pass
    if buf and last is not None:
        if target is None and room.sum() >= 500:
            bm = np.stack([b[room].mean(axis=0) for b in buf[max(0, len(buf) // 2):]], 0)
            target = np.median(bm, axis=0)
        for b in buf:
            bb = apply_exposure(b)
            if room_collect is not None and room.sum() >= 500:
                room_collect.append(bb[room].mean(axis=0))
            C.write_frame(proc, bb)
            last = b
    while t < n and last is not None:
        C.write_frame(proc, last); t += 1
    if t != n:
        raise RuntimeError(f"{stem}: {t} != {n}")
    E.enc_finish(proc, out, tmp)
    return bool(hard)


# ------------------------------------------------------------------ gate patch
def gate_patch(stem, rect, cand_path, trial_path, n_eff=None, pre_seam=None):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    n = n_eff or C.frames_of(stem); phase = C.phase_of(stem)
    pl = plate(phase); pl_r = pl[y0:y1, x0:x1]
    static = C.load_static(stem); union = C.load_union(stem)
    room = static & ~C.dilate(union, 24)
    room_c = room[y0:y1, x0:x1]
    zm = zones()
    zmasks = {z: (room & zm[z])[y0:y1, x0:x1] for z in E.ZONES}
    zmasks = {z: m for z, m in zmasks.items() if m.sum() >= 1500}
    alpha, dist = E.alpha_dist(rect, FEATHER)
    a3 = alpha[..., None]
    ring = (dist >= FEATHER) & (dist < FEATHER + 4) & room_c
    inr = np.zeros((C.H, C.W), bool); inr[y0:y1, x0:x1] = True
    ringB = ((C.dilate(union, 16) & ~union) | (C.dilate(union, 48) & ~C.dilate(union, 16))) & inr & static
    farB = (static & ~C.dilate(union, 96)) & inr
    ringB_c = ringB[y0:y1, x0:x1]; farB_c = farB[y0:y1, x0:x1]

    def crop_series(path, need_comp):
        edge = np.zeros(3, np.float64); cnt = 0
        zs = {z: np.zeros((n, 3), np.float32) for z in zmasks}
        ringm = []; farm = []
        seam = []
        firstc = lastc = None
        head = []; tail = collections.deque(maxlen=10)
        t = 0
        for pf in C.decode_wh(path, w, h, "bt709"):
            pf = pf.astype(np.float32)
            if ring.any():
                edge += (pf - pl_r)[ring].mean(axis=0); cnt += 1
            if ringB_c.any():
                ringm.append(pf[ringB_c].mean(axis=0))
            if farB_c.any():
                farm.append(pf[farB_c].mean(axis=0))
            if need_comp:
                comp = pl_r * (1.0 - a3) + pf * a3
                if room_c.any():
                    seam.append(comp[room_c].mean(axis=0))
                for z, m in zmasks.items():
                    zs[z][t] = comp[m].mean(axis=0)
                if firstc is None:
                    firstc = comp.copy()
                lastc = comp
                if t < 10 or t >= n - 10:
                    full = pl.copy(); full[y0:y1, x0:x1] = comp
                    if t < 10:
                        head.append(full)
                    else:
                        tail.append(full)
            else:
                for z, m in zmasks.items():
                    zs[z][t] = pf[m].mean(axis=0)
            t += 1
            if t >= n:
                break
        return {"edge": edge / max(1, cnt), "zone": zs, "ring": ringm, "far": farm,
                "first": firstc, "last": lastc, "head": head, "tail": list(tail),
                "seam": seam, "frames": t}

    cand = crop_series(cand_path, True)
    raw = crop_series(trial_path, False)
    edge_signed = float(np.abs(cand["edge"]).max())
    flick = [float(cand["zone"][z].std(axis=0).max()) for z in zmasks if cand["zone"][z].any()]
    rflick = [float(raw["zone"][z].std(axis=0).max()) for z in zmasks if raw["zone"][z].any()]
    flicker = float(np.percentile(flick, 95)) if flick else 0.0
    raw_flicker = float(np.percentile(rflick, 95)) if rflick else 0.0
    ring_med = np.median(np.stack(cand["ring"], 0), axis=0) if cand["ring"] else np.zeros(3)
    far_med = np.median(np.stack(cand["far"], 0), axis=0) if cand["far"] else np.zeros(3)
    rring_med = np.median(np.stack(raw["ring"], 0), axis=0) if raw["ring"] else np.zeros(3)
    rfar_med = np.median(np.stack(raw["far"], 0), axis=0) if raw["far"] else np.zeros(3)
    blotch = float(np.abs((ring_med - far_med) - (rring_med - rfar_med)).max())
    loop = None; loop_delta = None; wrap = None; wrap_dec = None
    if is_loop(stem) and cand["first"] is not None and room_c.sum() > 0:
        src = pre_seam if pre_seam else cand["seam"]
        a = src[:EXPOSURE] if len(src) >= EXPOSURE else src
        b = src[-EXPOSURE:] if len(src) >= EXPOSURE else src
        a = np.mean(np.stack(a, 0), axis=0); b = np.mean(np.stack(b, 0), axis=0)
        loop = float(np.abs(b - a).max()); loop_delta = (a - b).astype(np.float32)
        wrap = loop
        ds = cand["seam"]
        da = np.mean(np.stack(ds[:EXPOSURE], 0), axis=0)
        db = np.mean(np.stack(ds[-EXPOSURE:], 0), axis=0)
        wrap_dec = float(np.abs(db - da).max())
    ramp = R.analyse_frames(cand["head"], cand["tail"], pl, union, phase) if cand["head"] and cand["tail"] else None

    series = np.stack(cand["seam"], 0) if cand["seam"] else None
    head_step = tail_step = body_step = None
    step_ok = True; raw_head = raw_tail = None; step_thr = None
    if series is not None and len(series) >= EXPOSURE + 2:
        luma_s = series @ np.array([0.299, 0.587, 0.114], np.float32)
        diffs, raw_diffs = _step_series(luma_s)
        sm = _step_gate(diffs, raw_diffs)
        head_step, tail_step, body_step = sm["head"], sm["tail"], sm["body"]
        raw_head, raw_tail, step_thr = sm["raw_head"], sm["raw_tail"], sm["thr"]
        step_ok = sm["ok"]

    reasons = []
    allowance = clip_allowance(stem)
    edge_max = float(allowance.get("edge_max", EDGE_MAX))
    near_max = float(allowance.get("near_max", NEAR_MAX))
    if edge_signed > edge_max:
        reasons.append(f"edge {edge_signed:.2f}>{edge_max}")
    if loop is not None and loop > LOOP_MAX:
        reasons.append(f"loop {loop:.2f}>{LOOP_MAX}")
    if is_loop(stem) and wrap is not None and wrap > LOOP_WRAP_MAX:
        reasons.append(f"wrap {wrap:.2f}>{LOOP_WRAP_MAX}")
    if not step_ok:
        reasons.append(f"rampstep {max(head_step or 0, tail_step or 0):.2f}>"
                       f"{(step_thr if step_thr is not None else 0):.2f}")
    if flicker > raw_flicker + FLICKER_SLACK:
        reasons.append(f"flicker {flicker:.2f}>{raw_flicker + FLICKER_SLACK:.2f}")
    if blotch > near_max:
        reasons.append(f"near {blotch:.2f}>{near_max}")
    ramp_fail = []
    if ramp and ramp.get("fail"):
        for token in ramp["fail"].split(";"):
            if token.startswith(("fade", "dark")):
                continue  # patch clips keep their own dog at both ends; no canon blend
            ramp_fail.append(token)
            reasons.append("ramp " + token)
    return {
        "edge_signed": round(edge_signed, 3),
        "near_blotch": round(blotch, 3),
        "near_target_ok": blotch <= NEAR_TARGET,
        "loop": None if loop is None else round(loop, 3),
        "loop_delta": None if loop_delta is None else [round(float(v), 3) for v in loop_delta],
        "loop_wrap": None if wrap is None else round(wrap, 3),
        "loop_wrap_decoded": None if wrap_dec is None else round(wrap_dec, 3),
        "ramp_head_step": None if head_step is None else round(head_step, 3),
        "ramp_tail_step": None if tail_step is None else round(tail_step, 3),
        "ramp_body_step": None if body_step is None else round(body_step, 3),
        "ramp_head_step_raw": None if raw_head is None else round(raw_head, 3),
        "ramp_tail_step_raw": None if raw_tail is None else round(raw_tail, 3),
        "ramp_step_thr": None if step_thr is None else round(step_thr, 3),
        "ramp_step_ok": bool(step_ok),
        "flicker": round(flicker, 3), "raw_flicker": round(raw_flicker, 3),
        "flicker_ok_strict": flicker <= raw_flicker + 0.02,
        "ramp_min_area": None if not ramp else ramp.get("min_area_ratio"),
        "ramp_ghost": None if not ramp else ramp.get("max_ghost"),
        "ramp_ghost_thresh": None if not ramp else ramp.get("ghost_thresh"),
        "ramp_dark": None if not ramp else ramp.get("dark_ratio"),
        "ramp_fail": ramp_fail,
        "frames": n, "rect": list(rect), "rn": E.CENSUS[stem]["patch_rect"],
        "allowance": (allowance or None),
        "edge_max_used": edge_max, "near_max_used": near_max,
        "ok": not reasons, "reasons": reasons,
    }


# -------------------------------------------------------------- gate fullframe
def gate_fullframe(stem, path, hard, pre_seam=None):
    phase = C.phase_of(stem)
    pl = plate(phase)
    static = C.load_static(stem); union = ~static
    room = static & ~C.dilate(union, 24)
    K = EXPOSURE + 1
    head, tail = R.endpoints(path, C.W, C.H, "bt709", K)
    loop = None; loop_delta = None; wrap = None; wrap_dec = None
    if is_loop(stem) and head and tail and room.sum() > 0:
        ds = np.stack([f[room].mean(axis=0) for f in head], 0)
        dt = np.stack([f[room].mean(axis=0) for f in tail], 0)
        src_h, src_t = (pre_seam[0], pre_seam[1]) if pre_seam else (ds, dt)
        a = np.mean(np.stack(src_h[:EXPOSURE], 0), axis=0)
        b = np.mean(np.stack(src_t[-EXPOSURE:], 0), axis=0)
        loop = float(np.abs(b - a).max()); loop_delta = (a - b).astype(np.float32)
        wrap = loop
        wrap_dec = float(np.abs(np.mean(dt[-EXPOSURE:], 0) - np.mean(ds[:EXPOSURE], 0)).max())
    ramp = R.analyse_frames(head, tail, pl, union, phase) if head and tail else None
    head_step = tail_step = body_step = None
    raw_head = raw_tail = step_thr = None
    step_ok = True
    if head and tail and room.sum() >= 500:
        hs = np.stack([f[room].mean(axis=0) for f in head], 0)
        ts = np.stack([f[room].mean(axis=0) for f in tail], 0)
        wl = np.array([0.299, 0.587, 0.114], np.float32)
        hd, hrd = _step_series(hs @ wl)
        td, trd = _step_series(ts @ wl)
        body_d = np.concatenate([hd[RAMP:], td[:-RAMP]]) if len(hd) > RAMP and len(td) > RAMP else np.concatenate([hd, td])
        body_step = float(np.median(body_d)) if len(body_d) else 0.0
        head_step = float(hd[:EXPOSURE - 1].max()) if len(hd) >= EXPOSURE - 1 else float(hd.max())
        tail_step = float(td[-(EXPOSURE - 1):].max()) if len(td) >= EXPOSURE - 1 else float(td.max())
        raw_head = float(hrd[:EXPOSURE - 1].max())
        raw_tail = float(trd[-(EXPOSURE - 1):].max())
        step_thr = 2.0 * body_step + EXPOSURE_MAX_STEP
        step_ok = head_step <= step_thr and tail_step <= step_thr
    reasons = []
    # A hard join is a cut: the engine enters/leaves the clip instead of looping
    # or ramp-blending it, so loop wrap and the blend ghost/fade/dark tests do
    # not apply. Only the exposure-ramp continuity is enforced (plus it is
    # recorded for transparency).
    if not hard:
        if loop is not None and loop > LOOP_MAX:
            reasons.append(f"loop {loop:.2f}>{LOOP_MAX}")
        if is_loop(stem) and wrap is not None and wrap > LOOP_WRAP_MAX:
            reasons.append(f"wrap {wrap:.2f}>{LOOP_WRAP_MAX}")
    if not step_ok:
        reasons.append(f"rampstep {max(head_step or 0, tail_step or 0):.2f}>"
                       f"{(step_thr if step_thr is not None else 0):.2f}")
    # fade / dark are only meaningful when the ends blend to a different canon.
    # A self-canon loop or a raw-end hard join keeps the clip's own dog, so its
    # endpoint area/darkness follows the dog's own motion, not a blend defect.
    canon_blend = (not hard) and not is_loop(stem)
    if ramp and ramp.get("fail") and not hard:
        for token in ramp["fail"].split(";"):
            if token.startswith(("fade", "dark")) and not canon_blend:
                continue
            reasons.append("ramp " + token)
    return {
        "loop": None if loop is None else round(loop, 3),
        "loop_delta": None if loop_delta is None else [round(float(v), 3) for v in loop_delta],
        "loop_wrap": None if wrap is None else round(wrap, 3),
        "loop_wrap_decoded": None if wrap_dec is None else round(wrap_dec, 3),
        "ramp_head_step": None if head_step is None else round(head_step, 3),
        "ramp_tail_step": None if tail_step is None else round(tail_step, 3),
        "ramp_body_step": None if body_step is None else round(body_step, 3),
        "ramp_head_step_raw": None if raw_head is None else round(raw_head, 3),
        "ramp_tail_step_raw": None if raw_tail is None else round(raw_tail, 3),
        "ramp_step_thr": None if step_thr is None else round(step_thr, 3),
        "ramp_step_ok": bool(step_ok),
        "ramp_min_area": None if not ramp else ramp.get("min_area_ratio"),
        "ramp_ghost": None if not ramp else ramp.get("max_ghost"),
        "ramp_ghost_thresh": None if not ramp else ramp.get("ghost_thresh"),
        "ramp_dark": None if not ramp else ramp.get("dark_ratio"),
        "frames": (len(head) + len(tail)) if ramp else 0,
        "ok": not reasons, "reasons": reasons,
    }


# -------------------------------------------------------------------- one clip
def r1_fallback(stem, out, n_eff=None, force_hard=False):
    """Full-frame R1. If a non-loop canon ramp fails the ramp gate, rebuild with
    the raw ends kept (place-aware canon or raw-end hardJoin) and re-gate."""
    pre = []
    hard = build_r1(stem, out, force_hard=force_hard, n_eff=n_eff, room_collect=pre)
    g = gate_fullframe(stem, out, hard, pre_seam=(pre, pre))
    if force_hard:
        return hard, g
    if not g["ok"] and not is_loop(stem) and not hard:
        pre2 = []
        hard2 = build_r1(stem, out, force_hard=True, n_eff=n_eff, room_collect=pre2)
        g2 = gate_fullframe(stem, out, hard2, pre_seam=(pre2, pre2))
        if g2["ok"]:
            g2["canon_retry"] = g["reasons"]
            return True, g2
        return True, g2
    return hard, g


def _try_patch(stem, rect, tmpd, tag, n_eff):
    """Build one patch candidate at rect and gate it. Returns (ok, gate, stats)."""
    x0, y0, x1, y1 = rect
    trial = os.path.join(tmpd, f"trial_{tag}.mp4")
    cand = os.path.join(tmpd, f"cand_{tag}.mp4")
    raw_room = []
    g1 = raw_crop_frames(stem, rect)
    try:
        encode_patch_frames(stem, rect, g1, None, trial, n_eff=n_eff, room_collect=raw_room)
    finally:
        try: g1.close()
        except Exception: pass
    fld, stats = E.estimate_field(stem, rect, trial, edge_k=4.0)
    pl = plate(C.phase_of(stem))
    room_c = (C.load_static(stem) & ~C.dilate(C.load_union(stem), 24))[y0:y1, x0:x1]
    # Target the *pre-encode* body level of the raw+field stream, so body frames
    # get a zero offset and only the generation's deviating end frames move.
    if raw_room and room_c.sum() >= 200:
        body = np.stack(raw_room, 0)
        body = body[EXPOSURE:-EXPOSURE] if len(body) > 2 * EXPOSURE else body
        target = (np.median(body, axis=0).astype(np.float32)
                  + fld[room_c].mean(axis=0).astype(np.float32))
    else:
        target = pl[y0:y1, x0:x1].mean(axis=(0, 1))
    g2 = raw_crop_frames(stem, rect)
    cand_room = []
    try:
        encode_patch_frames(stem, rect, g2, fld, cand, exposure=True,
                            exposure_target=target, n_eff=n_eff, room_collect=cand_room)
    finally:
        try: g2.close()
        except Exception: pass
    g = gate_patch(stem, rect, cand, trial, n_eff=n_eff, pre_seam=cand_room)
    return g["ok"], g, stats, target, cand


def _attempt(stem, tmpd, t0):
    out = os.path.join(CLIPS, stem + ".mp4")
    phase = C.phase_of(stem)
    n_eff = raw_frame_count(stem)
    restored = stem in RESTORE

    rects = []
    rn_main = None
    if restored:
        r = swept_rect(stem)
        if r is not None:
            rects.append((r, "swept"))
    else:
        rect, rn_main = rect_for(stem)
        if rect is not None:
            rects.append((rect, rn_main))

    # patch attempts (restored clips are attempted even in the morning phase)
    patch_reasons = []
    if rects and (restored or phase != "morning"):
        for i, (rect, tag) in enumerate(rects):
            ok, g, stats, target, cand = _try_patch(stem, rect, tmpd, f"{i}_{tag}", n_eff)
            if ok:
                os.replace(cand, out)
                return stem, {"mode": "patch", "hardJoin": not is_loop(stem),
                              "gate": g, "field": stats, "frames": n_eff,
                              "rect_name": tag,
                              "sec": round(time.time() - t0, 1)}
            patch_reasons.append(f"{tag}: " + ";".join(g["reasons"]))
            try: os.remove(cand)
            except OSError: pass

    if not restored and rects and phase == "morning":
        # v2 morning pre-check: the morning plate window does not match.
        hard, g = r1_fallback(stem, out, n_eff)
        rec = {"mode": "fullframe", "hardJoin": hard,
               "reason": "morning plate window mismatch (v2 pre-check)",
               "ff_gate": g, "frames": n_eff, "sec": round(time.time() - t0, 1)}
        if not g["ok"]:
            rec["mode"] = "excluded"; rec["exclude_reasons"] = g["reasons"]
            try: os.remove(out)
            except OSError: pass
        return stem, rec

    if not rects:
        hard, g = r1_fallback(stem, out, n_eff)
        rec = {"mode": "fullframe", "hardJoin": hard, "reason": "census FULL",
               "ff_gate": g, "frames": n_eff, "sec": round(time.time() - t0, 1)}
        if not g["ok"]:
            rec["mode"] = "excluded"; rec["exclude_reasons"] = g["reasons"]
            try: os.remove(out)
            except OSError: pass
        return stem, rec

    # full-frame fallback; the restored clips keep the raw ends (no canon blend)
    hard, g = r1_fallback(stem, out, n_eff, force_hard=restored)
    rec = {"mode": "fullframe", "hardJoin": hard,
           "reason": ("patch: " + " | ".join(patch_reasons)) if patch_reasons else "patch failed",
           "gate": None, "ff_gate": g, "frames": n_eff, "sec": round(time.time() - t0, 1)}
    if not g["ok"]:
        rec["mode"] = "excluded"; rec["exclude_reasons"] = g["reasons"]
        try: os.remove(out)
        except OSError: pass
    return stem, rec


def do_one(stem, attempts=3):
    """Run one clip; transient encoder/decoder failures under full-core load are
    retried in place (the clip-level done-list covers long interruptions)."""
    t0 = time.time()
    last = None
    for k in range(attempts):
        tmpd = tempfile.mkdtemp(prefix="rx_", dir=TMPROOT)
        try:
            return _attempt(stem, tmpd, t0)
        except Exception as exc:
            last = exc
            tb = traceback.format_exc()[-1200:]
            try:
                for f in os.listdir(tmpd):
                    try: os.remove(os.path.join(tmpd, f))
                    except OSError: pass
            except OSError:
                pass
            if k + 1 < attempts:
                time.sleep(3.0 * (k + 1))
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
    return stem, {"mode": "ERR", "error": repr(last), "tb": tb,
                  "sec": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------ main
def _save_done(done):
    tmp = DONE + ".tmp"
    with io.open(tmp, "w", encoding="utf8") as fh:
        json.dump(done, fh, indent=2, sort_keys=True)
    os.replace(tmp, DONE)


def _finished(stem, done):
    rec = done.get(stem)
    if rec is None or rec.get("mode") == "ERR":
        return False
    if rec.get("mode") == "excluded":
        return True
    return os.path.exists(os.path.join(CLIPS, stem + ".mp4"))


def main():
    os.makedirs(CLIPS, exist_ok=True)
    os.makedirs(TMPROOT, exist_ok=True)
    done = {}
    if os.path.exists(DONE):
        done = json.load(open(DONE, encoding="utf8"))
    force = set(sys.argv[1:])
    stems = sorted(C.CLIPS, key=lambda s: (-C.frames_of(s), s))
    if force:
        todo = [s for s in stems if s in force]
    else:
        todo = [s for s in stems if not _finished(s, done)]
    total = len(todo)
    workers = os.cpu_count() or 2
    log = io.open(LOG, "a", encoding="utf8")

    def w(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    w(f"=== rebuild start: {total} todo / {len(stems)} clips, {workers} workers ===")
    if not todo:
        w("nothing to do")
        log.close()
        return
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(do_one, s): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            stem, rec = fut.result()
            done[stem] = rec
            _save_done(done)
            el = time.time() - t0
            eta = el / i * (total - i) if i else 0
            reasons = ""
            if rec.get("mode") == "excluded":
                reasons = " EXCL: " + ",".join(rec.get("exclude_reasons") or [])
            elif rec.get("mode") == "ERR":
                reasons = " ERR: " + str(rec.get("error"))[:180]
            elif rec.get("reason"):
                reasons = " (" + str(rec["reason"])[:110] + ")"
            g = rec.get("gate") or rec.get("ff_gate") or {}
            extra = ""
            if g:
                extra = (f" edge={g.get('edge_signed')} near={g.get('near_blotch')}"
                         f" loop={g.get('loop')} flick={g.get('flicker')}/{g.get('raw_flicker')}")
            w(f"[{i}/{total}] {stem} {rec.get('mode')}{reasons}{extra}"
              f" {rec.get('sec')}s elapsed={el/60:.1f}m eta={eta/60:.1f}m")
    w(f"=== rebuild done in {(time.time()-t0)/60:.1f} min ===")
    log.close()


if __name__ == "__main__":
    main()
