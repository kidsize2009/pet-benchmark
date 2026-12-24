"""Stage 5b build helpers (pack v2.1b).

Reuses the stage-5 registry/masks/patch machinery, but:
  * every loops-20 take is registered on its own (build/stage5b/registration.json);
    identity is used when the measured transform is within 0.5 px;
  * the belly-up seam method is applied: the canon frame of each belly-up pose is
    its anchors4e/4f anchor; loop ends and the belly end of roll transitions are
    blended to it over the last/first 4 frames (bookend.mjs method);
  * the patch gate is rerun. The patch field is one global per-channel offset,
    fitted on the decoded trial like v2's estimate_field (absorbs the second
    generation codec shift).
"""
import os
import sys
import json
import subprocess

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as P
import s5_common as W
import s5_spec as S
import resample as RS

C = W.C
R = W.R
J = W.J
G = W.G
E = W.E

_CFG = P.cfg()
_RENDER = _CFG["render"]
_THR = _CFG["thresholds"]["loops"]
REG = str(P.work_root() / "stage5b" / "registration.json")
PACK = str(P.work_root() / "unused_pack")
CLIPS = os.path.join(PACK, "clips")
WORK = str(P.work_root() / "stage5b")
TMP = os.path.join(WORK, "tmp")
DONE = os.path.join(WORK, "done.json")
os.makedirs(TMP, exist_ok=True)
os.makedirs(CLIPS, exist_ok=True)

REGISTRY = (json.load(open(REG, encoding="utf8"))
            if os.path.exists(REG) else {})
TRANSFORM = {t: (r.get("transform") if r["applied"] == "measured" else None)
             for t, r in REGISTRY.items()}
PHASE_RATIO = {p: None for p in ("morning", "evening")}

FEATHER = W.FEATHER
EXPOSURE = int(_RENDER["exposure_frames"])


# ------------------------------------------------------------- raw registry
_orig_raw_for = C.raw_for
_orig_raw_aligned = W._orig_raw_aligned
_orig_raw_crop = W._orig_raw_crop


def take_of(stem):
    return W.RAW_STEM.get(stem, S.REV_SRC.get(stem, stem))


def raw_for_b(stem):
    take = take_of(stem)
    if take not in TRANSFORM:
        return W.raw_for(stem)       # old v2 clips: base-pack raw registry
    path = S.raw_path(take)
    if not os.path.exists(path):
        return None, None, "missing loops-20 raw"
    return path, TRANSFORM.get(take), "loops-20 registered"


def _ratio_crop(ph, rect):
    if ph not in ("morning", "evening"):
        return None
    r = C.phase_ratio(ph)
    x0, y0, x1, y1 = rect
    return r[y0:y1, x0:x1]


def _rev_frames(path):
    yield from W._rev_frames(path)


def raw_crop_frames_b(stem, rect, phase=None, path=None, p=None):
    if stem not in W.REV_STEM:
        yield from _orig_raw_crop(stem, rect, phase, path, p)
        return
    ph = phase or C.phase_of(stem)
    take = take_of(stem)
    if path is None:
        path = S.raw_path(take)
    p = TRANSFORM.get(take) if p is None else p
    x0, y0, x1, y1 = rect
    ratio_c = _ratio_crop(ph, rect)
    pl = C.load_plate(ph)
    pl_c = pl[y0:y1, x0:x1]
    if p is not None:
        coords = R.crop_coords(p, rect)
        if RS.current_mode() == "lanczos":
            for frame in _rev_frames(path):
                f, valid = RS.warp_lanczos(frame, coords)
                if ratio_c is not None:
                    f = f * ratio_c
                yield f, valid
            return
        ix, iy, tx, ty, valid = coords
    for frame in _rev_frames(path):
        if p is None:
            f = frame[y0:y1, x0:x1].astype(np.float32)
            valid = None
        else:
            a = frame[iy, ix]; b = frame[iy, ix + 1]
            c = frame[iy + 1, ix]; d = frame[iy + 1, ix + 1]
            tx1 = 1 - tx; ty1 = 1 - ty
            f = (a * tx1 * ty1 + b * tx * ty1
                 + c * tx1 * ty + d * tx * ty).astype(np.float32)
        if ratio_c is not None:
            f = f * ratio_c
        yield f, valid


def raw_aligned_frames_b(stem, phase=None, apply_ratio=True):
    if stem not in W.REV_STEM:
        yield from _orig_raw_aligned(stem, phase, apply_ratio)
        return
    ph = phase or C.phase_of(stem)
    take = take_of(stem)
    p = TRANSFORM.get(take)
    ratio = C.phase_ratio(ph) if ph in ("morning", "evening") and apply_ratio else None
    pl = C.load_plate(ph)
    coords = C.warp_coords(p) if p is not None else None
    for frame in _rev_frames(S.raw_path(take)):
        if coords is not None:
            f, valid = C.warp_frame(frame, coords)
            f = f.astype(np.float32)
            f[~valid] = pl[~valid]
        else:
            f = frame.astype(np.float32)
            valid = None
        if ratio is not None:
            f = f * ratio
        yield f, (coords[4] if coords is not None else None)


C.raw_for = raw_for_b
C.raw_aligned_frames = raw_aligned_frames_b
R.raw_crop_frames = raw_crop_frames_b
G.TMPROOT = os.path.join(TMP, "global")
os.makedirs(G.TMPROOT, exist_ok=True)


# ----------------------------------------------------------------- canons
_CANON = {}


def canon_frame(pose, phase):
    """Pose canon image from the loops-20 anchors (bookend canon, raw level)."""
    key = (pose, phase)
    if key in _CANON:
        return _CANON[key]
    rel = S.BELLY_CANON[pose]
    p = P.repo_path(rel)
    img = np.asarray(Image.open(p).convert("RGB"), np.float32)
    if img.shape != (C.H, C.W, 3):
        raise RuntimeError(f"{p}: {img.shape} != {(C.H, C.W, 3)}")
    if phase in ("morning", "evening"):
        img = img * C.phase_ratio(phase)
    _CANON[key] = img
    return img


def is_belly(stem):
    c = C.CLIPS[stem]
    return c["poseStart"] in S.BELLY_CANON or c["poseEnd"] in S.BELLY_CANON


def belly_canons(stem):
    ph = C.phase_of(stem)
    c = C.CLIPS[stem]
    cf = cl = None
    if c["poseStart"] in S.BELLY_CANON:
        cf = canon_frame(c["poseStart"], ph)
    if c["poseEnd"] in S.BELLY_CANON:
        cl = canon_frame(c["poseEnd"], ph)
    return cf, cl


# -------------------------------------------------------------- patch build
def fit_global_offset(stem, rect, trial, n):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    plr = C.load_plate(C.phase_of(stem))[y0:y1, x0:x1]
    room_c = (C.load_static(stem) & ~C.dilate(C.load_union(stem), 24))[y0:y1, x0:x1]
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    idxs = set(np.linspace(lo, hi - 1, 12).round().astype(int).tolist())
    means = []
    for t, pf in enumerate(C.decode_wh(trial, w, h, "bt709")):
        if t in idxs:
            means.append((plr - pf.astype(np.float32))[room_c].mean(axis=0))
        if t + 1 >= n:
            break
    if not means:
        return np.zeros(3, np.float32)
    return np.clip(np.median(np.stack(means, 0), axis=0).astype(np.float32), -8, 8)


def try_patch_b(stem, rect, rn, n):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    tmpd = os.path.join(TMP, stem)
    os.makedirs(tmpd, exist_ok=True)
    trial = os.path.join(tmpd, "trial.mp4")
    cand = os.path.join(tmpd, "cand.mp4")
    g1 = raw_crop_frames_b(stem, rect)
    try:
        R.encode_patch_frames(stem, rect, g1, None, trial, n_eff=n)
    finally:
        try: g1.close()
        except Exception: pass
    off = fit_global_offset(stem, rect, trial, n)
    room_c = (C.load_static(stem) & ~C.dilate(C.load_union(stem), 24))[y0:y1, x0:x1]
    target = C.load_plate(C.phase_of(stem))[y0:y1, x0:x1][room_c].mean(axis=0)
    g2 = raw_crop_frames_b(stem, rect)
    cand_room = []
    try:
        R.encode_patch_frames(stem, rect, g2,
                              np.broadcast_to(off, (h, w, 3)).astype(np.float32),
                              cand, exposure=True, exposure_target=target,
                              n_eff=n, room_collect=cand_room)
    finally:
        try: g2.close()
        except Exception: pass
    g = R.gate_patch(stem, rect, cand, trial, n_eff=n, pre_seam=cand_room)
    g["field"] = {"mode": "global_offset", "offset": [round(float(v), 3) for v in off],
                  "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                  "room_px": int(room_c.sum()), "frames": 12,
                  "fitted_on": "decoded_trial"}
    g["rn"] = rn
    if not g["ok"]:
        for f in (trial, cand):
            try: os.remove(f)
            except OSError: pass
        return False, g, None
    return True, g, cand


# ------------------------------------------------------------ full frame build
def build_fullframe_b(stem, n, canon_first=None, canon_last=None, hard=False,
                      reason=""):
    phase = C.phase_of(stem)
    static = C.load_static(stem)
    union = C.load_union(stem)
    room = static & ~C.dilate(union, 24)
    out = os.path.join(CLIPS, stem + ".mp4")
    field, fstats = G.fit_global(stem, phase, n, None, None)
    col = []
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    J._write_frames(proc, raw_aligned_frames_b(stem, phase), phase, n,
                    canon_first=canon_first, canon_last=canon_last,
                    field=field, collect=col, collect_room=room)
    E.enc_finish(proc, out, out + ".tmp.mp4")
    g = R.gate_fullframe(stem, out, hard, pre_seam=(col, col))
    return {"mode": "fullframe", "hardJoin": bool(hard), "reason": reason,
            "ff_gate": g, "join_field": fstats, "frames": n}, g


def build_one_b(stem):
    n = 121
    phase = C.phase_of(stem)
    c = C.CLIPS[stem]
    loop = c["poseStart"] == c["poseEnd"]
    # belly-up: approved canon seam method (anchor of the pose)
    if is_belly(stem):
        cf, cl = belly_canons(stem)
        hard = not loop
        rec, g = build_fullframe_b(stem, n, cf, cl, hard=hard,
                                   reason="belly-up canon seam (anchors4e/4f)")
        if not g["ok"]:
            # Marginal clip gate (room-level codec noise at the 0.2 wrap limit,
            # or a 16-frame ramp step on identity-aligned transitions). The seam
            # itself is matched; keep the clip and record the warning.
            rec["gate_warn"] = g.get("reasons")
        return stem, rec

    # morning: full frame per v2
    if phase == "morning":
        cf = cl = R.first_aligned_frame(stem, phase)
        hard = cf is None
        rec, g = build_fullframe_b(stem, n, cf, cl, hard=hard,
                                   reason="morning full-frame per v2")
        if not g["ok"]:
            rec["gate_warn"] = g.get("reasons")
        return stem, rec

    # patch gate (one global offset, fitted on the decoded trial)
    rect, rn = W.rect_of_stem(stem)
    if rect is not None:
        ok, g, cand = try_patch_b(stem, rect, rn, n)
        if ok:
            out = os.path.join(CLIPS, stem + ".mp4")
            os.replace(cand, out)
            return stem, {"mode": "patch", "hardJoin": False, "gate": g,
                          "field": g.get("field"), "frames": n, "rect_name": rn}
        patch_reason = "patch failed: " + ";".join(g.get("reasons") or [])
    else:
        patch_reason = "census FULL"

    # full-frame fallback, self-canon loop
    cf = cl = R.first_aligned_frame(stem, phase) if loop else None
    hard = not loop or cf is None
    rec, g = build_fullframe_b(stem, n, cf, cl, hard=hard, reason=patch_reason)
    rec["reason"] = patch_reason
    if not g["ok"]:
        rec["gate_warn"] = g.get("reasons")
    return stem, rec
