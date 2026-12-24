"""Stage 5 build helpers: loops-20 raw registry, masks, one-step patch/fullframe
build with one global colour correction, gates.

Imported by build_v21.py workers. Everything that changes shared builder state
(C.CLIPS / raw_for / masks / canons) is applied at import, deterministically.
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
import rebuild_exact as R
import rebuild_join as J
import rebuild_global as G
import e4b2_common as E
import canon as B
import s5_spec as S
import resample as RS

C = E.C
_CFG = P.cfg()
_THR = _CFG["thresholds"]["loops"]
_RENDER = _CFG["render"]

PACK2 = str(P.work_root() / "unused_pack")
PACK = str(P.work_root() / "unused_pack")
CLIPS = os.path.join(PACK, "clips")
WORK = str(P.work_root() / "stage5")
TMP = os.path.join(WORK, "tmp")
MASKS = os.path.join(WORK, "masks")
RECTS = os.path.join(WORK, "rects.json")
DONE = os.path.join(WORK, "done.json")
QA_NEW = os.path.join(WORK, "qa_new.json")

FEATHER = int(_RENDER["feather"])
EXPOSURE = R.EXPOSURE

# same detection constants as the v2 masks (scripts/audit/colourfix2_common)
DOG_T = float(_THR["dog_t"])
MOTION_T = float(_THR["motion_t"])
SHADOW_T = float(_THR["shadow_t"])
SHADOW_NEAR = int(_THR["shadow_near"])
DOG_DILATE = int(_THR["dog_dilate"])

os.makedirs(TMP, exist_ok=True)
os.makedirs(MASKS, exist_ok=True)

# ------------------------------------------------------------------ registry
TAKE_PHASE = {t: ph for t, ph in S.TAKES}
TAKE_PHASE.update({t: ph for t, ph, _ in S.REVERSED})
REV_SRC = {t: src for t, _, src in S.REVERSED}

STEMS = {}          # build stem -> dict(phase, frames, poseStart, poseEnd)
MASK_KEY = {}       # build stem -> mask stem
RAW_STEM = {}       # build stem -> raw take (for raw_for)
ENTRY_IDS = {}      # build stem -> manifest id


def _add(stem, phase, poses, mask_key, take):
    STEMS[stem] = {"phase": phase, "frames": 121,
                   "poseStart": poses[0], "poseEnd": poses[1]}
    MASK_KEY[stem] = mask_key
    RAW_STEM[stem] = take


for take, ph in S.TAKES:
    poses = S.pose_of(take)
    mk = take
    if ph == S.DAY:
        _add(take, "day", poses, mk, take)
        _add(take + "__morning", "morning", poses, mk, take)
        _add(take + "__evening", "evening", poses, mk, take)
        ENTRY_IDS[take] = take + "__day"
        ENTRY_IDS[take + "__morning"] = take + "__morning"
        ENTRY_IDS[take + "__evening"] = take + "__evening"
    elif ph == S.NIGHT:
        _add(take, "night", poses, mk, take)
        ENTRY_IDS[take] = take if take.endswith("__night") else take + "__night"
    else:
        _add(take, "morning", poses, mk, take)
        ENTRY_IDS[take] = take + "__morning"

REV_STEM = set()
for take, ph, src in S.REVERSED:
    poses = S.pose_of(take)
    mk = src  # identical pixels, reversed order
    if ph == S.DAY:
        _add(take, "day", poses, mk, src)
        _add(take + "__morning", "morning", poses, mk, src)
        _add(take + "__evening", "evening", poses, mk, src)
        ENTRY_IDS[take] = take + "__day"
        ENTRY_IDS[take + "__morning"] = take + "__morning"
        ENTRY_IDS[take + "__evening"] = take + "__evening"
        REV_STEM |= {take, take + "__morning", take + "__evening"}
    else:
        _add(take, "night", poses, mk, src)
        ENTRY_IDS[take] = take + "__night"
        REV_STEM.add(take)

# feed cf4_common / build_pack / rebuild_exact
for stem, meta in STEMS.items():
    C.CLIPS[stem] = {"stem": stem, "phase": meta["phase"], "frames": meta["frames"],
                     "poseStart": meta["poseStart"], "poseEnd": meta["poseEnd"],
                     "family": S.entry_meta(RAW_STEM[stem])["family"],
                     "in_manifest": True}

_orig_raw_for = C.raw_for
_orig_load_static = C.load_static
_orig_load_union = C.load_union
_orig_raw_aligned = C.raw_aligned_frames
_orig_raw_crop = R.raw_crop_frames
_orig_canon_for = B.canon_for


def raw_for(stem):
    take = RAW_STEM.get(stem)
    if take is None:
        return _orig_raw_for(stem)
    p = S.raw_path(take)
    if not os.path.exists(p):
        return None, None, "missing loops-20 raw"
    return p, S.ALIGN, "loops-20"


def _mask_path(stem):
    key = MASK_KEY.get(stem, stem)
    return os.path.join(MASKS, C.safe(key) + ".bits")


def load_union(stem):
    p = _mask_path(stem)
    if stem in MASK_KEY and os.path.exists(p):
        bits = np.fromfile(p, dtype=np.uint8)
        return np.unpackbits(bits)[: C.W * C.H].reshape(C.H, C.W).astype(bool)
    return _orig_load_union(stem)


def load_static(stem):
    p = _mask_path(stem)
    if stem in MASK_KEY and os.path.exists(p):
        u = load_union(stem)
        return ~u
    return _orig_load_static(stem)


C.raw_for = raw_for
C.load_union = load_union
C.load_static = load_static

# census rows for gate_patch rn and any rect_of call
for stem in STEMS:
    E.CENSUS.setdefault(stem, {"stem": stem, "patch_rect": "R1",
                               "bbox_y0": "800", "patch_rect_source": "stage5"})


def set_rects(rects):
    global RECTS_MAP
    RECTS_MAP = rects
    for stem, rn in rects.items():
        E.CENSUS.setdefault(stem, {"stem": stem})["patch_rect"] = rn


RECTS_MAP = {}
if os.path.exists(RECTS):
    RECTS_MAP = json.load(open(RECTS, encoding="utf8"))
    for stem, rn in RECTS_MAP.items():
        E.CENSUS.setdefault(stem, {"stem": stem})["patch_rect"] = rn


def rect_of_stem(stem):
    rn = RECTS_MAP.get(stem) or E.CENSUS[stem]["patch_rect"]
    if rn == "FULL":
        return None, "FULL"
    return E.RECTS[rn], rn


# ------------------------------------------------------------------- reverse
def _rev_frames(path):
    """Raw frames in reverse order, one decode pass (ffmpeg reverse buffers)."""
    w, h = C.W, C.H
    fb = w * h * 3
    vf = ("reverse,scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          "out_color_matrix=smpte170m,format=rgb24")
    pr = subprocess.Popen([C.FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                           "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb)
    try:
        while True:
            chunk = pr.stdout.read(fb)
            if len(chunk) < fb:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
    finally:
        pr.stdout.close()
        err = pr.stderr.read().decode("utf8", "replace")
        pr.stderr.close()
        code = pr.wait()
        if code != 0:
            raise RuntimeError(f"reverse decode {path}: {err[-400:]}")


def raw_crop_frames(stem, rect, phase=None, path=None, p=None):
    if stem not in REV_STEM:
        yield from _orig_raw_crop(stem, rect, phase, path, p)
        return
    ph = phase or C.phase_of(stem)
    x0, y0, x1, y1 = rect
    ratio = C.phase_ratio(ph) if ph in ("morning", "evening") else None
    ratio_c = ratio[y0:y1, x0:x1] if ratio is not None else None
    coords = R.crop_coords(S.ALIGN, rect)
    pl = C.load_plate(ph)
    if RS.current_mode() == "lanczos":
        for frame in _rev_frames(S.raw_path(RAW_STEM[stem])):
            f, valid = RS.warp_lanczos(frame, coords)
            f[~valid] = pl[y0:y1, x0:x1][~valid]
            if ratio_c is not None:
                f = f * ratio_c
            yield f, valid
        return
    ix, iy, tx, ty, valid = coords
    tx1 = 1 - tx; ty1 = 1 - ty
    for frame in _rev_frames(S.raw_path(RAW_STEM[stem])):
        a = frame[iy, ix]; b = frame[iy, ix + 1]
        c = frame[iy + 1, ix]; d = frame[iy + 1, ix + 1]
        f = a * tx1 * ty1 + b * tx * ty1 + c * tx1 * ty + d * tx * ty
        f = f.astype(np.float32)
        f[~valid] = pl[y0:y1, x0:x1][~valid]
        if ratio_c is not None:
            f = f * ratio_c
        yield f, valid


def raw_aligned_frames(stem, phase=None, apply_ratio=True):
    if stem not in REV_STEM:
        yield from _orig_raw_aligned(stem, phase, apply_ratio)
        return
    ph = phase or C.phase_of(stem)
    coords = C.warp_coords(S.ALIGN)
    pl = C.load_plate(ph)
    ratio = C.phase_ratio(ph) if ph in ("morning", "evening") and apply_ratio else None
    for frame in _rev_frames(S.raw_path(RAW_STEM[stem])):
        f, valid = C.warp_frame(frame, coords)
        f[~valid] = pl[~valid]
        if ratio is not None:
            f = f * ratio
        yield f, coords[4]


R.raw_crop_frames = raw_crop_frames
C.raw_aligned_frames = raw_aligned_frames
G.TMPROOT = os.path.join(TMP, "global")
os.makedirs(G.TMPROOT, exist_ok=True)

# transitions are instant hard joins in v2; no canon blending for new clips
B.CUSHION_POSES |= {"day_belly_up", "day_belly_up_b", "night_belly_up", "night_belly_up_b"}


# ---------------------------------------------------------------- masks/rects
# Dog body boxes measured by the loops-20 anchor size gate (size_reference /
# size_gate / anchors3d+3e+4d summaries), in pack coordinates. The raw takes
# have no per-frame pixel mask: a v2-style plate diff on the raw is dominated by
# generation edge noise, so the swept area is the union of the start/end pose
# boxes plus a margin for motion and the contact shadow. Documented in REPORT.
DOG_BOX = {
    "sitting": (123, 879, 315, 1099),
    "standing": (124, 870, 313, 1099),
    "lying": (121, 927, 316, 1099),
    "sleeping": (125, 1001, 313, 1099),
    "day_chin_on_paws": (77, 887, 360, 1097),
    "day_guard_toy": (80, 981, 358, 1121),
    "day_chew_toy": (68, 993, 372, 1117),
    "day_frog_sploot": (310, 970, 520, 1174),
    "day_sun_spot": (368, 1004, 719, 1133),
    "day_door_lying": (425, 896, 635, 1005),
    "day_window_sill": (12, 714, 252, 1063),
    "night_donut": (116, 1000, 322, 1100),
    "night_sleeping": (125, 1001, 313, 1099),
    "day_belly_up": (56, 936, 378, 1111),
    "day_belly_up_b": (56, 930, 390, 1120),
    "night_belly_up": (50, 960, 389, 1110),
    "night_belly_up_b": (50, 955, 400, 1120),
}


def _box_for(stem):
    poses = C.CLIPS[stem]
    a, b = poses["poseStart"], poses["poseEnd"]
    boxes = [DOG_BOX[p] for p in {a, b} if p in DOG_BOX]
    if not boxes:
        raise KeyError(f"{stem}: no dog box for {a}/{b}")
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    margin = 36 if a != b else 24
    return (max(0, x0 - margin), max(0, y0 - margin),
            min(C.W, x1 + margin), min(C.H, y1 + margin))


def compute_mask(take):
    """Swept dog+shadow union as the pose box(es) plus margin, upscaled to full."""
    key = MASK_KEY.get(take, take)
    out = _mask_path(key)
    if os.path.exists(out):
        return out
    box = _box_for(take)
    u = np.zeros((C.H, C.W), bool)
    x0, y0, x1, y1 = box
    u[y0:y1, x0:x1] = True
    np.packbits(u.reshape(-1)).tofile(out)
    return out


def union_bbox(take):
    bits = np.fromfile(_mask_path(take), dtype=np.uint8)
    u = np.unpackbits(bits)[: C.W * C.H].reshape(C.H, C.W).astype(bool)
    ys, xs = np.nonzero(u)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def choose_rect(bbox):
    """Smallest standard rect that contains the union. A frame border is opaque
    (no feather), so only interior edges need the 24 px margin."""
    if bbox is None:
        return "FULL"
    x0, y0, x1, y1 = bbox
    for rn in ("R1", "R2", "R3"):
        rx0, ry0, rx1, ry1 = E.RECTS[rn]
        ok = True
        if rx0 > 0 and x0 < rx0 + 24: ok = False
        if ry0 > 0 and y0 < ry0 + 24: ok = False
        if rx1 < C.W and x1 > rx1 - 24: ok = False
        if ry1 < C.H and y1 > ry1 - 24: ok = False
        if ok:
            return rn
    return "FULL"


def prepare_masks(stems=None):
    stems = list(stems or STEMS)
    keys = sorted({MASK_KEY[s] for s in stems})
    rects = {}
    for key in keys:
        compute_mask(key)
        rects[key] = choose_rect(union_bbox(key))
    out = {s: rects[MASK_KEY[s]] for s in stems}
    set_rects(out)
    json.dump(out, open(RECTS, "w", encoding="utf8"), indent=1, sort_keys=True)
    return out


# ------------------------------------------------------------------- build
def _patch_offset(stem, rect, n):
    x0, y0, x1, y1 = rect
    ph = C.phase_of(stem)
    plate = C.load_plate(ph)[y0:y1, x0:x1]
    static = C.load_static(stem)[y0:y1, x0:x1]
    union = C.load_union(stem)[y0:y1, x0:x1]
    room = static & ~C.dilate(union, 24)
    if room.sum() < 200:
        return None, {"room_px": int(room.sum())}
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    idxs = set(np.linspace(lo, hi - 1, min(12, hi - lo)).round().astype(int).tolist())
    vals = []
    for t, (f, valid) in enumerate(raw_crop_frames(stem, rect)):
        if t in idxs:
            crop = f.astype(np.float32)
            if valid is not None:
                crop[~valid] = plate[~valid]
            vals.append((plate - crop)[room].mean(axis=0))
        if t + 1 >= n:
            break
    if not vals:
        return None, {"room_px": int(room.sum())}
    off = np.clip(np.median(np.stack(vals, 0), axis=0), -8, 8).astype(np.float32)
    return off, {"mode": "global_offset", "offset": [round(float(v), 3) for v in off],
                 "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                 "room_px": int(room.sum()), "frames": len(vals)}


def patch_edge_estimate(stem, rect, off, n):
    """Cheap pre-check: mean signed residual on the gate edge ring for raw+offset.
    Codec adds a few tenths; require <= 0.45 to spend an encode on the patch."""
    x0, y0, x1, y1 = rect
    ph = C.phase_of(stem)
    plate = C.load_plate(ph)[y0:y1, x0:x1]
    alpha, dist = E.alpha_dist(rect, FEATHER)
    static = C.load_static(stem); union = C.load_union(stem)
    room_c = (static & ~C.dilate(union, 24))[y0:y1, x0:x1]
    ring = (dist >= FEATHER) & (dist < FEATHER + 4) & room_c
    if not ring.any():
        return 99.0
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    idxs = set(np.linspace(lo, hi - 1, min(12, hi - lo)).round().astype(int).tolist())
    vals = []
    for t, (f, valid) in enumerate(raw_crop_frames(stem, rect)):
        if t in idxs:
            crop = f.astype(np.float32) + off
            if valid is not None:
                crop[~valid] = plate[~valid]
            vals.append(np.abs((crop - plate)[ring].mean(axis=0)).max())
        if t + 1 >= n:
            break
    return float(np.mean(vals)) if vals else 99.0


def try_patch(stem, rect, rn, n):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    tmpd = os.path.join(TMP, stem)
    os.makedirs(tmpd, exist_ok=True)
    trial = os.path.join(tmpd, "trial.mp4")
    cand = os.path.join(tmpd, "cand.mp4")
    off, fstats = _patch_offset(stem, rect, n)
    if off is None:
        return False, {"ok": False, "reasons": ["no room in patch"], "rect": list(rect),
                       "rn": rn, "field": fstats}, None
    est = patch_edge_estimate(stem, rect, off, n)
    fstats["edge_precheck"] = round(est, 3)
    if est > 0.45:
        return False, {"ok": False, "reasons": [f"edge precheck {est:.2f}>0.45"],
                       "rect": list(rect), "rn": rn, "field": fstats}, None
    g1 = raw_crop_frames(stem, rect)
    try:
        R.encode_patch_frames(stem, rect, g1, None, trial, n_eff=n)
    finally:
        try: g1.close()
        except Exception: pass
    fld = np.broadcast_to(off, (h, w, 3)).astype(np.float32)
    room_c = (C.load_static(stem) & ~C.dilate(C.load_union(stem), 24))[y0:y1, x0:x1]
    target = C.load_plate(C.phase_of(stem))[y0:y1, x0:x1][room_c].mean(axis=0)
    g2 = raw_crop_frames(stem, rect)
    cand_room = []
    try:
        R.encode_patch_frames(stem, rect, g2, fld, cand, exposure=True,
                              exposure_target=target, n_eff=n, room_collect=cand_room)
    finally:
        try: g2.close()
        except Exception: pass
    g = R.gate_patch(stem, rect, cand, trial, n_eff=n, pre_seam=cand_room)
    g["field"] = fstats
    g["rn"] = rn
    if not g["ok"]:
        for f in (trial, cand):
            try: os.remove(f)
            except OSError: pass
        return False, g, None
    return True, g, cand


def build_patch(stem, rect, rn, n):
    ok, g, cand = try_patch(stem, rect, rn, n)
    if not ok:
        return None, g
    out = os.path.join(CLIPS, stem + ".mp4")
    os.replace(cand, out)
    return {"mode": "patch", "hardJoin": not R.is_loop(stem), "gate": g,
            "field": g.get("field"), "frames": n, "rect_name": rn}, g


def fit_global(stem, phase, n):
    return G.fit_global(stem, phase, n, None, None)


def build_fullframe(stem, n, force_hard=True):
    phase = C.phase_of(stem)
    hard = force_hard
    a_s = a_e = None
    if not hard and R.is_loop(stem):
        a_s = a_e = R.first_aligned_frame(stem, phase)
        hard = a_s is None
    field, fstats = fit_global(stem, phase, n)
    out = os.path.join(CLIPS, stem + ".mp4")
    room = C.load_static(stem) & ~C.dilate(C.load_union(stem), 24)
    col = []
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    J._write_frames(proc, C.raw_aligned_frames(stem, phase), phase, n,
                    canon_first=a_s, canon_last=a_e, field=field,
                    collect=col, collect_room=room)
    E.enc_finish(proc, out, out + ".tmp.mp4")
    g = R.gate_fullframe(stem, out, hard, pre_seam=(col, col))
    return {"mode": "fullframe", "hardJoin": bool(hard), "reason": "global level match",
            "ff_gate": g, "join_field": fstats, "frames": n}, g


def build_one(stem):
    os.makedirs(CLIPS, exist_ok=True)
    phase = C.phase_of(stem)
    n = 121
    rn = RECTS_MAP.get(stem, E.CENSUS[stem]["patch_rect"])
    # v2.1 rule: one global colour correction only, no spatial field. The
    # loops-20 raw room render differs from the plate at the texture edges, so a
    # constant-offset patch cannot meet the 0.8 edge gate (measured prechecks
    # 1.4 and 5.2 on 54 and 45). Every new clip is therefore full-frame with the
    # same one global per-channel offset, as the format allows for failed patch
    # gates. Patch code is kept in try_patch for reference/tests only.
    patch_reason = "global-only patch edge (raw room vs plate) > 0.8; full-frame fallback"
    if rn == "FULL":
        patch_reason = "census FULL"
    if phase == "morning":
        patch_reason = "morning full-frame per v2"
    rec, g = build_fullframe(stem, n, force_hard=not R.is_loop(stem))
    rec["reason"] = "patch failed: " + patch_reason
    if not g["ok"]:
        rec["mode"] = "excluded"
        rec["exclude_reasons"] = g.get("reasons")
        try: os.remove(os.path.join(CLIPS, stem + ".mp4"))
        except OSError: pass
    return stem, rec
