"""Shared helpers for the raw-based base pack build (adapted from cf4_common).

All paths come from scripts/pack_v2/config/<animal>.json; no absolute paths.
"""
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image, ImageFilter

import paths as P
import resample as RS

CFG = P.cfg()
BASE_CFG = CFG["paths"]["base"]
RENDER = CFG["render"]
ROOT = str(P.REPO_ROOT)
OUT = P.repo_path("out")
CF1 = os.path.join(OUT, "exp", "colourfix1", "mikki_room_v2")
CF2 = os.path.join(OUT, "exp", "colourfix2", "mikki_room_v2")
CF3 = os.path.join(OUT, "exp", "colourfix3", "mikki_room_v2")
CF4 = os.path.join(OUT, "exp", "colourfix4", "mikki_room_v2")
B4RAW = os.path.join(OUT, "exp", "e4b_raw", "mikki_room_v2")
WORK = P.repo_path("out/exp/_work/colourfix4")
FFMPEG = P.ffmpeg_path()
W, H = int(RENDER["width"]), int(RENDER["height"])
FRAME_BYTES = W * H * 3
FPS = int(RENDER["fps"])
RAMP = int(RENDER["bookend_frames"])
BODY = int(RENDER["body_frames"])
ZONES = ["wall_left", "wall_right", "window", "door", "armchair_plaid",
         "cushion_ring", "rug", "floor"]
RECTS = {k: tuple(v) for k, v in CFG["rects"].items() if k in ("R1", "R2", "R3")}

_PLATE_CFG = BASE_CFG["plates"]
PLATES = {
    "morning": P.repo_path(_PLATE_CFG["morning"]),
    "day": P.repo_path(_PLATE_CFG["day"]),
    "evening": P.repo_path(_PLATE_CFG["evening"]),
    "night": P.repo_path(_PLATE_CFG["night"]),
}
ANCHOR_STATIC = {p: os.path.join(CF2, "anchors", f"static_{p}.png")
                 for p in ("day", "morning", "evening", "night")}

# base clip metadata snapshot (derived from the pre-exact v2 manifest metadata)
_meta_man = json.load(open(P.repo_path(BASE_CFG["manifest_meta"]), encoding="utf8"))
CLIPS = {}
for _e in _meta_man["clips"]:
    _stem = os.path.splitext(os.path.basename(_e["file"]))[0]
    if _stem in CLIPS:
        continue
    CLIPS[_stem] = {
        "stem": _stem,
        "phase": _e["phase"],
        "frames": int(round(float(_e["durationSec"]) * FPS)),
        "poseStart": _e.get("poseStart"),
        "poseEnd": _e.get("poseEnd"),
        "family": _e.get("family"),
        "in_manifest": True,
    }


def safe(name):
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)


def base_stem(stem):
    return re.sub(r"__(morning|evening|night)$", "", stem)


# ---------------------------------------------------------------- raw mapping
_RAW_ROOT = P.repo_path(BASE_CFG["raw_root"])
RAW_EXPLICIT = {
    "MK-H-09-2x-all": (os.path.join(_RAW_ROOT, "b3-fix", "h09", "MK-H-09-2x-all.mp4"), None),
    "MK-S-19": (os.path.join(OUT, "armchair-sleep-test", "raw", "MK-S-19_pavel_v1.mp4"), None),
}
RETAKES = {
    "MK-S-16b": ("MK-S-16b_MK-R-06_head.mp4", "MK-R-06"),
    "MK-S-16c": ("MK-S-16c_MK-R-09_head.mp4", "MK-R-09"),
    "MK-S-16d": ("MK-S-16d_MK-R-10_head.mp4", "MK-R-10"),
    "MK-S-17b": ("MK-S-17b_MK-R-06_tail.mp4", "MK-R-06"),
    "MK-S-17c": ("MK-S-17c_MK-R-09_tail.mp4", "MK-R-09"),
    "MK-S-17d": ("MK-S-17d_MK-R-10_tail.mp4", "MK-R-10"),
}
_BATCHES = list(BASE_CFG["batches"])


def _read_verify(batch):
    p = os.path.join(_RAW_ROOT, batch, "bookend", "verify.json")
    if not os.path.exists(p):
        return {}
    v = json.load(open(p, encoding="utf8"))
    return {c["id"]: c for c in v.get("clips", [])}


def _affine_of(rec):
    dz = (rec or {}).get("dezoom")
    if not dz:
        return None
    return [float(x) for x in dz["affine"]]


_VERIFY_CACHE = {}


def _verify(batch):
    if batch not in _VERIFY_CACHE:
        _VERIFY_CACHE[batch] = _read_verify(batch)
    return _VERIFY_CACHE[batch]


def raw_for(stem):
    """Return (path, affine|None, note). Copies use the day base raw."""
    b = base_stem(stem)
    if b in RETAKES:
        fname, parent = RETAKES[b]
        path = os.path.join(_RAW_ROOT, "b7", "retakes", "raw", fname)
        p = _affine_of(_verify("b7").get("MK-R-06")) or None
        trips = json.load(open(os.path.join(_RAW_ROOT, "b7", "retakes",
                                           "trips-bookend", "verify.json"), encoding="utf8"))
        tr = {c["id"]: c for c in trips["clips"]}
        p = _affine_of(tr.get(parent)) or p
        return path, p, "retake-cut"
    if b in RAW_EXPLICIT:
        path, p = RAW_EXPLICIT[b]
        return path, p, "explicit"
    for batch in _BATCHES:
        path = os.path.join(_RAW_ROOT, batch, "bookend", "raw", b + ".mp4")
        if os.path.exists(path):
            return path, _affine_of(_verify(batch).get(b)), batch
    return None, None, "missing"


def clip_meta(stem):
    return CLIPS[stem]


def phase_of(stem):
    return CLIPS[stem]["phase"]


def frames_of(stem):
    return int(CLIPS[stem]["frames"])


# ------------------------------------------------------------------- decoding
def _decode(path, matrix):
    cmd = [FFMPEG, "-v", "error", "-i", path,
           "-vf", f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
           "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=FRAME_BYTES)


def decode_rgb(path, matrix="bt709"):
    proc = _decode(path, matrix)
    try:
        while True:
            chunk = proc.stdout.read(FRAME_BYTES)
            if len(chunk) < FRAME_BYTES:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(H, W, 3)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf8", "replace")
        proc.stderr.close()
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"decode {path}: {err[-500:]}")


def decode_wh(path, w, h, matrix="bt709"):
    fb = w * h * 3
    cmd = [FFMPEG, "-v", "error", "-i", path,
           "-vf", f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
           "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb)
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


def warp_coords(p):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = p[0] * xx + p[1] * yy + p[2]
    v = p[3] * xx + p[4] * yy + p[5]
    valid = (u >= 0) & (v >= 0) & (u <= W - 1.001) & (v <= H - 1.001)
    uc = np.clip(u, 0, W - 1.001); vc = np.clip(v, 0, H - 1.001)
    x0 = np.floor(uc).astype(np.int32); y0 = np.floor(vc).astype(np.int32)
    tx = (uc - x0)[..., None]; ty = (vc - y0)[..., None]
    return (x0, y0, tx, ty, valid)


def warp_frame(frame, coords, mode=None):
    if (mode or RS.current_mode()).lower() == "lanczos":
        return RS.warp_lanczos(frame, coords)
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


def raw_aligned_frames(stem, phase=None, apply_ratio=True):
    """Yield RGB frames aligned to the pack canvas. Copies get the phase grade."""
    path, p, note = raw_for(stem)
    if path is None:
        raise RuntimeError(f"{stem}: no raw generation")
    if p is not None:
        coords = warp_coords(p)
    else:
        coords = None
    ratio = None
    ph = phase or phase_of(stem)
    if apply_ratio and ph in ("morning", "evening"):
        ratio = phase_ratio(ph)
    for frame in decode_rgb(path, "smpte170m"):
        if coords is not None:
            f, valid = warp_frame(frame, coords)
        else:
            f = frame.astype(np.float32); valid = None
        if ratio is not None:
            f = f * ratio
        yield f, valid


# -------------------------------------------------------------- plates/fields
def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), np.uint8)


def load_f32(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32)


def load_plate(phase):
    return load_f32(PLATES[phase])


def load_anchor_static(phase):
    return load_f32(ANCHOR_STATIC[phase])


_MASK_ZIPS = {}
_MASK_CACHE = {}


def _load_bits_zip(key, zip_rel, stem):
    if key not in _MASK_ZIPS:
        _MASK_ZIPS[key] = zipfile.ZipFile(P.repo_path(zip_rel))
    z = _MASK_ZIPS[key]
    ck = (key, stem)
    if ck not in _MASK_CACHE:
        data = z.read(safe(stem) + ".bits")
        bits = np.frombuffer(data, dtype=np.uint8)
        _MASK_CACHE[ck] = np.unpackbits(bits)[: W * H].reshape(H, W).astype(bool)
    return _MASK_CACHE[ck].copy()


def load_static(stem):
    return _load_bits_zip("static", BASE_CFG["static_masks_zip"], stem)


def load_union(stem):
    return _load_bits_zip("union", BASE_CFG["union_masks_zip"], stem)


def dilate(mask, r):
    if r <= 0 or not mask.any():
        return mask.copy()
    m = mask.copy()
    for i in range(1, r + 1):
        m[i:, :] |= mask[:-i, :]; m[:-i, :] |= mask[i:, :]
        m[:, i:] |= mask[:, :-i]; m[:, :-i] |= mask[:, i:]
    return m


def blurred_ratio(dst, src, sigma=12.0, lo=0.55, hi=1.8):
    d = Image.fromarray(dst.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    s = Image.fromarray(src.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    r = (np.asarray(d, np.float32) + 1.0) / (np.asarray(s, np.float32) + 1.0)
    return np.clip(r, lo, hi)


_RATIO = {}


def phase_ratio(phase):
    if phase not in _RATIO:
        day = load_f32(PLATES["day"])
        _RATIO[phase] = blurred_ratio(load_f32(PLATES[phase]), day)
    return _RATIO[phase]


def field_grid(residual, valid, cols=4, rows=6, clamp=6.0, sigma=96.0):
    cm = np.zeros((rows, cols, 3), np.float32)
    ok = np.zeros((rows, cols), bool)
    hh = H // rows; ww = W // cols
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * hh, (r + 1) * hh if r < rows - 1 else H
            x0, x1 = c * ww, (c + 1) * ww if c < cols - 1 else W
            m = valid[y0:y1, x0:x1]
            if int(m.sum()) >= 300:
                cm[r, c] = np.median(residual[y0:y1, x0:x1][m], axis=0)
                ok[r, c] = True
    if not ok.any():
        return np.zeros((H, W, 3), np.float32)
    for _ in range(10):
        if ok.all():
            break
        for r in range(rows):
            for c in range(cols):
                if ok[r, c]:
                    continue
                acc = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = r + dy, c + dx
                        if 0 <= yy < rows and 0 <= xx < cols and ok[yy, xx]:
                            acc.append(cm[yy, xx])
                if acc:
                    cm[r, c] = np.mean(acc, axis=0); ok[r, c] = True
    if not ok.all():
        cm[~ok] = np.median(cm[ok], axis=0)
    cm = np.clip(cm, -clamp, clamp)
    u = np.clip((np.arange(W, dtype=np.float32) + 0.5) / W * cols - 0.5, 0, cols - 1)
    v = np.clip((np.arange(H, dtype=np.float32) + 0.5) / H * rows - 0.5, 0, rows - 1)
    x0 = np.minimum(np.floor(u).astype(int), cols - 2); y0 = np.minimum(np.floor(v).astype(int), rows - 2)
    fx = (u - x0)[None, :, None]; fy = (v - y0)[:, None, None]
    top = cm[y0][:, x0] * (1 - fx) + cm[y0][:, x0 + 1] * fx
    bot = cm[y0 + 1][:, x0] * (1 - fx) + cm[y0 + 1][:, x0 + 1] * fx
    f = (top * (1 - fy) + bot * fy).astype(np.float32)
    if sigma > 0:
        import colourfix2_common as C2
        f = C2.blur_f32(f, sigma)
    return f


# -------------------------------------------------------------------- encoding
def start_encoder(path, crf=None, chroma=-9):
    crf = RENDER["crf"] if crf is None else crf
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-g", str(RENDER["gop"]), "-sc_threshold", "0", "-pix_fmt", "yuv420p",
           "-x264-params", f"chroma-qp-offset={chroma}:aq-mode=3",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-movflags", "+faststart", "-an", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def write_frame(proc, frame):
    proc.stdin.write(np.ascontiguousarray(
        np.clip(np.rint(frame), 0, 255).astype(np.uint8)).tobytes())


def finish_encoder(proc, out_path, tmp_path):
    proc.stdin.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode {out_path}: {err[-500:]}")
    os.replace(tmp_path, out_path)


def bookend_weight(t, n):
    if t < RAMP:
        return (RAMP - t) / RAMP
    if t >= n - RAMP:
        return (t - (n - RAMP) + 1) / RAMP
    return 0.0


def zones():
    zdir = P.repo_path(BASE_CFG["zones_dir"])
    return {z: np.asarray(Image.open(os.path.join(zdir, f"zone_{z}.png")).convert("L")) > 127
            for z in ZONES}


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        json.dump(data, fh, indent=2)
