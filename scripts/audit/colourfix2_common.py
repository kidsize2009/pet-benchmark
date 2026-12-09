#!/usr/bin/env python
"""Shared helpers for the colourfix2 empirical-anchor re-bookend pass.

Work is confined to out/exp/colourfix2 and out/exp/_work/colourfix2. The input
is the colourfix1 pack (true BT.709, one-pass light map). No network, no API.
"""
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP1 = os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2")
EXP2 = os.path.join(ROOT, "out", "exp", "colourfix2", "mikki_room_v2")
WORK = os.path.join(ROOT, "out", "exp", "_work", "colourfix2")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
CLIPS_INPUT = os.path.join(ROOT, "out", "audit", "colourfix1", "clips_input.json")

W, H = 720, 1280
FRAME_BYTES = W * H * 3
FPS = 24
RAMP = 4
BODY = 12
GOP = int(os.environ.get("COLOURFIX2_GOP", "9999"))
PRESET = os.environ.get("COLOURFIX2_PRESET", "medium")
CRF = int(os.environ.get("COLOURFIX2_CRF", "18"))
X264_PARAMS = os.environ.get("COLOURFIX2_X264", "chroma-qp-offset=-9:aq-mode=3")

DOG_T = 22
MOTION_T = 18
SHADOW_T = 6
SHADOW_NEAR = 15
DOG_DILATE = 8

ZONE_ORDER = [
    "wall_left", "wall_right", "window", "door",
    "armchair_plaid", "cushion_ring", "rug", "floor",
]

PLATE = {
    "day": os.path.join(EXP1, "bg_day.png"),
    "morning": os.path.join(EXP1, "bg_morning.png"),
    "evening": os.path.join(EXP1, "bg_evening.png"),
    "night": os.path.join(ROOT, "out", "base-pack", "b4", "plates", "night_empty.png"),
}

CANON = {
    "empty": None,
    "standing": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_standing.png"),
    "sitting": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_sitting.png"),
    "lying": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_lying.png"),
    "sleeping": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_sleeping.png"),
    "day_rest": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "day_rest.png"),
    "day_window": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "day_window.png"),
    "day_sleep_side": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "day_sleep_side.png"),
    "day_door": os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "day_door.png"),
    "day_door_wait": os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "day_door_wait.png"),
    "day_bowls": os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "day_bowls.png"),
    "day_bowls_eat": os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "day_bowls_eat.png"),
    "day_window_sill": os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "day_window_sill.png"),
    "day_standing_toy": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_standing_toy.png"),
    "armchair": os.path.join(ROOT, "out", "armchair-sleep-test", "bookend", "canon", "day_armchair_sleep.png"),
}

NIGHT_CANON = {
    "standing": os.path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon", "night_standing.png"),
    "lying": os.path.join(ROOT, "out", "base-pack", "b5", "bookend", "canon", "night_lying.png"),
    "sleeping": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "night_sleeping.png"),
    "night_rest": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "night_rest.png"),
    "night_sleep_side": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "night_sleep_side.png"),
    "night_sleeping": os.path.join(ROOT, "out", "base-pack", "b4", "bookend-canon", "night_sleeping.png"),
    "night_lying": os.path.join(ROOT, "out", "base-pack", "b5", "bookend-canon", "night_lying.png"),
}

# Subject (dog) segmentation masks that belong to the canons above.  These are
# the "dog/cushion" regions: they keep the canon dog and are excluded from every
# static-room measurement, so a canon grade difference elsewhere cannot leak in.
DOG_MASKS = {
    ("day", "standing"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_day_standing_S18_mask.png"),
    ("day", "sitting"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_day_sitting_S18_c2_mask.png"),
    ("day", "lying"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_day_lying_S18_mask.png"),
    ("day", "sleeping"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_day_sleeping_S18_c3_mask.png"),
    ("night", "standing"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_night_standing_S18__night_c1_mask.png"),
    ("night", "lying"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_night_lying_S18__night_c1_mask.png"),
    ("night", "sleeping"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_night_sleeping_S18_c3__night_c1_mask.png"),
    ("night", "night_sleeping"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_night_sleeping_S18_c3__night_c1_mask.png"),
    ("night", "night_lying"): os.path.join(ROOT, "out", "room-v2", "bases", "masks", "base_night_lying_S18__night_c1_mask.png"),
    ("day", "day_rest"): os.path.join(ROOT, "out", "base-pack", "b4", "work", "masks", "day_rest_v1_composite_mask.png"),
    ("night", "night_rest"): os.path.join(ROOT, "out", "base-pack", "b4", "work", "masks", "night_rest_v1_composite_mask.png"),
    ("day", "day_window"): os.path.join(ROOT, "out", "base-pack", "b4", "work", "masks", "day_window_v1_composite_mask.png"),
    ("day", "day_sleep_side"): os.path.join(ROOT, "out", "base-pack", "b4", "work", "masks", "day_sleep_side_p1_dog_mask.png"),
    ("night", "night_sleep_side"): os.path.join(ROOT, "out", "base-pack", "b4", "work", "masks", "night_sleep_side_p1_dog_mask.png"),
    ("day", "day_door"): os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "masks", "day_door_dog.png"),
    ("day", "day_door_wait"): os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "masks", "day_door_wait_dog.png"),
    ("day", "day_bowls"): os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "masks", "day_bowls_dog.png"),
    ("day", "day_bowls_eat"): os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "masks", "day_bowls_eat_dog.png"),
    ("day", "day_window_sill"): os.path.join(ROOT, "out", "base-pack", "b6", "bookend", "canon", "masks", "day_window_sill_dog.png"),
    ("day", "day_standing_toy"): os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "masks", "day_standing_toy_subject.png"),
}


def dog_mask(phase, pose, dilate_px=10):
    key = ("night", pose) if phase == "night" else ("day", pose)
    path = DOG_MASKS.get(key)
    if not path or not os.path.exists(path):
        return None
    m = np.asarray(Image.open(path).convert("L")) > 127
    return dilate(m, dilate_px)


# Dog bed (cushion inner hole).  The bed plus the dog is the dog/cushion region:
# the canon is kept there and every static-room measurement excludes it, so the
# bed/cushion grade cannot be mistaken for a rug or floor seam.
CUSHION_INNER = (85, 1035, 405, 1228)


def cushion_mask(dilate_px=0):
    x0, y0, x1, y1 = CUSHION_INNER
    m = np.zeros((H, W), bool)
    m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return dilate(m, dilate_px) if dilate_px else m


def safe(name):
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)


def clip_list():
    with open(CLIPS_INPUT, encoding="utf8") as fh:
        data = json.load(fh)
    return [c for c in data["clips"] if c.get("in_manifest")]


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_f32(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def max3(a):
    return np.maximum(a[..., 0], np.maximum(a[..., 1], a[..., 2]))


def dilate(mask, radius):
    if radius <= 0 or not mask.any():
        return mask.copy()
    m = mask.copy()
    for i in range(1, radius + 1):
        m[i:, :] |= mask[:-i, :]
        m[:-i, :] |= mask[i:, :]
        m[:, i:] |= mask[:, :-i]
        m[:, :-i] |= mask[:, i:]
    return m


def blurred_ratio(dst, src, sigma=12.0, lo=0.55, hi=1.8):
    d = Image.fromarray(dst.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    s = Image.fromarray(src.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    r = (np.asarray(d, np.float32) + 1.0) / (np.asarray(s, np.float32) + 1.0)
    return np.clip(r, lo, hi)


def box_blur_mask(mask, radii=6):
    img = Image.fromarray((mask * 255).astype(np.uint8), "L")
    img = img.filter(ImageFilter.GaussianBlur(radii))
    return np.asarray(img, np.float32) / 255.0


def blur_f32(img, sigma=6.0):
    """Separable float blur (3 box passes) for offset fields; PIL F is unsupported."""
    if sigma <= 0:
        return np.asarray(img, np.float32)
    r = max(1, int(round(sigma / 2.0)))

    def box_axis(a, radius, axis):
        x = np.moveaxis(np.asarray(a, np.float32), axis, 0)
        pad = np.concatenate([x[:1]] * radius + [x] + [x[-1:]] * radius, axis=0)
        c = np.cumsum(pad, axis=0, dtype=np.float32)
        c = np.concatenate([np.zeros((1,) + c.shape[1:], np.float32), c], axis=0)
        out = (c[2 * radius + 1:] - c[: -(2 * radius + 1)]) / float(2 * radius + 1)
        return np.moveaxis(out, 0, axis)

    out = np.asarray(img, np.float32)
    for _ in range(3):
        out = box_axis(out, r, 0)
        out = box_axis(out, r, 1)
    return out


def decode_rgb(path, matrix="bt709"):
    cmd = [
        FFMPEG, "-v", "error", "-i", path,
        "-vf", f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=FRAME_BYTES)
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
            raise RuntimeError(f"decode {path}: {err[-800:]}")


def dog_union(path, plate):
    """Swept dog+shadow union (full res) and frame count, colourfix1 method."""
    plate16 = plate[::2, ::2].astype(np.int16)
    union = np.zeros((H // 2, W // 2), bool)
    prev = None
    count = 0
    for frame in decode_rgb(path):
        small = frame[::2, ::2].astype(np.int16)
        res = small - plate16
        med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
        dev = max3(np.abs(res - med))
        dog = dev > DOG_T
        if prev is not None:
            dog |= max3(np.abs(small - prev)) > MOTION_T
        else:
            dog |= max3(np.abs(res)) > DOG_T
        near = dilate(dog, SHADOW_NEAR)
        res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
        dog |= near & ((res_l < -SHADOW_T) | (dev > 10))
        union |= dilate(dog, DOG_DILATE // 2)
        prev = small
        count += 1
    full = np.repeat(np.repeat(union, 2, axis=0), 2, axis=1)
    return full, count


def bookend_weight(t, n):
    if t < RAMP:
        return (RAMP - t) / RAMP
    if t >= n - RAMP:
        return (t - (n - RAMP) + 1) / RAMP
    return 0.0


def start_encoder(out_file, crf=None):
    crf = CRF if crf is None else crf
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", PRESET, "-crf", str(crf),
        "-g", str(GOP), "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        "-x264-params", X264_PARAMS,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", "-an", out_file,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def write_frame(proc, frame):
    proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())


def finish_encoder(proc, out_file, tmp_file):
    proc.stdin.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"encode {out_file}: {err[-800:]}")
    os.replace(tmp_file, out_file)


def zones():
    return {
        z: np.asarray(Image.open(os.path.join(ROOT, "out", "audit", "colour", f"zone_{z}.png")).convert("L")) > 127
        for z in ZONE_ORDER
    }


def zone_means(frame, masks, valid):
    out = {}
    for z in ZONE_ORDER:
        m = valid[z]
        if m is None or not m.any():
            out[z] = None
            continue
        out[z] = frame[m].mean(axis=0).astype(np.float32)
    return out


def phase_ratio(phase):
    if phase in ("morning", "evening"):
        day = load_f32(PLATE["day"])
        return blurred_ratio(load_f32(PLATE[phase]), day)
    return None


def pose_canon(phase, pose, ratio):
    """Canon image (uint8) used by colourfix1 for this pose/phase, or None."""
    if not pose or pose == "empty":
        return None
    if phase == "night":
        src = NIGHT_CANON.get(pose)
        if src is None:
            return None
        return load_rgb(src)
    src = CANON.get(pose)
    if src is None:
        return None
    img = load_f32(src)
    if ratio is not None:
        img = img * ratio
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def anchor_png(phase, pose):
    return os.path.join(EXP2, "anchors", phase, safe(pose) + ".png")


def anchor_json(phase, pose):
    return os.path.join(EXP2, "anchors", phase, safe(pose) + ".json")


def static_png(phase):
    return os.path.join(EXP2, "anchors", safe("static_" + phase) + ".png")
