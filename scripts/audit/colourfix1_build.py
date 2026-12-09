#!/usr/bin/env python
"""Build the colourfix1 pack (only under out/exp/colourfix1).

For every day base clip:
  * decode the retagged BT.601 stream as RGB,
  * detect the dog + shadow per frame and union it,
  * fit one low-frequency per-channel gain map against the shared day plate
    (rule-23 style: 6x10 cells, median ratio, smooth upsample, clamp) plus a
    separate window-glass gain,
  * apply the gain, then re-encode with explicit BT.709 coefficients and tags,
  * regenerate every manifest-referenced __morning/__evening copy from the
    corrected day frames with one shared day-plate -> phase-plate grade,
  * bookend the first/last 4 frames to the shared per-pose canon.
Night clips MK-S-05 and MK-S-12 are re-bookended to the night canons;
all other night clips were already fixed losslessly by re-tagging.

Run from the repository root:
  python scripts/audit/colourfix1_build.py [--only NAME[,NAME]] [--force]
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2")
CLIPS = os.path.join(EXP, "clips")
WORK = os.path.join(ROOT, "out", "exp", "_work", "colourfix1")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
CLIPS_INPUT = os.path.join(ROOT, "out", "audit", "colour", "clips_input.json")

W, H = 720, 1280
FRAME_BYTES = W * H * 3
FPS = 24
PLATE = {
    "day": os.path.join(EXP, "bg_day.png"),
    "morning": os.path.join(EXP, "bg_morning.png"),
    "evening": os.path.join(EXP, "bg_evening.png"),
    "night": os.path.join(ROOT, "out", "base-pack", "b4", "plates", "night_empty.png"),
}
CANON = {
    "empty": os.path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon", "day_empty.png"),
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

DOG_T = 22
MOTION_T = 18
SHADOW_T = 6
SHADOW_NEAR = 15
DOG_DILATE = 8
RAMP = 4
GAIN_MIN, GAIN_MAX = 0.85, 1.18
GRID_C, GRID_R = 6, 10

ZONE_ORDER = ["wall_left", "wall_right", "window", "door", "armchair_plaid", "cushion_ring", "rug", "floor"]
# Denoise every static zone (outside the dog) for the flicker clips. The first
# pass targeted only the zone that was worst in the shipped audit; the flicker
# then showed up in cushion_ring, so the second pass covers all zones.
FLICKER = {
    stem: list(ZONE_ORDER)
    for stem in ("MK-S-16b", "MK-S-16c", "MK-S-16d", "MK-S-17b", "MK-S-17d")
}
NIGHT_BOOKEND = {"MK-S-05", "MK-S-12"}


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_f32(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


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


def decode_and_stats(src, n, plate):
    raw = os.path.join(WORK, os.path.basename(src) + ".raw")
    vf = "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:out_color_matrix=smpte170m,format=rgb24"
    proc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-i", src, "-vsync", "0", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    small_plate = plate[::2, ::2].astype(np.int16)
    union = np.zeros((H // 2, W // 2), bool)
    sums = np.zeros((H, W, 3), np.float32)
    samples = 0
    prev = None
    count = 0
    with open(raw, "wb") as fh:
        while True:
            chunk = proc.stdout.read(FRAME_BYTES)
            if len(chunk) < FRAME_BYTES:
                break
            fh.write(chunk)
            frame = np.frombuffer(chunk, np.uint8).reshape(H, W, 3)
            if count % 2 == 0:
                sums += frame.astype(np.float32)
                samples += 1
            small = frame[::2, ::2].astype(np.int16)
            res = small - small_plate
            med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
            dev = np.max(np.abs(res - med), axis=2)
            dog = dev > DOG_T
            if prev is not None:
                dog |= np.max(np.abs(small - prev), axis=2) > MOTION_T
            else:
                dog |= np.max(np.abs(res), axis=2) > DOG_T
            near = dilate(dog, SHADOW_NEAR)
            res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
            dog |= near & ((res_l < -SHADOW_T) | (dev > 10))
            union |= dilate(dog, DOG_DILATE // 2)
            prev = small
            count += 1
    proc.stdout.close()
    err = proc.stderr.read().decode("utf8", "replace")
    proc.stderr.close()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"decode {src}: {err[-800:]}")
    if count != n:
        raise RuntimeError(f"{src}: decoded {count} frames, expected {n}")
    full_union = np.repeat(np.repeat(union, 2, axis=0), 2, axis=1)
    return raw, full_union, sums, samples


def compute_gain(sums, samples, union, plate, window_mask):
    static = ~union
    clip_mean = sums / max(1, samples)
    usable = static & (clip_mean.max(axis=2) > 8.0)
    ratio = np.ones((H, W, 3), np.float32)
    valid = usable[:, :, None] & (clip_mean > 1.0)
    ratio[valid] = plate[valid] / clip_mean[valid]
    grid = np.ones((GRID_R, GRID_C, 3), np.float32)
    cell_px = []
    for r in range(GRID_R):
        y0, y1 = r * H // GRID_R, (r + 1) * H // GRID_R
        for c in range(GRID_C):
            x0, x1 = c * W // GRID_C, (c + 1) * W // GRID_C
            m = usable[y0:y1, x0:x1] & ~window_mask[y0:y1, x0:x1]
            m = m[::2, ::2]
            if m.sum() < 100:
                cell_px.append(0)
                continue
            vals = ratio[y0:y1, x0:x1][::2, ::2][m]
            grid[r, c] = np.median(vals, axis=0)
            cell_px.append(int(m.sum()))
    glob = np.median(ratio[usable], axis=0)
    for r in range(GRID_R):
        for c in range(GRID_C):
            if not np.all(np.isfinite(grid[r, c])) or cell_px[r * GRID_C + c] == 0:
                grid[r, c] = glob
    grid = np.clip(grid, GAIN_MIN, GAIN_MAX)

    up = np.empty((H, W, 3), np.float32)
    for ch in range(3):
        im = Image.fromarray(np.ascontiguousarray(grid[..., ch]), mode="F")
        up[..., ch] = np.asarray(im.resize((W, H), Image.BICUBIC), np.float32)

    wm = usable & window_mask
    if wm.sum() > 500:
        wg = np.clip(np.median(ratio[wm], axis=0), GAIN_MIN, GAIN_MAX)
    else:
        wg = glob
    alpha = box_blur_mask(window_mask, 8)[..., None]
    gain = up * (1.0 - alpha) + wg[None, None, :] * alpha
    gain = np.clip(gain, GAIN_MIN, GAIN_MAX)
    summary = {
        "grid": [[[round(float(v), 5) for v in grid[r, c]] for c in range(GRID_C)] for r in range(GRID_R)],
        "window_gain": [round(float(v), 5) for v in wg],
        "gain_min": [round(float(v), 4) for v in gain.reshape(-1, 3).min(0)],
        "gain_max": [round(float(v), 4) for v in gain.reshape(-1, 3).max(0)],
        "static_px": int(static.sum()),
        "samples": int(samples),
    }
    return gain, summary


def start_encoder(out_file, crf=18):
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", "-an", out_file,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc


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


def blend(frame, canon, weight):
    return np.clip(np.rint(frame.astype(np.float32) * (1.0 - weight) + canon * weight), 0, 255).astype(np.uint8)


def bookend_weight(t, n):
    if t < RAMP:
        return (RAMP - t) / RAMP
    if t >= n - RAMP:
        return (t - (n - RAMP) + 1) / RAMP
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)

    meta = {c["stem"]: c for c in json.load(open(CLIPS_INPUT, encoding="utf8"))["clips"]}
    ref = {}
    for c in meta.values():
        base = re.sub(r"__(morning|evening|night)$", "", c["stem"])
        ref.setdefault(base, {})[c["phase"]] = bool(c["in_manifest"])

    day_plate = load_f32(PLATE["day"])
    phase_ratio = {
        "morning": blurred_ratio(load_f32(PLATE["morning"]), day_plate),
        "evening": blurred_ratio(load_f32(PLATE["evening"]), day_plate),
    }
    phase_plate = {p: load_f32(PLATE[p]) for p in ("morning", "evening")}
    window_mask = np.asarray(Image.open(os.path.join(ROOT, "out", "audit", "colour", "zone_window.png")).convert("L")) > 127
    zone_mask = {
        z: np.asarray(Image.open(os.path.join(ROOT, "out", "audit", "colour", f"zone_{z}.png")).convert("L")) > 127
        for z in ZONE_ORDER
    }

    jobs = []
    only = set(x.strip() for x in args.only.split(",")) if args.only else None
    for stem, c in sorted(meta.items()):
        if re.search(r"__(morning|evening|night)$", stem):
            continue
        if c["phase"] not in ("day", "night"):
            continue
        if c["phase"] == "night" and stem not in NIGHT_BOOKEND and not (only and stem in only):
            continue
        if only and stem not in only:
            continue
        if not os.path.exists(os.path.join(CLIPS, stem + ".mp4")):
            continue
        jobs.append((stem, c))
    if args.limit:
        jobs = jobs[:args.limit]

    print(f"{len(jobs)} base clips to process", flush=True)
    report = {}
    for idx, (stem, c) in enumerate(jobs, 1):
        marker = os.path.join(WORK, stem + ".json")
        if os.path.exists(marker) and not args.force:
            report[stem] = json.load(open(marker, encoding="utf8"))
            print(f"[{idx}/{len(jobs)}] {stem} cached", flush=True)
            continue
        t0 = time.time()
        src = os.path.join(CLIPS, stem + ".mp4")
        n = int(c["frames"])
        if c["phase"] == "day":
            raw, union, sums, samples = decode_and_stats(src, n, day_plate)
            gain, gain_summary = compute_gain(sums, samples, union, day_plate, window_mask)
            # corrected memmap
            corr = os.path.join(WORK, stem + ".corrected.raw")
            with open(raw, "rb") as fi, open(corr, "wb") as fo:
                for t in range(n):
                    b = fi.read(FRAME_BYTES)
                    f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
                    out = np.clip(np.rint(f.astype(np.float32) * gain), 0, 255).astype(np.uint8)
                    fo.write(out.tobytes())
            mm = np.memmap(corr, dtype=np.uint8, mode="r").reshape(n, H, W, 3)

            start_canon = CANON.get(c.get("poseStart") or "")
            end_canon = CANON.get(c.get("poseEnd") or "")
            start = load_f32(start_canon) if start_canon else None
            end = load_f32(end_canon) if end_canon else None

            # flicker masks (static zones outside the dog)
            flick = []
            for z in FLICKER.get(stem, []):
                flick.append(box_blur_mask(zone_mask[z] & ~union, 4)[..., None])
            flick = np.maximum.reduce(flick) if flick else None

            tmp = os.path.join(WORK, stem + ".day.tmp.mp4")
            enc = start_encoder(tmp)
            for t in range(n):
                frame = mm[t].astype(np.float32)
                if flick is not None:
                    idx0 = max(0, t - 1)
                    idx1 = min(n - 1, t + 1)
                    den = 0.25 * mm[idx0].astype(np.float32) + 0.5 * frame + 0.25 * mm[idx1].astype(np.float32)
                    frame = frame * (1.0 - flick) + den * flick
                w = bookend_weight(t, n)
                if w > 0:
                    if t < RAMP and start is not None:
                        frame = frame * (1.0 - w) + start * w
                    elif t >= n - RAMP and end is not None:
                        frame = frame * (1.0 - w) + end * w
                write_frame(enc, np.clip(np.rint(frame), 0, 255).astype(np.uint8))
            finish_encoder(enc, src, tmp)

            copies = {}
            for phase in ("morning", "evening"):
                if not ref.get(stem, {}).get(phase):
                    continue
                target = os.path.join(CLIPS, f"{stem}__{phase}.mp4")
                if not os.path.exists(target):
                    continue
                ratio = phase_ratio[phase]
                if start is not None:
                    p_start = (start * ratio) if (c.get("poseStart") != "empty") else phase_plate[phase]
                else:
                    p_start = None
                if end is not None:
                    p_end = (end * ratio) if (c.get("poseEnd") != "empty") else phase_plate[phase]
                else:
                    p_end = None
                tmp = os.path.join(WORK, f"{stem}__{phase}.tmp.mp4")
                enc = start_encoder(tmp)
                for t in range(n):
                    frame = mm[t].astype(np.float32) * ratio
                    w = bookend_weight(t, n)
                    if w > 0:
                        if t < RAMP and p_start is not None:
                            frame = frame * (1.0 - w) + p_start * w
                        elif t >= n - RAMP and p_end is not None:
                            frame = frame * (1.0 - w) + p_end * w
                    write_frame(enc, np.clip(np.rint(frame), 0, 255).astype(np.uint8))
                finish_encoder(enc, target, tmp)
                copies[phase] = os.path.relpath(target, ROOT).replace("\\", "/")
            mm._mmap.close()
            del mm
            for p in (raw, corr):
                if os.path.exists(p):
                    os.remove(p)
            rec = {
                "stem": stem,
                "phase": "day",
                "frames": n,
                "poseStart": c.get("poseStart"),
                "poseEnd": c.get("poseEnd"),
                "gain": gain_summary,
                "bookend_start": bool(start is not None),
                "bookend_end": bool(end is not None),
                "flicker_denoise": FLICKER.get(stem, []),
                "copies": copies,
                "seconds": round(time.time() - t0, 1),
            }
        else:
            # night re-bookend
            raw = os.path.join(WORK, stem + ".raw")
            vf = "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:out_color_matrix=smpte170m,format=rgb24"
            subprocess.run([FFMPEG, "-y", "-v", "error", "-i", src, "-vsync", "0", "-vf", vf,
                            "-f", "rawvideo", "-pix_fmt", "rgb24", raw], check=True)
            mm = np.memmap(raw, dtype=np.uint8, mode="r").reshape(-1, H, W, 3)
            if mm.shape[0] != n:
                raise RuntimeError(f"{src}: {mm.shape[0]} frames, expected {n}")
            start = load_f32(NIGHT_CANON[c.get("poseStart")])
            end = load_f32(NIGHT_CANON[c.get("poseEnd")])
            tmp = os.path.join(WORK, stem + ".night.tmp.mp4")
            enc = start_encoder(tmp)
            for t in range(n):
                frame = mm[t].astype(np.float32)
                w = bookend_weight(t, n)
                if w > 0:
                    if t < RAMP:
                        frame = frame * (1.0 - w) + start * w
                    else:
                        frame = frame * (1.0 - w) + end * w
                write_frame(enc, np.clip(np.rint(frame), 0, 255).astype(np.uint8))
            finish_encoder(enc, src, tmp)
            mm._mmap.close()
            del mm
            if os.path.exists(raw):
                os.remove(raw)
            rec = {
                "stem": stem, "phase": "night", "frames": n,
                "poseStart": c.get("poseStart"), "poseEnd": c.get("poseEnd"),
                "bookend_start": True, "bookend_end": True,
                "seconds": round(time.time() - t0, 1),
            }
        with open(marker, "w", encoding="utf8") as fh:
            json.dump(rec, fh, indent=2)
        report[stem] = rec
        print(f"[{idx}/{len(jobs)}] {stem} ok {rec['seconds']}s", flush=True)

    out = os.path.join(ROOT, "out", "exp", "colourfix1", "build.json")
    with open(out, "w", encoding="utf8") as fh:
        json.dump({"clips": report, "phase_ratio": {
            p: {"min": [round(float(v), 4) for v in phase_ratio[p].reshape(-1, 3).min(0)],
                "max": [round(float(v), 4) for v in phase_ratio[p].reshape(-1, 3).max(0)]}
            for p in phase_ratio}, "flicker": FLICKER, "night_bookend": sorted(NIGHT_BOOKEND)}, fh, indent=2)
    print("done", out)


if __name__ == "__main__":
    main()
