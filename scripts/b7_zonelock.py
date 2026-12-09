#!/usr/bin/env python
"""b7 retakes static-zone lock (zero-cost).

For each cut-raw clip: build an empty-room background from the first/last frames
(lerp), detect the dog + shadow by background difference, then replace the
armchair+plaid and cushion zones with day_empty pixels wherever the dog mask
(dilated 6 px + shadow) is absent, with an 8 px feather. The dog and its shadow
are kept from the raw frame. No paid calls.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "out", "base-pack", "b7", "retakes")
WD = os.path.join(BASE, "work", "zonelock")
OUT = os.path.join(BASE, "cut-locked")
DAY_EMPTY = os.path.join(BASE, "bookend", "canon", "day_empty.png")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
W, H = 720, 1280
FPS = 24
IDS = ["MK-R-06", "MK-R-09", "MK-R-10"]
DIFF_THRESHOLD = 40
SHADOW_DARK = 12
DOG_DILATE = 6
FEATHER = 8
# Core zones (partition for metrics) and feathered lock rectangles (margin 8 px
# outside the core on the top/right; left/bottom are frame edges).
ZONES = {
    "armchair_plaid": {"core": (60, 750, 600, 1020), "lock": (0, 742, 608, 1020)},
    "cushion": {"core": (20, 1020, 520, 1235), "lock": (0, 1012, 548, 1245)},
}


def luma(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def boxmean(x, k):
    """Mean over a (k+1)x(k+1) window, edge-clamped (integral image)."""
    x = x.astype(np.float32, copy=False)
    ii = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    yy = np.arange(H)
    xx = np.arange(W)
    y0 = np.clip(yy - k, 0, H)
    x0 = np.clip(xx - k, 0, W)
    s = (
        ii[np.ix_(yy + 1, xx + 1)]
        - ii[np.ix_(y0, xx + 1)]
        - ii[np.ix_(yy + 1, x0)]
        + ii[np.ix_(y0, x0)]
    )
    return s / np.maximum((yy - y0 + 1)[:, None] * (xx - x0 + 1)[None, :], 1)


def erode(m, r):
    return boxmean(m, 2 * r) >= 0.999


def dilate(m, r):
    return boxmean(m, 2 * r) > 0.0


def feather_rect(x0, y0, x1, y1, ramp=FEATHER):
    """1 inside, linear ramp to 0 over `ramp` px at the top and right edges."""
    a = np.zeros((H, W), np.float32)
    a[y0:y1, x0:x1] = 1.0
    for i in range(ramp):
        a[y0 + i, x0:x1] = np.minimum(a[y0 + i, x0:x1], (i + 1) / ramp)
        a[y0:y1, x1 - 1 - i] = np.minimum(a[y0:y1, x1 - 1 - i], (i + 1) / ramp)
    return a


def feather_mask(m, ramp=FEATHER):
    """0 inside m, linear ramp to 1 over `ramp` px outside m."""
    a = np.ones((H, W), np.float32)
    a[m] = 0.0
    grow = m.copy()
    for k in range(1, ramp + 1):
        nxt = dilate(grow, 1)
        ring = nxt & ~grow
        a[ring] = np.minimum(a[ring], k / (ramp + 1.0))
        grow = nxt
    return a


def load_png(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def decode_rgb(path, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) == 0:
        os.remove(out_path)
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", out_path],
        check=True,
    )


def encode_rgb(frames, out_path):
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-g", "9999", "-sc_threshold", "0",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")


def main():
    os.makedirs(WD, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    plate = load_png(DAY_EMPTY)
    plate_l = luma(plate)

    # Constant feathered zone alpha (max of the two lock rectangles).
    zone_alpha = np.zeros((H, W), np.float32)
    for spec in ZONES.values():
        x0, y0, x1, y1 = spec["lock"]
        zone_alpha = np.maximum(zone_alpha, feather_rect(x0, y0, x1, y1))

    report = {"params": {
        "diff_threshold": DIFF_THRESHOLD,
        "shadow_dark": SHADOW_DARK,
        "dog_dilate": DOG_DILATE,
        "feather": FEATHER,
        "zones": ZONES,
        "plate": os.path.relpath(DAY_EMPTY, ROOT).replace("\\", "/"),
    }, "clips": {}}

    for cid in IDS:
        raw_rgb = os.path.join(WD, f"{cid}.rgb")
        if not os.path.exists(raw_rgb):
            decode_rgb(os.path.join(BASE, "cut-raw", f"{cid}.mp4"), raw_rgb)
        mm = np.memmap(raw_rgb, dtype=np.uint8, mode="r").reshape(-1, H, W, 3)
        n = mm.shape[0]
        first = mm[0].astype(np.float32)
        last = mm[-1].astype(np.float32)
        frames_out = []
        clip_metrics = {
            "frames": int(n),
            "mask_px": [], "halo_mae": [], "zone_edge_mae": [],
            "shadow_ring_mae": [], "dog_keep_max": [],
        }
        # Zone-edge band (8 px around the lock boundary) and shadow ring stats
        # are measured per frame against the raw.
        boundary = np.zeros((H, W), np.float32)
        for spec in ZONES.values():
            x0, y0, x1, y1 = spec["lock"]
            boundary[max(0, y0 - 4):y0 + 4, x0:x1] = 1
            boundary[y0:y1, max(0, x1 - 4):x1 + 4] = 1

        for t in range(n):
            alpha = t / max(1, n - 1)
            bg = first * (1.0 - alpha) + last * alpha
            frame = mm[t].astype(np.float32)
            diff = np.abs(frame - bg).max(2)
            m = (diff > DIFF_THRESHOLD) & (np.arange(H)[:, None] > 740)
            # remove specks: open 2, close 2
            m = erode(m, 2)
            m = dilate(m, 2)
            # shadow: darker than the empty background, near the dog
            shadow = (luma(frame) < luma(bg) - SHADOW_DARK)
            shadow &= dilate(m, 30) & (np.arange(H)[:, None] > 740)
            fg = m | shadow
            fg_d = dilate(fg, DOG_DILATE)
            alpha_f = feather_mask(fg_d)

            a = zone_alpha * alpha_f  # 0 on dog/shadow, 1 in static zone
            a3 = a[..., None]
            out = frame * (1.0 - a3) + plate * a3

            # metrics
            halo = dilate(fg_d, 6) & ~fg_d & (zone_alpha > 0.5)
            shadow_ring = shadow & ~fg_d
            clip_metrics["mask_px"].append(int(fg_d.sum()))
            clip_metrics["halo_mae"].append(float(np.abs(out - frame)[halo].mean()) if halo.any() else 0.0)
            band = boundary > 0
            clip_metrics["zone_edge_mae"].append(float(np.abs(out - frame)[band].mean()) if band.any() else 0.0)
            clip_metrics["shadow_ring_mae"].append(
                float(np.abs(out - frame)[shadow_ring].mean()) if shadow_ring.any() else 0.0
            )
            clip_metrics["dog_keep_max"].append(float(np.abs(out - frame)[fg_d].max()) if fg_d.any() else 0.0)

            frames_out.append(np.clip(np.rint(out), 0, 255).astype(np.uint8))
            if t in (0, n // 2, n - 1):
                Image.fromarray(frames_out[-1]).save(os.path.join(WD, f"{cid}_locked_{t}.png"))
                Image.fromarray((fg_d * 255).astype(np.uint8)).save(os.path.join(WD, f"{cid}_fg_{t}.png"))

        out_path = os.path.join(OUT, f"{cid}.mp4")
        encode_rgb(frames_out, out_path)
        for key in clip_metrics:
            if isinstance(clip_metrics[key], list) and clip_metrics[key]:
                arr = np.asarray(clip_metrics[key], dtype=np.float64)
                clip_metrics[key] = {
                    "mean": round(float(arr.mean()), 4),
                    "max": round(float(arr.max()), 4),
                    "p95": round(float(np.percentile(arr, 95)), 4),
                }
        clip_metrics["output"] = os.path.relpath(out_path, ROOT).replace("\\", "/")
        report["clips"][cid] = clip_metrics
        print(f"{cid}: {n} frames -> {out_path}")
        del mm

    with open(os.path.join(WD, "zone_lock_metrics.json"), "w", encoding="utf8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
