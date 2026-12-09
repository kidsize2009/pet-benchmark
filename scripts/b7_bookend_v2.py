#!/usr/bin/env python
"""b7 bookend-v2: 8-frame linear ramp to day_empty on the zoned-locked cuts."""
import json
import os
import subprocess

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "out", "base-pack", "b7", "retakes")
WD = os.path.join(BASE, "work", "zonelock")
SRC = os.path.join(BASE, "cut-locked")
OUT = os.path.join(BASE, "bookend-v2")
DAY_EMPTY = os.path.join(BASE, "bookend", "canon", "day_empty.png")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
W, H = 720, 1280
FPS = 24
RAMP = 8
IDS = ["MK-R-06", "MK-R-09", "MK-R-10"]


def decode(path, out_path):
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", out_path],
        check=True,
    )


def encode(frames, out_path):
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
    os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "canon"), exist_ok=True)
    Image.open(DAY_EMPTY).save(os.path.join(OUT, "canon", "day_empty.png"))
    plate = np.asarray(Image.open(DAY_EMPTY).convert("RGB")).astype(np.float32)
    report = {"ramp_frames": RAMP, "plate": os.path.relpath(DAY_EMPTY, ROOT).replace("\\", "/"), "clips": {}}
    for cid in IDS:
        raw_path = os.path.join(WD, f"{cid}_locked.rgb")
        decode(os.path.join(SRC, f"{cid}.mp4"), raw_path)
        mm = np.memmap(raw_path, dtype=np.uint8, mode="r").reshape(-1, H, W, 3)
        n = mm.shape[0]
        frames = []
        ramp_frames = []
        for i in range(n):
            frame = mm[i].astype(np.float32)
            w = None
            if i < RAMP:
                w = (RAMP - i) / RAMP
                ramp_frames.append(i)
            elif i >= n - RAMP:
                w = (i - (n - RAMP) + 1) / RAMP
                ramp_frames.append(i)
            if w is None:
                out = frame
            else:
                out = frame * (1.0 - w) + plate * w
            frames.append(np.clip(np.rint(out), 0, 255).astype(np.uint8))
        out_path = os.path.join(OUT, "clips", f"{cid}.mp4")
        encode(frames, out_path)
        # seampoint check: source-level MAE of frame0/last vs plate in zones
        z = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in [(60, 750, 600, 1020), (20, 1020, 520, 1235)]:
            z[y0:y1, x0:x1] = True
        report["clips"][cid] = {
            "frames": int(n),
            "ramp_frames": int(RAMP),
            "first_vs_plate_zone_mae": round(float(np.abs(frames[0].astype(np.float32) - plate)[z].mean()), 4),
            "last_vs_plate_zone_mae": round(float(np.abs(frames[-1].astype(np.float32) - plate)[z].mean()), 4),
            "first_vs_plate_full_mae": round(float(np.abs(frames[0].astype(np.float32) - plate).mean()), 4),
            "last_vs_plate_full_mae": round(float(np.abs(frames[-1].astype(np.float32) - plate).mean()), 4),
            "output": os.path.relpath(out_path, ROOT).replace("\\", "/"),
        }
        print(f"{cid}: {n} frames, ramp {RAMP} -> {out_path}")
        del mm
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
