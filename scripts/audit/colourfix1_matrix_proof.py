#!/usr/bin/env python
"""Evidence for the BT.601-under-BT.709 finding.

1. Controlled RGB -> H.264 test with the exact legacy filter (format=yuv420p)
   and with an explicit BT.709 scale. Decode each with BT.601 and BT.709.
2. The shipped b4/b5/b6/b7 finals plus a raw Seedance output: tags and wall
   offsets vs the day plate under both decodes.
3. Lossless re-tag check: shipped clip decoded as BT.601 before and after the
   h264_metadata re-tag is bit-identical.

Writes out/exp/colourfix1/matrix_proof.json.
"""
import json
import os
import subprocess

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "out", "exp", "colourfix1")
WORK = os.path.join(ROOT, "out", "exp", "_work")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
SHIPPED = r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
RAW = os.path.join(ROOT, "out", "base-pack", "b7", "retakes", "raw", "MK-R-09.mp4")
W, H = 720, 1280
ZONES = ["wall_left", "wall_right", "door"]


def decode(path, matrix):
    vf = f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24"
    p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vsync", "0", "-vf", vf,
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    a = np.frombuffer(p.stdout, np.uint8)
    n = len(a) // (W * H * 3)
    return a[: n * W * H * 3].reshape(n, H, W, 3)


def zone_table(frames, plate, masks):
    fr = frames[::8].astype(np.float32)
    out = {}
    for z in ZONES:
        m = masks[z]
        out[z] = [round(float(v), 3) for v in (fr[:, m, :].mean(axis=1).mean(axis=0) - plate[m].mean(axis=0))]
    return out


def main():
    os.makedirs(WORK, exist_ok=True)
    # 1. controlled test
    cols = [(32, 32, 32), (128, 128, 128), (235, 235, 235), (200, 60, 60),
            (60, 180, 60), (60, 80, 200), (190, 150, 90), (90, 150, 190),
            (220, 120, 40), (30, 140, 90)]
    a = np.zeros((H, W, 3), np.uint8)
    bw = W // len(cols)
    for i, c in enumerate(cols):
        a[:, i * bw:(i + 1) * bw] = c
    src_png = os.path.join(WORK, "_matrix_src.png")
    Image.fromarray(a).save(src_png)
    pipe = os.path.join(WORK, "_pipe.mp4")
    explicit = os.path.join(WORK, "_explicit709.mp4")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", src_png, "-t", "0.05",
                    "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                    "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv", "-an", pipe], check=True)
    subprocess.run([FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", src_png, "-t", "0.05",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-g", "9999",
                    "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    "-an", explicit], check=True)

    def patch_means(path, matrix):
        f = decode(path, matrix)[0].astype(np.float32)
        return [[round(float(f[:, i * bw:(i + 1) * bw].reshape(-1, 3).mean(0)[ch]), 2) for ch in range(3)]
                for i in range(len(cols))]

    controlled = {
        "source_rgb": [list(c) for c in cols],
        "legacy_pipe_decode_601": patch_means(pipe, "bt601"),
        "legacy_pipe_decode_709": patch_means(pipe, "bt709"),
        "explicit709_decode_601": patch_means(explicit, "bt601"),
        "explicit709_decode_709": patch_means(explicit, "bt709"),
    }

    # 2. real clips
    plate = np.asarray(Image.open(os.path.join(SHIPPED, "bg_day.png")).convert("RGB")).astype(np.float32)
    masks = {}
    for z in ZONES:
        masks[z] = np.asarray(Image.open(os.path.join(ROOT, "out", "audit", "colour", f"zone_{z}.png")).convert("L")) > 127
    clips = {
        "b4_MK-E-01": os.path.join(SHIPPED, "clips", "MK-E-01.mp4"),
        "b5_MK-S-33": os.path.join(SHIPPED, "clips", "MK-S-33.mp4"),
        "b6_MK-S-41": os.path.join(SHIPPED, "clips", "MK-S-41.mp4"),
        "b7_MK-S-17": os.path.join(SHIPPED, "clips", "MK-S-17.mp4"),
    }
    real = {}
    for name, path in clips.items():
        real[name] = {
            "601": zone_table(decode(path, "bt601"), plate, masks),
            "709": zone_table(decode(path, "bt709"), plate, masks),
        }
    raw = {"path": os.path.relpath(RAW, ROOT).replace("\\", "/"), "tags": "unknown/unknown/unknown/unknown"}
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=color_range,color_space,color_transfer,color_primaries",
                        "-of", "default=noprint_wrappers=1", RAW], capture_output=True, text=True)
    raw["probe"] = p.stdout.strip().splitlines()

    # 3. lossless retag check
    src = os.path.join(SHIPPED, "clips", "MK-S-17.mp4")
    tmp = os.path.join(WORK, "_retag_check.mp4")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", src, "-map", "0", "-c", "copy",
                    "-bsf:v", "h264_metadata=matrix_coefficients=6:transfer_characteristics=1:colour_primaries=1:video_full_range_flag=0",
                    "-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", tmp], check=True)
    old = decode(src, "smpte170m")[:5].astype(np.int16)
    new = decode(tmp, "smpte170m")[:5].astype(np.int16)
    lossless = {"max_abs_diff": int(np.abs(old - new).max()), "mean_abs_diff": float(np.abs(old - new).mean())}
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=color_range,color_space,color_transfer,color_primaries",
                            "-of", "default=noprint_wrappers=1", tmp], capture_output=True, text=True)

    result = {
        "encoder_commands": {
            "export_mikki_room_v2.mjs": "-vf format=yuv420p (legacy: no explicit out_color_matrix) -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv",
            "bookend.mjs": "-vf [scale WxH,]format=yuv420p (legacy) -colorspace bt709 ...",
            "build_phone_loops.mjs": "-vf format=yuv420p (legacy) -colorspace bt709 ...",
            "b7_bookend_v2.py": "-pix_fmt yuv420p, no colour tags at all (-> MK-R-06/09/10 untagged)",
            "b7_zonelock.py": "-pix_fmt yuv420p, no colour tags",
            "fixed_filter": "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p plus bt709/tv tags",
        },
        "controlled": controlled,
        "real_clips": real,
        "raw_seedance": raw,
        "lossless_retag": {"check": lossless, "tags": probe.stdout.strip().splitlines(),
                           "bsf": "h264_metadata=matrix_coefficients=6:transfer_characteristics=1:colour_primaries=1:video_full_range_flag=0"},
    }
    with open(os.path.join(OUT, "matrix_proof.json"), "w", encoding="utf8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
