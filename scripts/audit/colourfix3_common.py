#!/usr/bin/env python
"""Shared paths and helpers for the colourfix3 delivery-size pass."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import colourfix2_common as C2
import colourfix2_build as B2

ROOT = C2.ROOT
EXP1 = C2.EXP1
EXP2 = C2.EXP2
EXP3 = os.path.join(ROOT, "out", "exp", "colourfix3", "mikki_room_v2")
WORK2 = C2.WORK
WORK3 = os.path.join(ROOT, "out", "exp", "_work", "colourfix3")
CLIPS_INPUT = C2.CLIPS_INPUT
W, H = C2.W, C2.H
FRAME_BYTES = C2.FRAME_BYTES
FPS = C2.FPS
RAMP = C2.RAMP
BODY = C2.BODY
ZONE_ORDER = C2.ZONE_ORDER

BUILD2 = os.path.join(ROOT, "out", "exp", "colourfix2", "build.json")


def load_build2():
    with open(BUILD2, encoding="utf8") as fh:
        return json.load(fh)["clips"]


def clip_list():
    return C2.clip_list()


def load_static(stem):
    return B2.load_static(stem)


def load_rgb(path):
    return C2.load_rgb(path)


def load_f32(path):
    return C2.load_f32(path)


def zones():
    return C2.zones()


def dog_for(phase, pose, cache):
    key = (phase, pose or "empty")
    if key not in cache:
        cache[key] = B2.pose_dog_mask(phase, pose)
    return cache[key]


def anchor_for(phase, pose, cache):
    key = (phase, pose or "empty")
    if key not in cache:
        path = C2.anchor_png(phase, pose)
        if not os.path.exists(path):
            path = C2.static_png(phase)
        cache[key] = C2.load_f32(path)
    return cache[key]


def offset_map_for(rec, static, masks, dog_cache):
    pose_s = rec.get("poseStart") or "empty"
    pose_e = rec.get("poseEnd") or "empty"
    phase = rec["phase"]
    dog_s = dog_for(phase, pose_s, dog_cache)
    dog_e = dog_for(phase, pose_e, dog_cache)
    usable = {z: (masks[z] & static & ~(dog_s | dog_e)) for z in ZONE_ORDER}
    offsets = {z: np.asarray(rec["offset_zone"][z], np.float32) for z in ZONE_ORDER}
    return B2.build_offset_map(offsets, usable, static), usable, dog_s, dog_e


def body_sample(n):
    return B2.body_sample(n)


def start_encoder(out_file, crf, x264_params, preset="medium"):
    cmd = [
        C2.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-g", str(C2.GOP), "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        "-x264-params", x264_params,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", "-an", out_file,
    ]
    return C2.subprocess.Popen(cmd, stdin=C2.subprocess.PIPE, stderr=C2.subprocess.PIPE)


def finish_encoder(proc, out_file, tmp_file):
    return C2.finish_encoder(proc, out_file, tmp_file)


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        json.dump(data, fh, indent=2)
