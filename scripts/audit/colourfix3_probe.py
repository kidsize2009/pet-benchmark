#!/usr/bin/env python
"""Verify that the colourfix3 authored-frame replay reproduces a colourfix2 clip."""
import hashlib
import json
import os
import sys

import numpy as np

import colourfix3_common as C3

STEM = "MK-S-01"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    builds = C3.load_build2()
    rec = builds[STEM]
    clips = {c["stem"]: c for c in C3.clip_list()}
    c = clips[STEM]
    phase = c["phase"]
    n = int(c["frames"])
    static = C3.load_static(STEM)
    masks = C3.zones()
    dog_cache = {}
    off_img, usable, dog_s, dog_e = C3.offset_map_for(rec, static, masks, dog_cache)
    a_s = C3.anchor_for(phase, c.get("poseStart"), {})
    a_e = C3.anchor_for(phase, c.get("poseEnd"), {})

    tmp = os.path.join(C3.WORK3, "probe.mp4")
    os.makedirs(C3.WORK3, exist_ok=True)
    proc = C3.start_encoder(tmp, 18, "chroma-qp-offset=-9:aq-mode=3")
    t = 0
    for frame in C3.C2.decode_rgb(c["path"]):
        f = frame.astype(np.float32) + off_img
        np.clip(f, 0, 255, out=f)
        w = C3.C2.bookend_weight(t, n)
        if w > 0:
            tgt = a_s if t < C3.RAMP else a_e
            f = f * (1.0 - w) + tgt * w
        out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        C3.C2.write_frame(proc, out)
        t += 1
    C3.finish_encoder(proc, tmp, tmp)
    ref = os.path.join(C3.EXP2, "clips", STEM + ".mp4")
    print("frames", t, "expected", n)
    print("size", os.path.getsize(tmp), os.path.getsize(ref))
    print("md5", md5(tmp), md5(ref))
    print("equal", md5(tmp) == md5(ref))


if __name__ == "__main__":
    main()
