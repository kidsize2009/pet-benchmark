#!/usr/bin/env python
"""Blind phone-check loops: colourfix2 vs chosen vs next-cheaper encode."""
import argparse
import csv
import json
import os
import random
import subprocess

import numpy as np

import colourfix3_common as C3

CLIPS = ["MK-S-01", "MK-S-08", "MK-G-08", "MK-V-01", "MK-S-28__evening"]
CHOSEN = (-9, 20)
CHEAPER = (-6, 20)
OUT = os.path.join(C3.ROOT, "out", "exp", "colourfix3", "phone_check")
KEY = os.path.join(C3.ROOT, "out", "exp", "colourfix3", "phone_check_key.csv")
WORK = os.path.join(C3.WORK3, "phone_c")
LISTS = os.path.join(C3.WORK3, "phone_lists")


def encode_clip(stem, rec, c, chroma, crf):
    n = int(c["frames"])
    static = C3.load_static(stem)
    masks = C3.zones()
    dog = {}
    off_img, _, _, _ = C3.offset_map_for(rec, static, masks, dog)
    a_s = C3.anchor_for(rec["phase"], rec.get("poseStart"), {})
    a_e = C3.anchor_for(rec["phase"], rec.get("poseEnd"), {})
    os.makedirs(WORK, exist_ok=True)
    out_path = os.path.join(WORK, stem + ".mp4")
    tmp = os.path.join(WORK, stem + ".tmp.mp4")
    proc = C3.start_encoder(tmp, crf, f"chroma-qp-offset={chroma}:aq-mode=3")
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
    C3.finish_encoder(proc, out_path, tmp)
    return out_path


def loop3(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.makedirs(LISTS, exist_ok=True)
    lst = os.path.join(LISTS, os.path.basename(dst) + ".txt")
    with open(lst, "w", encoding="ascii") as fh:
        for _ in range(3):
            fh.write("file '" + src.replace("'", "'\\''") + "'\n")
    cmd = [C3.C2.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
           "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-encode", action="store_true")
    args = ap.parse_args()
    builds = C3.load_build2()
    clips = {c["stem"]: c for c in C3.clip_list()}
    os.makedirs(OUT, exist_ok=True)
    variants = {}
    for stem in CLIPS:
        c2 = os.path.join(C3.EXP2, "clips", stem + ".mp4")
        chosen = os.path.join(C3.EXP3, "clips", stem + ".mp4")
        backup = os.path.join(C3.WORK3, "c6_clips", stem + ".mp4")
        if os.path.exists(backup):
            cheap = backup
        elif args.skip_encode and os.path.exists(os.path.join(WORK, stem + ".mp4")):
            cheap = os.path.join(WORK, stem + ".mp4")
        else:
            cheap = encode_clip(stem, builds[stem], clips[stem], *CHEAPER)
        variants[stem] = {
            "colourfix2": c2,
            "chosen": chosen,
            "cheaper": cheap,
        }
        sizes = {k: os.path.getsize(v) for k, v in variants[stem].items()}
        print(stem, sizes, flush=True)

    rng = random.Random(20261209)
    key_rows = []
    for stem in CLIPS:
        names = ["colourfix2", "chosen", "cheaper"]
        rng.shuffle(names)
        for label, variant in zip(("A", "B", "C"), names):
            dst = os.path.join(OUT, f"{stem}_{label}.mp4")
            loop3(variants[stem][variant], dst)
            key_rows.append({
                "clip": stem,
                "file": f"{stem}_{label}.mp4",
                "variant": variant,
                "source": os.path.relpath(variants[stem][variant], C3.ROOT).replace("\\", "/"),
                "source_bytes": os.path.getsize(variants[stem][variant]),
                "loop_bytes": os.path.getsize(dst),
            })
            print(stem, label, variant, os.path.getsize(dst), flush=True)
    with open(KEY, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)
    print("key", KEY)
    print(json.dumps(key_rows, indent=2))


if __name__ == "__main__":
    main()
