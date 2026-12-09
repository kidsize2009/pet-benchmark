#!/usr/bin/env python
"""Calibrate each per-pose anchor through the delivery encode.

A still anchor and the moving body lose different amounts in the yuv420p
round-trip, which is what is left of the end-frame/body step after the body
pre-compensation.  Encode each anchor PNG once with the delivery encoder,
decode it, and store the per-zone/channel pre-offset that lands the decoded
anchor on the same target the body uses (phase plate for day/morning/evening,
empirical night anchor for night).

Writes out/exp/_work/colourfix2/anchor_cal only.
"""
import json
import os

import numpy as np

import colourfix2_common as C
import colourfix2_build as B


def main():
    clips = C.clip_list()
    masks = C.zones()
    outdir = os.path.join(C.WORK, "anchor_cal")
    os.makedirs(outdir, exist_ok=True)
    emp_cache = {}
    plate_cache = {}
    tmp = os.path.join(C.WORK, "tmp", "anchor_cal.mp4")
    tmp2 = os.path.join(C.WORK, "tmp", "anchor_cal_enc.mp4")

    grouped = {}
    for c in clips:
        grouped.setdefault(c["phase"], set()).update(
            x for x in (c.get("poseStart"), c.get("poseEnd")) if x
        )

    for phase in ("day", "morning", "evening", "night"):
        emp_cache[phase] = C.load_f32(C.static_png(phase))
        if phase != "night":
            plate_cache[phase] = C.load_f32(C.PLATE[phase])
        emp = emp_cache[phase]
        os.makedirs(os.path.join(outdir, phase), exist_ok=True)
        for pose in sorted(grouped.get(phase, ())):
            png = C.anchor_png(phase, pose)
            if not os.path.exists(png):
                continue
            anchor = C.load_f32(png)
            dog = B.pose_dog_mask(phase, pose)
            m = {z: (masks[z] & ~dog) for z in C.ZONE_ORDER}
            desired_src = emp
            desired = {}
            for z in C.ZONE_ORDER:
                mask = m[z]
                desired[z] = (desired_src[mask].mean(axis=0).astype(np.float32)
                              if int(mask.sum()) >= 200 else None)
            enc = C.start_encoder(tmp2)
            frame = np.clip(np.rint(anchor), 0, 255).astype(np.uint8)
            for _ in range(8):
                C.write_frame(enc, frame)
            C.finish_encoder(enc, tmp, tmp2)
            decoded = []
            for t, f in enumerate(C.decode_rgb(tmp)):
                if t == 3:
                    decoded = f.astype(np.float32)
                    break
            pre = {}
            for z in C.ZONE_ORDER:
                if desired[z] is None or not m[z].any():
                    pre[z] = [0.0, 0.0, 0.0]
                    continue
                got = decoded[m[z]].mean(axis=0)
                pre[z] = [round(float(v), 3) for v in (desired[z] - got)]
            with open(os.path.join(outdir, phase, C.safe(pose) + ".json"), "w", encoding="utf8") as fh:
                json.dump({"phase": phase, "pose": pose, "precomp": pre}, fh, indent=2)
            print(f"[{phase}] {pose}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
