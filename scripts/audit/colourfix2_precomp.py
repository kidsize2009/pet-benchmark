#!/usr/bin/env python
"""Stage 2b: codec pre-compensation for the colourfix2 re-bookend.

The colourfix1 sources are already one codec generation old.  Re-encoding them
to replace the end frames adds a second limited-range yuv420p round-trip
(~1-1.5 levels), which would otherwise make the delivered tint worse.  This
pass measures that round-trip on the clips actually built and folds it into the
per-clip zone offsets and the per-pose anchor pre-offsets, so the delivered
static room lands on the same target as colourfix1 (the phase plate for
day/morning/evening, the empirical night anchor for night).

Writes out/exp/_work/colourfix2/precomp/*.json only.
"""
import json
import os

import numpy as np

import colourfix2_common as C
import colourfix2_build as B


def main():
    with open(os.path.join(C.ROOT, "out", "exp", "colourfix2", "build.json"), encoding="utf8") as fh:
        build = json.load(fh)["clips"]
    clips = {c["stem"]: c for c in C.clip_list()}
    masks = C.zones()
    all_true = np.ones((C.H, C.W), bool)
    outdir = os.path.join(C.WORK, "precomp")
    os.makedirs(outdir, exist_ok=True)
    emp_cache = {}
    plate_cache = {}

    all_clips = sorted(clips.values(), key=lambda c: c["stem"])
    for i, c in enumerate(all_clips, 1):
        stem = c["stem"]
        rec = build.get(stem)
        phase = c["phase"]
        n = int(c["frames"])
        static = B.load_static(stem)
        med = B.load_median(phase, stem)
        ds = B.pose_dog_mask(phase, c.get("poseStart") or "empty")
        de = B.pose_dog_mask(phase, c.get("poseEnd") or "empty")
        m_body = {z: (masks[z] & static & ~(ds | de)) for z in C.ZONE_ORDER}

        sample = set(B.body_sample(n))
        vals = {z: [] for z in C.ZONE_ORDER}
        for t, frame in enumerate(C.decode_rgb(os.path.join(C.EXP2, "clips", stem + ".mp4"))):
            if t in sample:
                for z in C.ZONE_ORDER:
                    m = m_body[z]
                    if int(m.sum()) >= 200:
                        vals[z].append(frame[m].mean(axis=0))
        cf2_body = {}
        for z in C.ZONE_ORDER:
            cf2_body[z] = (np.median(np.stack(vals[z], axis=0), axis=0) if vals[z] else None)

        if phase not in emp_cache:
            emp_cache[phase] = C.load_f32(C.static_png(phase))
        emp = emp_cache[phase]
        # Target the empirical anchor in the source (colourfix1) domain, then
        # cancel the second codec round-trip.  Using the plate here would move
        # the body off the matched anchor domain and re-open the seam.
        desired_src = emp

        offsets = {}
        anchor_offsets = {}
        for z in C.ZONE_ORDER:
            m = m_body[z]
            if cf2_body[z] is None or int(m.sum()) < 200:
                offsets[z] = (rec["offset_zone"][z] if rec else [0.0, 0.0, 0.0])
                anchor_offsets[z] = [0.0, 0.0, 0.0]
                continue
            clip_med = med[m].astype(np.float32).mean(axis=0)
            desired = desired_src[m].mean(axis=0).astype(np.float32)
            if rec is not None:
                cur = np.asarray(rec["offset_zone"][z], np.float32)
            else:
                cur = desired - clip_med
            offsets[z] = [round(float(v), 3) for v in (cur + (desired - cf2_body[z]))]

        with open(os.path.join(outdir, C.safe(stem) + ".json"), "w", encoding="utf8") as fh:
            json.dump({
                "stem": stem,
                "phase": phase,
                "offset": offsets,
                "anchor_offset": anchor_offsets,
                "cf2_body": {z: (None if cf2_body[z] is None else [round(float(v), 3) for v in cf2_body[z]]) for z in C.ZONE_ORDER},
            }, fh, indent=2)
        print(f"[{i}/{len(all_clips)}] {stem}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
