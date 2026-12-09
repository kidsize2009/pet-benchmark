#!/usr/bin/env python
"""One-clip encoder sensitivity probe."""
import hashlib
import json
import os

import numpy as np

import colourfix3_common as C3
import colourfix3_trial as T

STEM = "MK-S-01"


def encode(stem, rec, c, static, masks, dog_cache, params, outdir, crf=20):
    n = int(c["frames"])
    off_img, _, _, _ = C3.offset_map_for(rec, static, masks, dog_cache)
    a_s = C3.anchor_for(rec["phase"], rec.get("poseStart"), {})
    a_e = C3.anchor_for(rec["phase"], rec.get("poseEnd"), {})
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, stem + ".tmp.mp4")
    proc = C3.start_encoder(tmp, crf, params)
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
    return tmp


def main():
    builds = C3.load_build2()
    clips = {c["stem"]: c for c in C3.clip_list()}
    rec, c = builds[STEM], clips[STEM]
    static, masks, dog = C3.load_static(STEM), C3.zones(), {}
    variants = {
        "base": "chroma-qp-offset=-9:aq-mode=3",
        "ip": "chroma-qp-offset=-9:aq-mode=3:ipratio=1.0:pbratio=1.0",
        "key1": "chroma-qp-offset=-9:aq-mode=3:keyint=1:min-keyint=1",
        "key12": "chroma-qp-offset=-9:aq-mode=3:keyint=12:min-keyint=12",
    }
    for name, params in variants.items():
        out = encode(STEM, rec, c, static, masks, dog, params, os.path.join(C3.WORK3, "probe_var", name))
        res = T.measure(out, int(c["frames"]), static, masks, dog, rec)
        print(name, os.path.getsize(out), round(res["gate"]["value"], 3), round(res["wrap"]["value"], 3))


if __name__ == "__main__":
    main()
