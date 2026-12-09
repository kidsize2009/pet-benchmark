#!/usr/bin/env python
"""Locate the authored-vs-decoded gate difference for one clip."""
import json
import os
import sys

import numpy as np

import colourfix3_common as C3
import colourfix3_trial as T


def zone_means(frame, masks):
    out = np.full((len(C3.ZONE_ORDER), 3), np.nan, np.float32)
    for zi, z in enumerate(C3.ZONE_ORDER):
        m = masks[z]
        if int(m.sum()) >= 1500:
            out[zi] = frame[m].mean(axis=0)
    return out


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "MK-S-01"
    build = C3.load_build2()[stem]
    c = {x["stem"]: x for x in C3.clip_list()}[stem]
    n = int(c["frames"])
    masks = C3.zones()
    dog = {}
    static = C3.load_static(stem)
    off_img, usable, dog_s, dog_e = C3.offset_map_for(build, static, masks, dog)
    m_s = {z: masks[z] & static & ~dog_s for z in C3.ZONE_ORDER}
    m_e = {z: masks[z] & static & ~dog_e for z in C3.ZONE_ORDER}
    a_s = C3.anchor_for(build["phase"], build.get("poseStart"), {})
    a_e = C3.anchor_for(build["phase"], build.get("poseEnd"), {})
    sample = set(C3.body_sample(n))

    authored = {}
    decoded_first = decoded_last = None
    t = 0
    tmp = os.path.join(C3.WORK3, "diag.mp4")
    proc = C3.start_encoder(tmp, 0, "chroma-qp-offset=-9:aq-mode=3")
    body_auth_s, body_auth_e = [], []
    for frame in C3.C2.decode_rgb(c["path"]):
        f = frame.astype(np.float32) + off_img
        np.clip(f, 0, 255, out=f)
        w = C3.C2.bookend_weight(t, n)
        if w > 0:
            tgt = a_s if t < C3.RAMP else a_e
            f = f * (1.0 - w) + tgt * w
        out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        C3.C2.write_frame(proc, out)
        if t == 0:
            authored["first"] = zone_means(out, m_s)
        if t == n - 1:
            authored["last"] = zone_means(out, m_e)
        if t in sample:
            body_auth_s.append(zone_means(out, m_s))
            body_auth_e.append(zone_means(out, m_e))
        t += 1
    C3.finish_encoder(proc, tmp, tmp)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
    ba_s = np.nanmedian(np.stack(body_auth_s), axis=0)
    ba_e = np.nanmedian(np.stack(body_auth_e), axis=0)

    dec_frames = [0, n - 1] + sorted(sample)
    dec = {}
    t = 0
    for frame in C3.C2.decode_rgb(tmp):
        if t in dec_frames:
            dec[t] = frame
        t += 1
    bd_s = np.nanmedian(np.stack([zone_means(dec[k], m_s) for k in sorted(sample)]), axis=0)
    bd_e = np.nanmedian(np.stack([zone_means(dec[k], m_e) for k in sorted(sample)]), axis=0)
    print("zone      auth_gate  dec_gate  auth_s->e  dec_s->e")
    for zi, z in enumerate(C3.ZONE_ORDER):
        if not np.isfinite(authored["first"][zi]).all():
            continue
        ag = max(abs(authored["first"][zi] - ba_s[zi]).max(), abs(authored["last"][zi] - ba_e[zi]).max())
        dg = max(abs(zone_means(dec[0], m_s)[zi] - bd_s[zi]).max(),
                 abs(zone_means(dec[n - 1], m_e)[zi] - bd_e[zi]).max())
        if max(ag, dg) > 0.05:
            print(f"{z:14s} {ag:8.3f} {dg:8.3f}  {np.round(authored['first'][zi]-ba_s[zi],2)} {np.round(zone_means(dec[0], m_s)[zi]-bd_s[zi],2)}")
    print("first-frame RGB authored vs decoded")
    print(np.round(authored["first"], 2))
    print(np.round(zone_means(dec[0], m_s), 2))
    print("body authored vs decoded (m_s)")
    print(np.round(ba_s, 2))
    print(np.round(bd_s, 2))


if __name__ == "__main__":
    main()
