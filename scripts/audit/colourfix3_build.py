#!/usr/bin/env python
"""Rebuild all colourfix3 delivery clips with the chosen encoder setting."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import colourfix3_common as C3

G = {}


def init_worker():
    G["builds"] = C3.load_build2()
    G["clips"] = {c["stem"]: c for c in C3.clip_list()}
    G["masks"] = C3.zones()
    G["dog"] = {}
    G["anchors"] = {}


def run_clip(job):
    stem = job["stem"]
    rec = G["builds"][stem]
    c = G["clips"][stem]
    n = int(c["frames"])
    static = C3.load_static(stem)
    off_img, _, _, _ = C3.offset_map_for(rec, static, G["masks"], G["dog"])
    a_s = C3.anchor_for(rec["phase"], rec.get("poseStart"), G["anchors"])
    a_e = C3.anchor_for(rec["phase"], rec.get("poseEnd"), G["anchors"])
    outdir = os.path.join(C3.EXP3, "clips")
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, stem + ".mp4")
    tmp = os.path.join(C3.WORK3, "build_tmp", stem + ".mp4")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    params = f"chroma-qp-offset={job['chroma']}:aq-mode=3"
    proc = C3.start_encoder(tmp, job["crf"], params)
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
    if t != n:
        raise RuntimeError(f"{stem}: decoded {t}, expected {n}")
    C3.finish_encoder(proc, out_path, tmp)
    return {
        "stem": stem,
        "file": "clips/" + stem + ".mp4",
        "phase": rec["phase"],
        "poseStart": rec.get("poseStart"),
        "poseEnd": rec.get("poseEnd"),
        "frames": n,
        "bytes": os.path.getsize(out_path),
        "chroma_qp_offset": job["chroma"],
        "crf": job["crf"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma", type=int, default=-6)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    builds = C3.load_build2()
    jobs = [{"stem": s, "chroma": args.chroma, "crf": args.crf} for s in sorted(builds)]
    print(len(jobs), "clips", args.workers, "workers", flush=True)
    t0 = time.time()
    out = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
        futs = {ex.submit(run_clip, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            out[r["stem"]] = r
            if i % 20 == 0 or i == len(jobs):
                print(i, "/", len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    total = sum(r["bytes"] for r in out.values())
    C3.save_json(os.path.join(C3.ROOT, "out", "exp", "colourfix3", "build.json"), {
        "chroma_qp_offset": args.chroma,
        "crf": args.crf,
        "x264_params": f"chroma-qp-offset={args.chroma}:aq-mode=3",
        "clips_bytes": total,
        "clips": out,
        "seconds": round(time.time() - t0, 1),
    })
    print("clips bytes", total, f"({total/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
