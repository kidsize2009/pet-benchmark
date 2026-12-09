#!/usr/bin/env python
"""Decoded hump gate and loop wrap step for a pack, using the colourfix2 build geometry."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import colourfix3_common as C3
import colourfix3_trial as T

G = {}


def init_worker():
    G["masks"] = C3.zones()
    G["clips"] = {c["stem"]: c for c in C3.clip_list()}
    G["dog"] = {}


def run_clip(job):
    stem = job["stem"]
    c = G["clips"][stem]
    rec = job["rec"]
    dog_s = C3.dog_for(rec["phase"], rec.get("poseStart"), G["dog"])
    dog_e = C3.dog_for(rec["phase"], rec.get("poseEnd"), G["dog"])
    res = T.measure(job["path"], int(c["frames"]), C3.load_static(stem), G["masks"], G["dog"], rec)
    return {
        "stem": stem,
        "phase": rec["phase"],
        "poseStart": rec.get("poseStart"),
        "poseEnd": rec.get("poseEnd"),
        "frames": int(c["frames"]),
        "gate": round(res["gate"]["value"], 4),
        "gate_zone": res["gate"]["zone"],
        "gate_channel": res["gate"]["channel"],
        "gate_end": res["gate"]["end"],
        "wrap": round(res["wrap"]["value"], 4),
        "wrap_zone": res["wrap"]["zone"],
        "wrap_channel": res["wrap"]["channel"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    with open(args.build, encoding="utf8") as fh:
        builds = json.load(fh)["clips"]
    clips = {c["stem"]: c for c in C3.clip_list()}
    jobs = []
    for stem, rec in sorted(builds.items()):
        if args.only and stem not in set(args.only.split(",")):
            continue
        jobs.append({
            "stem": stem,
            "rec": rec,
            "path": os.path.join(args.pack, "clips", stem + ".mp4"),
        })
    print(len(jobs), "clips", flush=True)
    t0 = time.time()
    out = {}
    if args.workers <= 1:
        init_worker()
        for i, job in enumerate(jobs, 1):
            out[job["stem"]] = run_clip(job)
            if i % 20 == 0 or i == len(jobs):
                print(i, "/", len(jobs), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
            futs = {ex.submit(run_clip, j): j for j in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                out[r["stem"]] = r
                if i % 20 == 0 or i == len(jobs):
                    print(i, "/", len(jobs), flush=True)
    gates = [r["gate"] for r in out.values()]
    loops = [r for r in out.values() if r["poseStart"] == r["poseEnd"]]
    summary = {
        "pack": args.pack,
        "clips": len(out),
        "gate_median": round(float(np.median(gates)), 4),
        "gate_p90": round(float(np.percentile(gates, 90)), 4),
        "gate_max": round(float(np.max(gates)), 4),
        "gate_le_055": sum(1 for g in gates if g <= 0.55),
        "wrap_max": round(float(max(r["wrap"] for r in loops)), 4) if loops else None,
        "loops": len(loops),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    C3.save_json(args.out, {"summary": summary, "clips": out})


if __name__ == "__main__":
    main()
