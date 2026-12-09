#!/usr/bin/env python
"""Calibrate the new plates for the delivered 4:2:0 round-trip and refresh metrics."""
import json
import os

import numpy as np
from PIL import Image

import colourfix3_common as C3

ROOT = C3.ROOT
OUT = os.path.join(ROOT, "out", "audit", "colourfix3")
INNER = (85, 1035, 405, 1228)
PHASES = ("day", "morning", "evening")


def main():
    with open(os.path.join(OUT, "plates.json"), encoding="utf8") as fh:
        data = json.load(fh)
    offsets = {}
    for phase in PHASES:
        vals = [d for d in data["phases"][phase]["plate_minus_body"].values() if d is not None]
        offsets[phase] = [round(float(v), 3) for v in np.median(np.asarray(vals, np.float32), axis=0)]
    print("offsets", offsets)

    masks = C3.zones()
    for phase in PHASES:
        old = np.asarray(Image.open(os.path.join(C3.EXP2, "bg_" + phase + ".png")).convert("RGB"), np.int16)
        cur = np.asarray(Image.open(os.path.join(C3.EXP3, "bg_" + phase + ".png")).convert("RGB"), np.int16)
        off = np.asarray(offsets[phase], np.float32)
        new = np.clip(np.rint(cur.astype(np.float32) + off), 0, 255).astype(np.uint8)
        Image.fromarray(new, "RGB").save(os.path.join(C3.EXP3, "bg_" + phase + ".png"))
        data["plates"][phase]["zone_mean"] = {
            z: [round(float(v - o), 3) for v, o in zip(data["plates"][phase]["zone_mean"][z], offsets[phase])]
            for z in C3.ZONE_ORDER
        }
        diffs = {}
        worst = {"value": 0.0}
        for z, d in data["phases"][phase]["plate_minus_body"].items():
            if d is None:
                diffs[z] = None
                continue
            nd = [round(float(v - o), 3) for v, o in zip(d, offsets[phase])]
            diffs[z] = nd
            for ch, v in enumerate(nd):
                if abs(v) > worst["value"]:
                    worst = {"value": abs(v), "zone": z, "channel": ("R", "G", "B")[ch], "signed": v}
        data["phases"][phase]["plate_minus_body"] = diffs
        data["phases"][phase]["worst_plate_body"] = worst
        surprise = data["phases"][phase]["surprise"]
        for s in surprise:
            s["d"] = [round(float(v - o), 3) for v, o in zip(s["d"], offsets[phase])]
            s["value"] = round(max(abs(v) for v in s["d"]), 4)
        surprise.sort(key=lambda x: -x["value"])
        data["phases"][phase]["surprise_max"] = surprise[0]["value"] if surprise else None
        data["phases"][phase]["surprise_median"] = (
            round(float(np.median([s["value"] for s in surprise])), 4) if surprise else None)
        d = np.abs(new.astype(np.int16) - old)
        inner = np.zeros(new.shape[:2], bool)
        x0, y0, x1, y1 = INNER
        inner[y0:y1, x0:x1] = True
        data["ghost_check"][phase] = {
            "mean_abs": round(float(d.mean()), 3),
            "p99": round(float(np.percentile(d, 99)), 3),
            "max": int(d.max()),
            "cushion_inner_mean_abs": round(float(d[inner].mean()), 3),
            "cushion_inner_p99": round(float(np.percentile(d[inner], 99)), 3),
            "cushion_inner_max": int(d[inner].max()),
            "cushion_inner_gt12": int((d[inner].max(axis=1) > 12).sum()),
        }
        data["plates"][phase]["offset"] = offsets[phase]
    C3.save_json(os.path.join(OUT, "plates.json"), data)
    print(json.dumps({p: data["phases"][p]["worst_plate_body"] for p in PHASES}, indent=2))
    print("surprise", {p: data["phases"][p]["surprise_max"] for p in PHASES})


if __name__ == "__main__":
    main()
