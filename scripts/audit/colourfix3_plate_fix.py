#!/usr/bin/env python
"""Recompute the plate offset against mask-matched body medians."""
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
    masks = C3.zones()
    builds = C3.load_build2()
    dog = {}
    for phase in PHASES:
        static = np.asarray(
            Image.open(os.path.join(C3.EXP2, "anchors", "static_" + phase + ".png")).convert("RGB"),
            np.float32,
        )
        by_clip = {z: [] for z in C3.ZONE_ORDER}
        for stem, rec in builds.items():
            if rec["phase"] != phase:
                continue
            st = C3.load_static(stem)
            ds = C3.dog_for(phase, rec.get("poseStart"), dog)
            de = C3.dog_for(phase, rec.get("poseEnd"), dog)
            for z in C3.ZONE_ORDER:
                m = masks[z] & st & ~(ds | de)
                if int(m.sum()) >= 200:
                    by_clip[z].append(static[m].mean(axis=0))
        plate = {z: np.median(np.stack(v), axis=0) for z, v in by_clip.items() if v}
        body = {z: np.asarray(v, np.float32) for z, v in data["phases"][phase]["body_zone_median"].items()
                if v is not None}
        diffs = {z: body[z] - plate[z] for z in C3.ZONE_ORDER if z in plate and z in body}
        offset = np.median(np.stack(list(diffs.values()), axis=0), axis=0)
        print(phase, "offset", [round(float(v), 3) for v in offset])
        wrong = np.asarray(data["plates"][phase].get("offset", [0, 0, 0]), np.float32)
        new = np.clip(np.rint(static + offset), 0, 255).astype(np.uint8)
        Image.fromarray(new, "RGB").save(os.path.join(C3.EXP3, "bg_" + phase + ".png"))
        full_mean = np.asarray(
            [data["plates"][phase]["zone_mean"][z] for z in C3.ZONE_ORDER], np.float32)
        data["plates"][phase]["zone_mean"] = {
            z: [round(float(v), 3) for v in static[masks[z]].mean(axis=0) + offset]
            for z in C3.ZONE_ORDER
        }
        data["plates"][phase]["offset"] = [round(float(v), 3) for v in offset]
        data["phases"][phase]["plate_minus_body"] = {
            z: [round(float(v), 3) for v in diffs[z] - offset] for z in C3.ZONE_ORDER if z in diffs
        }
        for z in C3.ZONE_ORDER:
            if z not in diffs:
                data["phases"][phase]["plate_minus_body"][z] = None
        worst = {"value": 0.0}
        for z, vals in data["phases"][phase]["plate_minus_body"].items():
            if vals is None:
                continue
            for ch, v in enumerate(vals):
                if abs(v) > worst["value"]:
                    worst = {"value": abs(v), "zone": z, "channel": ("R", "G", "B")[ch], "signed": v}
        data["phases"][phase]["worst_plate_body"] = worst
        for s in data["phases"][phase]["surprise"]:
            orig = np.asarray(s["d"], np.float32) + wrong
            nd = orig - offset
            s["d"] = [round(float(v), 3) for v in nd]
            s["value"] = round(float(np.abs(nd).max()), 4)
        surprise = sorted(data["phases"][phase]["surprise"], key=lambda x: -x["value"])
        data["phases"][phase]["surprise"] = surprise
        data["phases"][phase]["surprise_max"] = surprise[0]["value"] if surprise else None
        data["phases"][phase]["surprise_median"] = (
            round(float(np.median([s["value"] for s in surprise])), 4) if surprise else None)
        old = np.asarray(Image.open(os.path.join(C3.EXP2, "bg_" + phase + ".png")).convert("RGB"), np.int16)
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
    C3.save_json(os.path.join(OUT, "plates.json"), data)
    print(json.dumps({p: data["phases"][p]["worst_plate_body"] for p in PHASES}, indent=2))
    print("surprise", {p: data["phases"][p]["surprise_max"] for p in PHASES})


if __name__ == "__main__":
    main()
