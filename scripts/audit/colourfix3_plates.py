#!/usr/bin/env python
"""Build the colourfix3 plates from the empirical static anchors and measure them."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

import colourfix3_common as C3

W2 = C3.W
H2 = C3.H
CROPS = {
    "cushion": (12, 1005, 548, 1248),
    "armchair": (55, 735, 610, 1015),
    "window": (24, 575, 172, 952),
    "door": (545, 600, 719, 1085),
}
INNER = (85, 1035, 405, 1228)
G = {}


def init_worker():
    G["builds"] = C3.load_build2()
    G["clips"] = {c["stem"]: c for c in C3.clip_list()}
    G["masks"] = C3.zones()
    G["dog"] = {}
    G["plates"] = {
        p: np.asarray(Image.open(os.path.join(C3.EXP3, "bg_" + p + ".png")).convert("RGB"), np.uint8)
        for p in ("day", "morning", "evening")
    }


def blank(means):
    out = {}
    for zi, z in enumerate(C3.ZONE_ORDER):
        vals = [m[zi] for m in means if np.isfinite(m[zi]).all()]
        out[z] = None if not vals else np.median(np.stack(vals), axis=0)
    return out


def run_clip(job):
    stem = job["stem"]
    rec = G["builds"][stem]
    c = G["clips"][stem]
    n = int(c["frames"])
    static = C3.load_static(stem)
    dog_s = C3.dog_for(rec["phase"], rec.get("poseStart"), G["dog"])
    dog_e = C3.dog_for(rec["phase"], rec.get("poseEnd"), G["dog"])
    m_body = {z: (G["masks"][z] & static & ~(dog_s | dog_e)) for z in C3.ZONE_ORDER}
    m_start = {z: (G["masks"][z] & static & ~dog_s) for z in C3.ZONE_ORDER}
    m_end = {z: (G["masks"][z] & static & ~dog_e) for z in C3.ZONE_ORDER}
    sample = set(C3.body_sample(n))
    body = []
    first = last = None
    w_start = w_end = 0.0
    s_start = s_end = None
    t = 0
    for frame in C3.C2.decode_rgb(job["path"]):
        if t == 0:
            first = frame
            if (rec.get("poseStart") or "empty") == "empty":
                s_start = step(frame, G["plates"][rec["phase"]], m_start)
        if t == n - 1:
            last = frame
            if (rec.get("poseEnd") or "empty") == "empty":
                s_end = step(frame, G["plates"][rec["phase"]], m_end)
        if t in sample:
            m = np.full((len(C3.ZONE_ORDER), 3), np.nan, np.float32)
            for zi, z in enumerate(C3.ZONE_ORDER):
                mm = m_body[z]
                if int(mm.sum()) >= 200:
                    m[zi] = frame[mm].mean(axis=0)
            body.append(m)
        t += 1
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(body, axis=0), axis=0)
    out = {}
    for zi, z in enumerate(C3.ZONE_ORDER):
        out[z] = None if not np.isfinite(med[zi]).all() else [round(float(v), 4) for v in med[zi]]
    return {
        "stem": stem,
        "phase": rec["phase"],
        "poseStart": rec.get("poseStart"),
        "poseEnd": rec.get("poseEnd"),
        "body": out,
        "surprise_first": s_start,
        "surprise_last": s_end,
        "bytes": job["bytes"],
    }


def step(frame, plate, masks):
    best = {"value": 0.0}
    for z in C3.ZONE_ORDER:
        m = masks[z]
        if int(m.sum()) < 1500:
            continue
        d = frame[m].mean(axis=0) - plate[m].mean(axis=0)
        for ch in range(3):
            v = abs(float(d[ch]))
            if v > best["value"]:
                best = {"value": v, "zone": z, "channel": ("R", "G", "B")[ch],
                        "d": [round(float(x), 3) for x in d]}
    return best


def zone_mean(img, masks):
    return {z: [round(float(v), 3) for v in img[masks[z]].mean(axis=0)] for z in C3.ZONE_ORDER}


def make_crops(old, new, phase, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for name, box in CROPS.items():
        co, cn = old.crop(box), new.crop(box)
        co2 = co.resize((co.width * 2, co.height * 2), Image.NEAREST)
        cn2 = cn.resize((cn.width * 2, cn.height * 2), Image.NEAREST)
        canvas = Image.new("RGB", (co2.width * 2 + 8, co2.height), (20, 20, 20))
        canvas.paste(co2, (0, 0))
        canvas.paste(cn2, (co2.width + 8, 0))
        path = os.path.join(outdir, f"{phase}_{name}_old_vs_new_2x.png")
        canvas.save(path)
        rows.append({"phase": phase, "region": name, "path": path,
                     "box": list(box)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    outdir = os.path.join(C3.ROOT, "out", "audit", "colourfix3", "plates")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(C3.EXP3, exist_ok=True)
    masks = C3.zones()
    plates = {}
    plate_info = {}
    crops = []
    ghost = {}
    for phase in ("day", "morning", "evening"):
        old_path = os.path.join(C3.EXP2, "bg_" + phase + ".png")
        static_path = os.path.join(C3.EXP2, "anchors", "static_" + phase + ".png")
        old = Image.open(old_path).convert("RGB")
        new = Image.open(static_path).convert("RGB")
        assert new.size == old.size
        new.save(os.path.join(C3.EXP3, "bg_" + phase + ".png"))
        plates[phase] = np.asarray(new, np.uint8)
        a = np.asarray(new, np.int16)
        b = np.asarray(old, np.int16)
        d = np.abs(a - b)
        inner = np.zeros((H2, W2), bool)
        x0, y0, x1, y1 = INNER
        inner[y0:y1, x0:x1] = True
        ghost[phase] = {
            "mean_abs": round(float(d.mean()), 3),
            "p99": round(float(np.percentile(d, 99)), 3),
            "max": int(d.max()),
            "cushion_inner_mean_abs": round(float(d[inner].mean()), 3),
            "cushion_inner_p99": round(float(np.percentile(d[inner], 99)), 3),
            "cushion_inner_max": int(d[inner].max()),
            "cushion_inner_gt12": int((d[inner].max(axis=1) > 12).sum()),
        }
        plate_info[phase] = {
            "file": "bg_" + phase + ".png",
            "size": list(new.size),
            "mode": new.mode,
            "zone_mean": zone_mean(plates[phase], masks),
        }
        crops.extend(make_crops(old, new, phase, outdir))

    builds = C3.load_build2()
    jobs = []
    for stem, rec in sorted(builds.items()):
        if rec["phase"] not in plates:
            continue
        jobs.append({
            "stem": stem,
            "path": os.path.join(C3.EXP3, "clips", stem + ".mp4"),
            "bytes": 0,
        })
    print(len(jobs), "clips", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
        futs = {ex.submit(run_clip, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 20 == 0 or i == len(jobs):
                print(i, "/", len(jobs), f"{time.time()-t0:.0f}s", flush=True)

    by_phase = {}
    for phase in ("day", "morning", "evening"):
        prs = [r for r in rows if r["phase"] == phase]
        body = {}
        for z in C3.ZONE_ORDER:
            vals = [np.asarray(r["body"][z], np.float32) for r in prs if r["body"][z] is not None]
            body[z] = np.median(np.stack(vals), axis=0) if vals else None
        diffs = {}
        worst = {"value": 0.0}
        for z in C3.ZONE_ORDER:
            if body[z] is None:
                diffs[z] = None
                continue
            d = body[z] - np.asarray(plate_info[phase]["zone_mean"][z], np.float32)
            diffs[z] = [round(float(v), 3) for v in d]
            for ch in range(3):
                v = abs(float(d[ch]))
                if v > worst["value"]:
                    worst = {"value": v, "zone": z, "channel": ("R", "G", "B")[ch],
                             "signed": float(d[ch])}
        surprise = []
        for r in prs:
            for key, kind in (("surprise_first", "plate->first"), ("surprise_last", "last->plate")):
                s = r[key]
                if s is not None:
                    surprise.append({"stem": r["stem"], "kind": kind, **s})
        surprise.sort(key=lambda x: -x["value"])
        by_phase[phase] = {
            "body_zone_median": {
                z: (None if body[z] is None else [round(float(v), 4) for v in body[z]])
                for z in C3.ZONE_ORDER
            },
            "plate_minus_body": diffs,
            "worst_plate_body": worst,
            "surprise": surprise,
            "surprise_max": surprise[0]["value"] if surprise else None,
            "surprise_median": float(np.median([s["value"] for s in surprise])) if surprise else None,
        }

    result = {
        "plates": plate_info,
        "ghost_check": ghost,
        "crops": crops,
        "phases": by_phase,
        "seconds": round(time.time() - t0, 1),
    }
    C3.save_json(os.path.join(C3.ROOT, "out", "audit", "colourfix3", "plates.json"), result)
    for phase, v in by_phase.items():
        print(phase, "plate-body worst", v["worst_plate_body"], "surprise max", v["surprise_max"])
    print("ghost", json.dumps(ghost, indent=2))


if __name__ == "__main__":
    main()
