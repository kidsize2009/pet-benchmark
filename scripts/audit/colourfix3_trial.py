#!/usr/bin/env python
"""Encode the 20 representative clips at every chroma-qp-offset x CRF trial.

The authored frames are replayed exactly as colourfix2 built them (verified by
colourfix3_probe.py) and fanned out to all trial encoders, then every delivered
file is decoded and measured on the delivered frames.
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import time

import numpy as np

import colourfix3_common as C3

CHROMAS = (-9, -6, -4, -2)
CRFS = (18, 19, 20)
NAMED = ["MK-S-01", "MK-S-01__evening", "MK-S-03__evening", "MK-S-16c", "MK-S-16d"]


def setting_name(chroma, crf):
    return f"c{chroma}_r{crf}"


def trial_clips():
    builds = C3.load_build2()
    ranked = sorted(builds, key=lambda s: -builds[s]["worst_after"])
    chosen = []
    for s in ranked[:15] + NAMED + ranked:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) == 20:
            break
    return chosen


def zone_means(frame, masks):
    out = np.full((len(C3.ZONE_ORDER), 3), np.nan, np.float32)
    for zi, z in enumerate(C3.ZONE_ORDER):
        m = masks[z]
        if int(m.sum()) >= 1500:
            out[zi] = frame[m].mean(axis=0)
    return out


def diffs(end, body):
    best = {"value": 0.0, "signed": 0.0, "zone": None, "channel": None}
    for zi, z in enumerate(C3.ZONE_ORDER):
        if not np.isfinite(end[zi]).all() or not np.isfinite(body[zi]).all():
            continue
        d = end[zi] - body[zi]
        for ch in range(3):
            v = abs(float(d[ch]))
            if v > best["value"]:
                best = {"value": v, "signed": float(d[ch]), "zone": z, "channel": ("R", "G", "B")[ch]}
    return best


def measure(path, n, static, masks, dog_cache, rec):
    phase = rec["phase"]
    dog_s = C3.dog_for(phase, rec.get("poseStart"), dog_cache)
    dog_e = C3.dog_for(phase, rec.get("poseEnd"), dog_cache)
    m_start = {z: (masks[z] & static & ~dog_s) for z in C3.ZONE_ORDER}
    m_end = {z: (masks[z] & static & ~dog_e) for z in C3.ZONE_ORDER}
    sample = set(C3.body_sample(n))
    start = []
    end = []
    first_means = last_means = None
    first_frame = last_frame = None
    t = 0
    for frame in C3.C2.decode_rgb(path):
        if t == 0:
            first_means = zone_means(frame, m_start)
            first_frame = frame.copy()
        if t == n - 1:
            last_means = zone_means(frame, m_end)
            last_frame = frame.copy()
        if t in sample:
            start.append(zone_means(frame, m_start))
            end.append(zone_means(frame, m_end))
        t += 1
    if t != n:
        raise RuntimeError(f"{path}: {t} frames, expected {n}")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body_start = np.nanmedian(np.stack(start, axis=0), axis=0)
        body_end = np.nanmedian(np.stack(end, axis=0), axis=0)
    wf = diffs(first_means, body_start)
    wl = diffs(last_means, body_end)
    worst = wf if wf["value"] >= wl["value"] else wl
    worst["end"] = "first" if wf["value"] >= wl["value"] else "last"
    wrap = {"value": 0.0, "zone": None, "channel": None}
    for zi, z in enumerate(C3.ZONE_ORDER):
        if not np.isfinite(last_means[zi]).all() or not np.isfinite(first_means[zi]).all():
            continue
        d = last_means[zi] - first_means[zi]
        for ch in range(3):
            v = abs(float(d[ch]))
            if v > wrap["value"]:
                wrap = {"value": v, "zone": z, "channel": ("R", "G", "B")[ch]}
    return {
        "gate": worst,
        "wrap": wrap,
        "frame_bytes": first_frame.nbytes * 2,
        "first": first_frame,
        "last": last_frame,
    }


def do_encodes(clips, settings, only=None):
    builds = C3.load_build2()
    masks = C3.zones()
    dog_cache = {}
    for idx, stem in enumerate(clips, 1):
        rec = builds[stem]
        c = clips_by_stem()[stem]
        n = int(c["frames"])
        static = C3.load_static(stem)
        off_img, _, _, _ = C3.offset_map_for(rec, static, masks, dog_cache)
        a_s = C3.anchor_for(rec["phase"], rec.get("poseStart"), {})
        a_e = C3.anchor_for(rec["phase"], rec.get("poseEnd"), {})
        procs = []
        tmps = []
        for chroma, crf in settings:
            sname = setting_name(chroma, crf)
            outdir = os.path.join(C3.WORK3, "trial", sname)
            os.makedirs(outdir, exist_ok=True)
            out = os.path.join(outdir, stem + ".mp4")
            tmp = os.path.join(outdir, stem + ".tmp.mp4")
            procs.append(C3.start_encoder(tmp, crf, f"chroma-qp-offset={chroma}:aq-mode=3"))
            tmps.append((out, tmp))
        t = 0
        t0 = time.time()
        for frame in C3.C2.decode_rgb(c["path"]):
            f = frame.astype(np.float32) + off_img
            np.clip(f, 0, 255, out=f)
            w = C3.C2.bookend_weight(t, n)
            if w > 0:
                tgt = a_s if t < C3.RAMP else a_e
                f = f * (1.0 - w) + tgt * w
            out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
            raw = np.ascontiguousarray(out, np.uint8).tobytes()
            for p in procs:
                p.stdin.write(raw)
            t += 1
        if t != n:
            raise RuntimeError(f"{stem}: decoded {t}, expected {n}")
        for p, (out, tmp) in zip(procs, tmps):
            C3.finish_encoder(p, out, tmp)
        print(f"[{idx}/{len(clips)}] {stem} {t}f {time.time()-t0:.1f}s", flush=True)


def measure_settings(clips, settings):
    builds = C3.load_build2()
    masks = C3.zones()
    dog_cache = {}
    rows = {}
    for chroma, crf in settings:
        sname = setting_name(chroma, crf)
        outdir = os.path.join(C3.WORK3, "trial", sname)
        per = {}
        frames = {}
        for stem in clips:
            rec = builds[stem]
            c = clips_by_stem()[stem]
            path = os.path.join(outdir, stem + ".mp4")
            res = measure(path, int(c["frames"]), C3.load_static(stem), masks, dog_cache, rec)
            res.pop("frame_bytes")
            first = res.pop("first")
            last = res.pop("last")
            frames[stem] = (first, last)
            per[stem] = {
                "gate": round(res["gate"]["value"], 4),
                "gate_zone": res["gate"]["zone"],
                "gate_channel": res["gate"]["channel"],
                "gate_end": res["gate"]["end"],
                "wrap": round(res["wrap"]["value"], 4),
                "wrap_zone": res["wrap"]["zone"],
                "wrap_channel": res["wrap"]["channel"],
                "bytes": os.path.getsize(path),
            }
        gates = [r["gate"] for r in per.values()]
        wraps = [per[s]["wrap"] for s in clips if builds[s].get("poseStart") == builds[s].get("poseEnd")]
        pmax = pair_max(clips, frames)
        rows[sname] = {
            "chroma_qp_offset": chroma,
            "crf": crf,
            "gate_median": round(float(np.median(gates)), 4),
            "gate_p90": round(float(np.percentile(gates, 90)), 4),
            "gate_max": round(float(np.max(gates)), 4),
            "wrap_max": round(float(max(wraps)), 4),
            "pair": pmax,
            "bytes": sum(r["bytes"] for r in per.values()),
            "clips": per,
        }
        del frames
        print(sname, rows[sname]["gate_median"], rows[sname]["gate_p90"], rows[sname]["wrap_max"],
              pmax["value"], f"{rows[sname]['bytes']/1e6:.1f}MB", flush=True)
    return rows


def pair_max(clips, frames):
    builds = C3.load_build2()
    masks = C3.zones()
    dog_cache = {}
    best = {"value": 0.0}
    checked = 0
    for a in clips:
        ra = builds[a]
        for b in clips:
            if a == b:
                continue
            rb = builds[b]
            if ra.get("poseEnd") != rb.get("poseStart"):
                continue
            if ra["phase"] != rb["phase"]:
                continue
            _, fa = frames[a]
            fb, _ = frames[b]
            dog_a = C3.dog_for(ra["phase"], ra.get("poseEnd"), dog_cache)
            dog_b = C3.dog_for(rb["phase"], rb.get("poseStart"), dog_cache)
            blocked = dog_a | dog_b
            for z in C3.ZONE_ORDER:
                m = masks[z] & ~blocked
                if int(m.sum()) < 2000:
                    continue
                va = fa[m].mean(axis=0)
                vb = fb[m].mean(axis=0)
                d = vb - va
                v = float(np.abs(d).max())
                checked += 1
                if v > best["value"]:
                    best = {"value": v, "zone": z, "a": a, "b": b,
                            "d": [round(float(x), 3) for x in d]}
    best["pairs_checked"] = checked
    return best


def clips_by_stem():
    global _CLIPS
    return _CLIPS


_CLIPS = {}


def main():
    global _CLIPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--chromas", default=",".join(str(c) for c in CHROMAS))
    ap.add_argument("--crfs", default=",".join(str(r) for r in CRFS))
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if not args.encode and not args.measure:
        args.encode = args.measure = True
    _CLIPS = {c["stem"]: c for c in C3.clip_list()}
    clips = trial_clips()
    chromas = [int(x) for x in args.chromas.split(",") if x.strip()]
    crfs = [int(x) for x in args.crfs.split(",") if x.strip()]
    settings = [(c, r) for c in chromas for r in crfs]
    os.makedirs(C3.WORK3, exist_ok=True)
    print("trial clips:", ", ".join(clips), flush=True)
    if args.encode:
        do_encodes(clips, settings)
    if not args.measure:
        return
    rows = measure_settings(clips, settings)
    for sname, row in rows.items():
        row["projected_full_bytes"] = round(row["bytes"] / len(clips) * 221)
    suffix = ("_" + args.label) if args.label else ""
    out = os.path.join(C3.WORK3, "trial", f"trials{suffix}.json")
    C3.save_json(out, {"clips": clips, "settings": rows})
    with open(os.path.join(C3.WORK3, "trial", f"trials{suffix}.csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "chroma", "crf", "gate_median", "gate_p90", "gate_max",
                    "wrap_max", "pair_max", "bytes_20", "projected_full_mb"])
        for sname, r in rows.items():
            w.writerow([sname, r["chroma_qp_offset"], r["crf"], r["gate_median"], r["gate_p90"],
                        r["gate_max"], r["wrap_max"], r["pair"]["value"], r["bytes"],
                        round(r["projected_full_bytes"] / 1e6, 1)])
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "clips"} for k, v in rows.items()}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
