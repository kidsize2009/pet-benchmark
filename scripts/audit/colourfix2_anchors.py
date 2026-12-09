#!/usr/bin/env python
"""Stage 1: build empirical static-room anchors per phase and per pose.

For each accepted colourfix1 clip the dog+shadow swept area is detected with the
same plate/motion/shadow rule colourfix1 used (for __morning/__evening the day
clip's union is reused, because those files are generated frame-for-frame from
the day clip).  Body frames = everything except the first/last 12.  A per-clip
per-pixel median is cached, then the phase anchor is the per-pixel median of
those clip medians over pixels that are static in each clip.

The per-(phase, pose) anchor keeps the current pose canon inside the dog
(equivalent to "dog/cushion") region and uses the empirical static room
everywhere else.  The static room is shared by every pose of a phase, which is
what lets both ends and the body of a transition clip match.

Writes only under out/exp/colourfix2 and out/exp/_work/colourfix2.
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image

import colourfix2_common as C


def body_range(n):
    lo, hi = C.BODY, n - C.BODY
    if hi - lo < 4:
        lo, hi = 1, max(2, n - 1)
    return lo, hi


def process_clip(c, static, plate):
    stem = c["stem"]
    phase = c["phase"]
    n = int(c["frames"])
    lo, hi = body_range(n)
    nbody = hi - lo
    k = min(24, nbody)
    body_idx = sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))
    slots = {0: 0, n - 1: 1}
    for j, t in enumerate(body_idx):
        slots[t] = 2 + j
    nslots = 2 + len(body_idx)

    tmp = os.path.join(C.WORK, "tmp", C.safe(stem) + ".raw")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(nslots, C.H, C.W, 3))
    t = 0
    union = None
    prev = None
    plate16 = None if plate is None else plate[::2, ::2].astype(np.int16)
    for frame in C.decode_rgb(c["path"]):
        if t >= n:
            break
        slot = slots.get(t)
        if slot is not None:
            mm[slot] = frame
        if static is None:
            small = frame[::2, ::2].astype(np.int16)
            res = small - plate16
            med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
            dev = C.max3(np.abs(res - med))
            dog = dev > C.DOG_T
            if prev is not None:
                dog |= C.max3(np.abs(small - prev)) > C.MOTION_T
            else:
                dog |= C.max3(np.abs(res)) > C.DOG_T
            near = C.dilate(dog, C.SHADOW_NEAR)
            res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
            dog |= near & ((res_l < -C.SHADOW_T) | (dev > 10))
            u = np.repeat(np.repeat(C.dilate(dog, C.DOG_DILATE // 2), 2, axis=0), 2, axis=1)
            union = u if union is None else (union | u)
            prev = small
        t += 1
    if t != n:
        raise RuntimeError(f"{stem}: decoded {t} frames, expected {n}")
    if static is None:
        static = ~union

    # Per-pixel median over the evenly spaced body sample, in row bands.
    med = np.empty((C.H, C.W, 3), np.float32)
    sampled = mm[2:nslots]
    for y0 in range(0, C.H, 128):
        y1 = min(C.H, y0 + 128)
        tile = np.asarray(sampled[:, y0:y1])
        med[y0:y1] = np.median(tile, axis=0)
    med8 = np.clip(np.rint(med), 0, 255).astype(np.uint8)

    masks = C.zones()
    valid = {z: masks[z] & static for z in C.ZONE_ORDER}
    vpix = {z: int(valid[z].sum()) for z in C.ZONE_ORDER}

    first = {}
    last = {}
    body_means = {z: [] for z in C.ZONE_ORDER}
    f0 = mm[0]
    fn = mm[1]
    for z in C.ZONE_ORDER:
        m = valid[z]
        if vpix[z] < 2000 or vpix[z] < 0.08 * masks[z].sum():
            valid[z] = None
            first[z] = None
            last[z] = None
            body_means[z] = None
            continue
        first[z] = [round(float(v), 4) for v in f0[m].mean(axis=0)]
        last[z] = [round(float(v), 4) for v in fn[m].mean(axis=0)]
        vals = []
        for slot in range(2, nslots):
            vals.append(mm[slot][m].mean(axis=0))
        body_means[z] = np.median(np.asarray(vals, np.float32), axis=0)
    body_median = {
        z: (None if body_means[z] is None else [round(float(v), 4) for v in body_means[z]])
        for z in C.ZONE_ORDER
    }

    os.makedirs(os.path.join(C.WORK, "stats"), exist_ok=True)
    stats = {
        "stem": stem,
        "phase": phase,
        "frames": n,
        "body_range": [lo, hi],
        "poseStart": c.get("poseStart"),
        "poseEnd": c.get("poseEnd"),
        "static_px": int(static.sum()),
        "zone_px": vpix,
        "first": first,
        "last": last,
        "body_median": body_median,
    }
    with open(os.path.join(C.WORK, "stats", C.safe(stem) + ".json"), "w", encoding="utf8") as fh:
        json.dump(stats, fh, indent=2)

    # Cache the per-clip median + static mask for the phase median.
    mdir = os.path.join(C.WORK, "median", phase)
    os.makedirs(mdir, exist_ok=True)
    med8.tofile(os.path.join(mdir, C.safe(stem) + ".raw"))
    bits = np.packbits(static.ravel())
    with open(os.path.join(mdir, C.safe(stem) + ".mask.bits"), "wb") as fh:
        fh.write(bits.tobytes())

    # Union/static cache keyed by clip stem (build reuses it).
    udir = os.path.join(C.WORK, "static")
    os.makedirs(udir, exist_ok=True)
    with open(os.path.join(udir, C.safe(stem) + ".bits"), "wb") as fh:
        fh.write(bits.tobytes())

    mm._mmap.close()
    del mm
    os.remove(tmp)
    return {"stem": stem, "phase": phase, "frames": n, "static_px": int(static.sum())}


def load_clip_static(stem):
    p = os.path.join(C.WORK, "static", C.safe(stem) + ".bits")
    bits = np.fromfile(p, dtype=np.uint8)
    return np.unpackbits(bits)[: C.H * C.W].reshape(C.H, C.W).astype(bool)


def load_clip_median(phase, stem):
    p = os.path.join(C.WORK, "median", phase, C.safe(stem) + ".raw")
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(C.H, C.W, 3))


def load_clip_mask(phase, stem):
    p = os.path.join(C.WORK, "median", phase, C.safe(stem) + ".mask.bits")
    bits = np.fromfile(p, dtype=np.uint8)
    return np.unpackbits(bits)[: C.H * C.W].reshape(C.H, C.W).astype(bool)


def dog_union_self(path, n):
    """Plate-free swept union for a phase copy with no day base.

    The background is the per-pixel median of up to 24 half-res frames, so a
    whole-frame phase grade cannot be mistaken for the dog (the failure mode
    when a regenerated copy is compared against the un-regraded phase plate).
    """
    idx = sorted(set(np.linspace(0, n - 1, min(24, n)).round().astype(int).tolist()))
    samples = []
    t = 0
    for frame in C.decode_rgb(path):
        if t in idx:
            samples.append(frame[::2, ::2].copy())
        t += 1
    bg = np.median(np.stack(samples, axis=0), axis=0)
    union = np.zeros((C.H // 2, C.W // 2), bool)
    prev = None
    t = 0
    for frame in C.decode_rgb(path):
        small = frame[::2, ::2].astype(np.int16)
        res = small - bg
        med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
        dev = C.max3(np.abs(res - med))
        dog = dev > C.DOG_T
        if prev is not None:
            dog |= C.max3(np.abs(small - prev)) > C.MOTION_T
        near = C.dilate(dog, C.SHADOW_NEAR)
        res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
        dog |= near & ((res_l < -C.SHADOW_T) | (dev > 10))
        union |= C.dilate(dog, C.DOG_DILATE // 2)
        prev = small
        t += 1
    full = np.repeat(np.repeat(union, 2, axis=0), 2, axis=1)
    return full


def phase_static_median(phase, clips, plate):
    meds = [load_clip_median(phase, c["stem"]) for c in clips]
    masks = [load_clip_mask(phase, c["stem"]) for c in clips]
    emp = np.empty((C.H, C.W, 3), np.uint8)
    fill = plate.astype(np.uint8)
    filled = 0
    for y0 in range(0, C.H, 128):
        y1 = min(C.H, y0 + 128)
        rows = y1 - y0
        arr = np.full((len(clips), rows, C.W, 3), np.nan, np.float32)
        for i in range(len(clips)):
            m = masks[i][y0:y1]
            arr[i] = meds[i][y0:y1]
            arr[i][~m] = np.nan
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(arr, axis=0)
        bad = ~np.isfinite(med)
        filled += int(bad[..., 0].sum())
        med[bad] = fill[y0:y1][bad]
        emp[y0:y1] = np.clip(np.rint(med), 0, 255).astype(np.uint8)
    return emp, filled


def build_pose_anchors(phase, emp, poses, ratio, clips):
    masks = C.zones()
    plate = C.load_rgb(C.PLATE[phase])
    outdir = os.path.join(C.EXP2, "anchors", phase)
    os.makedirs(outdir, exist_ok=True)
    plate16 = plate.astype(np.int16)
    summary = {}
    for pose in sorted(poses):
        canon = C.pose_canon(phase, pose, ratio)
        anchor = emp.copy()
        dog_px = 0
        canon_src = None
        mask = None
        if pose != "empty":
            d = C.dog_mask(phase, pose)
            if d is None:
                # No semantic mask for this corpus pose (e.g. armchair): keep
                # the canon over the clipped swept area of the clips using it.
                acc = np.zeros((C.H, C.W), bool)
                for c in clips:
                    if pose in (c.get("poseStart"), c.get("poseEnd")):
                        acc |= ~load_clip_static(c["stem"])
                d = C.dilate(acc, 6) if acc.any() else np.zeros((C.H, C.W), bool)
            mask = C.dilate(C.cushion_mask(0) | d, 4)
        if canon is not None and pose != "empty" and mask is not None:
            canon_src = {
                "day": C.CANON.get(pose),
                "night": C.NIGHT_CANON.get(pose),
            }.get(phase)
            if canon_src is None and ratio is not None:
                canon_src = C.CANON.get(pose)
            dog_px = int(mask.sum())
            anchor[mask] = canon[mask]
        png = C.anchor_png(phase, pose)
        Image.fromarray(anchor, "RGB").save(png)
        zone_anchor = {}
        zone_emp = {}
        for z in C.ZONE_ORDER:
            zone_anchor[z] = [round(float(v), 3) for v in anchor[masks[z]].mean(axis=0)]
            zone_emp[z] = [round(float(v), 3) for v in emp[masks[z]].mean(axis=0)]
        rec = {
            "phase": phase,
            "pose": pose,
            "png": os.path.relpath(png, C.ROOT).replace("\\", "/"),
            "canon_source": os.path.relpath(canon_src, C.ROOT).replace("\\", "/") if canon_src else None,
            "dog_region_px": dog_px,
            "empirical_static_png": os.path.relpath(C.static_png(phase), C.ROOT).replace("\\", "/"),
            "clips_in_phase": len(clips),
            "anchor_zone_mean": zone_anchor,
            "empirical_zone_mean": zone_emp,
        }
        with open(C.anchor_json(phase, pose), "w", encoding="utf8") as fh:
            json.dump(rec, fh, indent=2)
        summary[pose] = rec
    return summary


def completed(stem, phase):
    return (
        os.path.exists(os.path.join(C.WORK, "stats", C.safe(stem) + ".json"))
        and os.path.exists(os.path.join(C.WORK, "median", phase, C.safe(stem) + ".raw"))
        and os.path.exists(os.path.join(C.WORK, "static", C.safe(stem) + ".bits"))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stage", choices=("clips", "anchors", "all"), default="all")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(C.WORK, exist_ok=True)
    os.makedirs(os.path.join(C.WORK, "tmp"), exist_ok=True)
    os.makedirs(C.EXP2, exist_ok=True)

    clips = C.clip_list()
    by_phase = {p: [] for p in ("day", "morning", "evening", "night")}
    for c in clips:
        by_phase[c["phase"]].append(c)

    if args.stage in ("clips", "all"):
        done = 0

        def todo(rows):
            nonlocal done
            for c in rows:
                if args.limit is not None and done >= args.limit:
                    return False
                if not args.force and completed(c["stem"], c["phase"]):
                    continue
                yield c
                done += 1
            return True

        # Day bases first: their union is reused by __morning/__evening copies.
        order = sorted(by_phase["day"], key=lambda x: x["stem"])
        for c in todo(order):
            static = None
            marker = os.path.join(C.WORK, "static", C.safe(c["stem"]) + ".bits")
            if os.path.exists(marker) and not args.force:
                static = load_clip_static(c["stem"])
            t0 = time.time()
            rec = process_clip(c, static, C.load_rgb(C.PLATE["day"]) if static is None else None)
            print(f"[day] {c['stem']} {rec['frames']}f static={rec['static_px']} {time.time()-t0:.1f}s", flush=True)

        for phase in ("morning", "evening"):
            for c in todo(sorted(by_phase[phase], key=lambda x: x["stem"])):
                base = c["stem"].split("__")[0]
                base_bits = os.path.join(C.WORK, "static", C.safe(base) + ".bits")
                if os.path.exists(base_bits):
                    static = load_clip_static(base)
                else:
                    union = dog_union_self(c["path"], int(c["frames"]))
                    static = ~union
                    print(f"[{phase}] {c['stem']} no day base, self-background union", flush=True)
                t0 = time.time()
                process_clip(c, static, None)
                print(f"[{phase}] {c['stem']} {time.time()-t0:.1f}s", flush=True)

        for c in todo(sorted(by_phase["night"], key=lambda x: x["stem"])):
            t0 = time.time()
            process_clip(c, None, C.load_rgb(C.PLATE["night"]))
            print(f"[night] {c['stem']} {time.time()-t0:.1f}s", flush=True)

        missing = [c["stem"] for c in clips if not completed(c["stem"], c["phase"])]
        if missing:
            print(f"{len(missing)} clips left: {', '.join(missing[:8])}{' ...' if len(missing)>8 else ''}", flush=True)
            if args.stage == "clips":
                return

    if args.stage in ("anchors", "all"):
        missing = [c["stem"] for c in clips if not completed(c["stem"], c["phase"])]
        if missing:
            raise SystemExit(f"cannot build anchors, {len(missing)} clips incomplete: {missing[:8]}")

        # Phase empirical static anchors.
        os.makedirs(os.path.join(C.EXP2, "anchors"), exist_ok=True)
        phase_summary = {}
        for phase in ("day", "morning", "evening", "night"):
            rows = sorted(by_phase[phase], key=lambda x: x["stem"])
            plate = C.load_rgb(C.PLATE[phase])
            emp, filled = phase_static_median(phase, rows, plate)
            png = C.static_png(phase)
            Image.fromarray(emp, "RGB").save(png)
            phase_summary[phase] = {
                "clips": len(rows),
                "filled_px": filled,
                "png": os.path.relpath(png, C.ROOT).replace("\\", "/"),
            }
            print(f"[{phase}] empirical static from {len(rows)} clips, filled {filled}px", flush=True)

            poses = set()
            for c in rows:
                for key in ("poseStart", "poseEnd"):
                    v = c.get(key)
                    if v:
                        poses.add(v)
            ratio = C.phase_ratio(phase)
            anchors = build_pose_anchors(phase, emp, poses, ratio, rows)
            phase_summary[phase]["poses"] = sorted(anchors)
            phase_summary[phase]["anchors"] = {p: anchors[p]["png"] for p in anchors}
            phase_summary[phase]["canon_sources"] = {p: anchors[p]["canon_source"] for p in anchors}

        with open(os.path.join(C.EXP2, "anchors", "anchors.json"), "w", encoding="utf8") as fh:
            json.dump({
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": "per-pixel median of per-clip body-frame medians; dog swept area excluded; canon kept inside canon dog region",
                "body_exclude_frames": C.BODY,
                "body_sample_max": 24,
                "phases": phase_summary,
            }, fh, indent=2)
        print("done", os.path.join(C.EXP2, "anchors"))


if __name__ == "__main__":
    main()
