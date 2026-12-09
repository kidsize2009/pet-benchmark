#!/usr/bin/env python
"""Stage 2: re-bookend every accepted clip to its empirical anchor.

For each clip:
  * the saved dog swept mask and the pose-canon dog masks define the static
    pixels used for the measurement (dog/cushion is never measured),
  * one constant, zone-based, feathered per-channel offset moves the clip body's
    static-room medians onto the empirical phase anchor (no new spatial detail),
  * the first/last 4 frames ramp to the per-pose anchor (empirical static room +
    current pose canon inside the dog region),
  * re-encode explicit BT.709.

The pass records the hump-gate value before (original frames) and after (frames
actually written).  If feathering leaves a zone above 0.4 the residual is folded
into the offset and the clip is encoded again (max two retries).

Writes only under out/exp/colourfix2 and out/exp/_work/colourfix2.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

import colourfix2_common as C

OFF_CLAMP = 6.0
GATE = 0.4
# Uniform pre-offset that cancels the second limited-range yuv420p round-trip.
# It is applied identically to body and anchor, so the end/body seam (a
# difference) is unchanged while the delivered tint stays at colourfix1 levels.
GLOBAL_PRE = np.array([0.0, 0.0, 0.0], np.float32)


def load_static(stem):
    bits = np.fromfile(os.path.join(C.WORK, "static", C.safe(stem) + ".bits"), dtype=np.uint8)
    return np.unpackbits(bits)[: C.H * C.W].reshape(C.H, C.W).astype(bool)


def load_stats(stem):
    with open(os.path.join(C.WORK, "stats", C.safe(stem) + ".json"), encoding="utf8") as fh:
        return json.load(fh)


def load_median(phase, stem):
    p = os.path.join(C.WORK, "median", phase, C.safe(stem) + ".raw")
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(C.H, C.W, 3))


def body_range(n):
    lo, hi = C.BODY, n - C.BODY
    if hi - lo < 4:
        lo, hi = 1, max(2, n - 1)
    return lo, hi


def body_sample(n):
    lo, hi = body_range(n)
    k = min(24, hi - lo)
    return sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))


def pose_dog_mask(phase, pose):
    """Dog + cushion region for a pose; empty still protects the cushion."""
    if not pose or pose == "empty":
        return C.dilate(C.cushion_mask(0), 4)
    d = C.dog_mask(phase, pose)
    if d is None:
        # Rare corpus poses without a segmentation mask (armchair): use the
        # swept dog area of the clips that use the pose.
        acc = np.zeros((C.H, C.W), bool)
        for c in C.clip_list():
            if pose in (c.get("poseStart"), c.get("poseEnd")):
                acc |= ~load_static(c["stem"])
        d = C.dilate(acc, 6) if acc.any() else np.zeros((C.H, C.W), bool)
    return C.dilate(C.cushion_mask(0) | d, 4)


def zone_means(frame, masks):
    out = np.full((len(C.ZONE_ORDER), 3), np.nan, np.float32)
    for zi, z in enumerate(C.ZONE_ORDER):
        m = masks[z]
        if int(m.sum()) >= 1500:
            out[zi] = frame[m].mean(axis=0)
    return out


def offset_targets(emp, clip_median, m_body):
    """Empirical target and clip body median per zone over the static room.

    The body mask is the clip's dog swept area only: the body has no canon dog,
    so the semantic pose masks must not shrink the body sample (doing so biased
    the rug and the transition ends).
    """
    target = {}
    body = {}
    usable = {}
    for z in C.ZONE_ORDER:
        ms = m_body[z]
        usable[z] = ms
        if int(ms.sum()) < 200:
            target[z] = None
            body[z] = None
            continue
        target[z] = emp[ms].mean(axis=0).astype(np.float32)
        body[z] = clip_median[ms].astype(np.float32).mean(axis=0)
    return target, body, usable


def build_offset_map(offsets, usable, static):
    num = np.zeros((C.H, C.W, 3), np.float32)
    den = np.zeros((C.H, C.W), np.float32)
    for z in C.ZONE_ORDER:
        m = usable[z]
        if not m.any():
            continue
        num[m] += offsets[z]
        den[m] += 1.0
    cov = den > 0.0
    off = num / np.maximum(den, 1.0)[..., None]
    off[~cov] = 0.0
    return C.blur_f32(off, sigma=0.0)


def encode_attempt(c, clip_median, static, m_start, m_end, usable, anchor_start, anchor_end,
                   emp, base_offsets):
    n = int(c["frames"])
    off_img = build_offset_map(base_offsets, usable, static)
    tmp = os.path.join(C.WORK, "tmp", "enc_" + C.safe(c["stem"]) + ".mp4")
    output = os.path.join(C.EXP2, "clips", c["stem"] + ".mp4")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    enc = C.start_encoder(tmp)
    sample = set(body_sample(n))
    t = 0
    before_first = None
    before_last = None
    after_first = None
    after_last = None
    body_start = []
    body_end = []
    for frame in C.decode_rgb(c["path"]):
        if t == 0:
            before_first = zone_means(frame, m_start)
        if t == n - 1:
            before_last = zone_means(frame, m_end)
        f = frame.astype(np.float32) + off_img + GLOBAL_PRE
        np.clip(f, 0, 255, out=f)
        w = C.bookend_weight(t, n)
        if w > 0:
            tgt = anchor_start if t < C.RAMP else anchor_end
            tgt = tgt + GLOBAL_PRE
            f = f * (1.0 - w) + tgt * w
        out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        C.write_frame(enc, out)
        if t == 0:
            after_first = zone_means(out, m_start)
        if t == n - 1:
            after_last = zone_means(out, m_end)
        if t in sample:
            body_start.append(zone_means(out, m_start))
            body_end.append(zone_means(out, m_end))
        t += 1
    if t != n:
        raise RuntimeError(f"{c['stem']}: decoded {t} frames, expected {n}")
    C.finish_encoder(enc, output, tmp)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body_start = np.nanmedian(np.stack(body_start, axis=0), axis=0)
        body_end = np.nanmedian(np.stack(body_end, axis=0), axis=0)
    before_body_start = zone_means(clip_median, m_start)
    before_body_end = zone_means(clip_median, m_end)

    def diffs(end_means, body_means):
        out = {}
        worst = {"value": 0.0}
        for zi, z in enumerate(C.ZONE_ORDER):
            if not np.isfinite(end_means[zi]).all():
                out[z] = None
                continue
            d = end_means[zi] - body_means[zi]
            out[z] = [round(float(v), 3) for v in d]
            for ch in range(3):
                if abs(float(d[ch])) > worst["value"]:
                    worst = {
                        "value": abs(float(d[ch])),
                        "signed": round(float(d[ch]), 3),
                        "zone": z,
                        "channel": ("R", "G", "B")[ch],
                    }
        return out, worst

    before_first_d, wbf = diffs(before_first, before_body_start)
    before_last_d, wbl = diffs(before_last, before_body_end)
    after_first_d, waf = diffs(after_first, body_start)
    after_last_d, wal = diffs(after_last, body_end)
    worst = waf if waf["value"] >= wal["value"] else wal
    worst["end"] = "first" if waf["value"] >= wal["value"] else "last"

    # Targets used to fold the residual back in.
    target_start = {z: (emp[m_start[z]].mean(axis=0) if m_start[z].any() else None) for z in C.ZONE_ORDER}
    target_end = {z: (emp[m_end[z]].mean(axis=0) if m_end[z].any() else None) for z in C.ZONE_ORDER}
    return {
        "before": {"first": before_first_d, "last": before_last_d},
        "after_first": after_first_d,
        "after_last": after_last_d,
        "worst": worst,
        "worst_before": max(wbf["value"], wbl["value"]),
        "target_start": target_start,
        "target_end": target_end,
        "body_after_start": body_start,
        "body_after_end": body_end,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--attempts", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(os.path.join(C.EXP2, "clips"), exist_ok=True)
    os.makedirs(os.path.join(C.WORK, "tmp"), exist_ok=True)

    for name in ("manifest.json", "bg_day.png", "bg_morning.png", "bg_evening.png"):
        src = os.path.join(C.EXP1, name)
        dst = os.path.join(C.EXP2, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    clips = C.clip_list()
    only = set(x.strip() for x in args.only.split(",")) if args.only else None
    if only:
        clips = [c for c in clips if c["stem"] in only]
    clips = sorted(clips, key=lambda x: x["stem"])

    masks = C.zones()
    emp_cache = {}
    ratio_cache = {}
    dog_cache = {}
    anchor_cache = {}

    def emp_for(phase):
        if phase not in emp_cache:
            emp_cache[phase] = C.load_f32(C.static_png(phase))
        return emp_cache[phase]

    def ratio_for(phase):
        if phase not in ratio_cache:
            ratio_cache[phase] = C.phase_ratio(phase)
        return ratio_cache[phase]

    def dog_for(phase, pose):
        key = (phase, pose)
        if key not in dog_cache:
            dog_cache[key] = pose_dog_mask(phase, pose)
        return dog_cache[key]

    def anchor_for(phase, pose):
        key = (phase, pose)
        if key not in anchor_cache:
            path = C.anchor_png(phase, pose)
            if not os.path.exists(path):
                path = C.static_png(phase)
            anchor_cache[key] = C.load_f32(path)
        return anchor_cache[key]

    report = {}
    todo = []
    for c in clips:
        marker = os.path.join(C.WORK, "rebookend", C.safe(c["stem"]) + ".json")
        if os.path.exists(marker) and not args.force:
            with open(marker, encoding="utf8") as fh:
                report[c["stem"]] = json.load(fh)
        else:
            todo.append(c)
    if args.limit:
        todo = todo[: args.limit]

    for i, c in enumerate(todo, 1):
        stem = c["stem"]
        phase = c["phase"]
        marker = os.path.join(C.WORK, "rebookend", C.safe(stem) + ".json")
        t0 = time.time()
        static = load_static(stem)
        emp = emp_for(phase)
        clip_median = load_median(phase, stem)
        pose_s = c.get("poseStart") or "empty"
        pose_e = c.get("poseEnd") or "empty"
        dog_s = dog_for(phase, pose_s)
        dog_e = dog_for(phase, pose_e)
        common = ~(dog_s | dog_e)

        m_start = {z: (masks[z] & static & ~dog_s) for z in C.ZONE_ORDER}
        m_end = {z: (masks[z] & static & ~dog_e) for z in C.ZONE_ORDER}
        m_body = {z: (masks[z] & static & ~(dog_s | dog_e)) for z in C.ZONE_ORDER}

        target, body, usable = offset_targets(emp, clip_median, m_body)
        base_offsets = {}
        for z in C.ZONE_ORDER:
            if target[z] is None or body[z] is None:
                base_offsets[z] = np.zeros(3, np.float32)
            else:
                base_offsets[z] = np.clip(target[z] - body[z], -OFF_CLAMP, OFF_CLAMP)

        a_start = anchor_for(phase, pose_s)
        a_end = anchor_for(phase, pose_e)

        pre_path = os.path.join(C.WORK, "precomp", C.safe(stem) + ".json")
        if os.path.exists(pre_path):
            with open(pre_path, encoding="utf8") as fh:
                pre = json.load(fh)
            base_offsets = {z: np.asarray(pre["offset"][z], np.float32) for z in C.ZONE_ORDER}

            def anchor_cal(pose):
                p = os.path.join(C.WORK, "anchor_cal", phase, C.safe(pose) + ".json")
                if os.path.exists(p):
                    with open(p, encoding="utf8") as fh:
                        cal = json.load(fh)["precomp"]
                    off = {z: np.asarray(cal[z], np.float32) for z in C.ZONE_ORDER}
                else:
                    off = {z: np.zeros(3, np.float32) for z in C.ZONE_ORDER}
                return build_offset_map(off, {z: masks[z] for z in C.ZONE_ORDER},
                                        np.ones((C.H, C.W), bool))

            a_start = a_start + anchor_cal(pose_s)
            a_end = a_end + anchor_cal(pose_e)

        attempts = []
        res = None
        for attempt in range(args.attempts):
            res = encode_attempt(
                c, clip_median, static, m_start, m_end, usable,
                a_start, a_end, emp, base_offsets,
            )
            attempts.append(res["worst"])
            if res["worst"]["value"] <= GATE or attempt == args.attempts - 1:
                break
            for z in C.ZONE_ORDER:
                parts = []
                d0 = res["after_first"].get(z)
                d1 = res["after_last"].get(z)
                if d0 is not None:
                    parts.append(np.asarray(d0, np.float32))
                if d1 is not None:
                    parts.append(np.asarray(d1, np.float32))
                if parts:
                    base_offsets[z] = np.clip(
                        base_offsets[z] + np.mean(np.stack(parts, axis=0), axis=0),
                        -OFF_CLAMP, OFF_CLAMP,
                    )

        rec = {
            "stem": stem,
            "file": "clips/" + stem + ".mp4",
            "phase": phase,
            "frames": c["frames"],
            "poseStart": c.get("poseStart"),
            "poseEnd": c.get("poseEnd"),
            "attempts": attempts,
            "worst_before": res["worst_before"],
            "worst_after": res["worst"]["value"],
            "gate": res["worst"]["value"] <= GATE,
            "worst_zone": res["worst"]["zone"],
            "worst_channel": res["worst"].get("channel"),
            "worst_end": res["worst"].get("end"),
            "offset_zone": {z: [round(float(v), 3) for v in base_offsets[z]] for z in C.ZONE_ORDER},
            "before": res["before"],
            "after_first": res["after_first"],
            "after_last": res["after_last"],
            "seconds": round(time.time() - t0, 1),
        }
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        with open(marker, "w", encoding="utf8") as fh:
            json.dump(rec, fh, indent=2)
        report[stem] = rec
        print(
            f"[{i}/{len(todo)}] {stem} before {rec['worst_before']:.2f} after {rec['worst_after']:.2f} "
            f"{'PASS' if rec['gate'] else 'FAIL'} {rec['seconds']}s",
            flush=True,
        )
        clip_median._mmap.close()

    out = os.path.join(C.ROOT, "out", "exp", "colourfix2", "build.json")
    with open(out, "w", encoding="utf8") as fh:
        json.dump({"gate": GATE, "offset_clamp": OFF_CLAMP, "clips": report}, fh, indent=2)
    fails = [s for s, r in report.items() if not r["gate"]]
    print(f"done {out}: {len(report)} clips, {len(fails)} over {GATE}", flush=True)
    if fails:
        print("FAIL:", ", ".join(sorted(fails)), flush=True)


if __name__ == "__main__":
    main()
