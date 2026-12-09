#!/usr/bin/env python
"""Frame-by-frame colour audit of the shipped Mikki pack.

Decodes every clip as the phone does: limited (tv) range, BT.709, full-range
RGB24. Excludes the dog with a per-frame plate difference + motion mask, unions
the mask over the clip, then measures static-zone RGB/luma against the phase
plate and the pose canon. Writes partial JSON per clip for resumability.

Usage:
  python colour_audit.py [--workers 6] [--only NAME] [--force]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PACK = os.environ.get("AUDIT_PACK") or r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
BENCH = ROOT
OUT = os.environ.get("AUDIT_OUT") or os.path.join(ROOT, "out", "audit", "colour")
HONOUR_TAGS = os.environ.get("AUDIT_HONOUR_TAGS") == "1"


def decode_matrix(job):
    """Matrix the decoder should use. The phone honours the stream tag; when the
    option is on we do the same. Untagged streams are decoded as BT.601, which
    is the matrix the pack encoder actually used."""
    if not HONOUR_TAGS:
        return "bt709"
    space = (job.get("color_space") or "").lower()
    if "bt709" in space:
        return "bt709"
    return "smpte170m"
PARTIAL = os.path.join(OUT, "partial")
THUMBS = os.path.join(OUT, "thumbs")
MASKS = os.path.join(OUT, "masks")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")

W, H = 720, 1280
FRAME_BYTES = W * H * 3
DOG_T = 22
MOTION_T = 18
SHADOW_T = 6
SHADOW_NEAR = 15
DOG_DILATE = 8
STATIC_DILATE = 2

ZONE_ORDER = [
    "wall_left", "wall_right", "window", "door",
    "armchair_plaid", "cushion_ring", "rug", "floor",
]
PHASE_PLATE = {
    "day": os.path.join(PACK, "bg_day.png"),
    "morning": os.path.join(PACK, "bg_morning.png"),
    "evening": os.path.join(PACK, "bg_evening.png"),
    "night": os.path.join(BENCH, "out", "base-pack", "b4", "plates", "night_empty.png"),
}
CANON_PATHS = {
    "day_empty": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_empty.png"),
    "day_standing": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_standing.png"),
    "day_sitting": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_sitting.png"),
    "day_lying": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_lying.png"),
    "day_sleeping": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_sleeping.png"),
    "day_standing_toy": os.path.join(BENCH, "out", "base-pack", "b7", "bookend", "canon", "day_standing_toy.png"),
    "day_rest": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "day_rest.png"),
    "day_window": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "day_window.png"),
    "day_sleep_side": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "day_sleep_side.png"),
    "night_rest": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "night_rest.png"),
    "night_sleeping": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "night_sleeping.png"),
    "night_sleep_side": os.path.join(BENCH, "out", "base-pack", "b4", "bookend-canon", "night_sleep_side.png"),
    "night_lying": os.path.join(BENCH, "out", "base-pack", "b5", "bookend-canon", "night_lying.png"),
    "day_door": os.path.join(BENCH, "out", "base-pack", "b6", "bookend", "canon", "day_door.png"),
    "day_door_wait": os.path.join(BENCH, "out", "base-pack", "b6", "bookend", "canon", "day_door_wait.png"),
    "day_bowls": os.path.join(BENCH, "out", "base-pack", "b6", "bookend", "canon", "day_bowls.png"),
    "day_bowls_eat": os.path.join(BENCH, "out", "base-pack", "b6", "bookend", "canon", "day_bowls_eat.png"),
    "day_window_sill": os.path.join(BENCH, "out", "base-pack", "b6", "bookend", "canon", "day_window_sill.png"),
}

G = {}


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def max3(a):
    return np.maximum(a[..., 0], np.maximum(a[..., 1], a[..., 2]))


def dilate(mask, radius):
    """Separable square dilation, implemented with in-place shifted ORs."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    m = mask.copy()
    for i in range(1, radius + 1):
        m[i:, :] |= mask[:-i, :]
        m[:-i, :] |= mask[i:, :]
        m[:, i:] |= mask[:, :-i]
        m[:, :-i] |= mask[:, i:]
    return m


def init_worker():
    with open(os.path.join(OUT, "zones.json"), encoding="utf8") as fh:
        z = json.load(fh)
    G["zones"] = {}
    for name in ZONE_ORDER:
        m = np.asarray(Image.open(os.path.join(OUT, f"zone_{name}.png")).convert("L")) > 127
        G["zones"][name] = {
            "mask": m,
            "area": int(m.sum()),
            "spec": z["zones"][name],
        }
    G["plates"] = {p: load_rgb(path) for p, path in PHASE_PLATE.items()}
    G["plate_i16"] = {p: v.astype(np.int16) for p, v in G["plates"].items()}
    G["canons"] = {}
    G["canon_dog"] = {}
    for name, path in CANON_PATHS.items():
        if not os.path.exists(path):
            continue
        img = load_rgb(path)
        G["canons"][name] = img
        plate_key = "night" if name.startswith("night") else "day"
        p16 = G["plates"][plate_key].astype(np.int16)
        res = img.astype(np.int16) - p16
        med = np.median(res[::8, ::8].reshape(-1, 3), axis=0).astype(np.int16)
        dog = max3(np.abs(res - med)) > 8
        G["canon_dog"][name] = dilate(dog, 10)
    # Existing dog masks: only used to grow a detected dog, never on their own.
    static = np.zeros((H, W), bool)
    patterns = [
        os.path.join(BENCH, "out", "base-pack", "b4", "work", "masks", "*_dog_mask.png"),
        os.path.join(BENCH, "out", "base-pack", "b4", "seedance", "side-sleep-seedance", "masks", "night_s*.png"),
        os.path.join(BENCH, "out", "taksa2-base", "masks", "*.png"),
    ]
    import glob
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                m = np.asarray(Image.open(path).convert("L")) > 10
                if m.shape == (H, W):
                    static |= m
            except Exception:
                pass
    G["static_dog"] = dilate(static, STATIC_DILATE)
    G["static_dog_small"] = G["static_dog"][::2, ::2]


def decode_rgb(path, matrix="bt709"):
    cmd = [
        FFMPEG, "-v", "error", "-i", path,
        "-vf", f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=FRAME_BYTES)


def read_frame(proc, buf):
    got = 0
    while got < FRAME_BYTES:
        chunk = proc.stdout.read(FRAME_BYTES - got)
        if not chunk:
            return None
        buf[got:got + len(chunk)] = chunk
        got += len(chunk)
    return np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3)


def canon_for(pose, phase):
    """Return (canon image key, relight offset needed), or (None, False)."""
    if not pose or pose == "empty" or pose == "armchair":
        return None, False
    if phase == "night":
        mapping = {
            "lying": "night_lying",
            "sleeping": "night_sleeping",
            "night_lying": "night_lying",
            "night_rest": "night_rest",
            "night_sleeping": "night_sleeping",
            "night_sleep_side": "night_sleep_side",
        }
        if pose in mapping and mapping[pose] in G["canons"]:
            return mapping[pose], False
        if pose in G["canons"]:
            return pose, False
    key = pose if pose.startswith("day_") else "day_" + pose
    if key in G["canons"]:
        return key, phase != "day"
    return None, False


def process_clip(job):
    t0 = time.time()
    file = job["file"]
    path = job["path"]
    phase = job["phase"]
    sid = safe_name(job["display_id"])
    partial_path = os.path.join(PARTIAL, sid + ".json")
    if os.path.exists(partial_path) and not job.get("force"):
        try:
            with open(partial_path, encoding="utf8") as fh:
                rec = json.load(fh)
            return {"display_id": job["display_id"], "skipped": True, "score": rec.get("score", 0.0)}
        except Exception:
            pass

    plate = G["plates"][phase]
    plate16s = G["plate_i16"][phase][::2, ::2]
    matrix = decode_matrix(job)
    proc = decode_rgb(path, matrix)
    buf = bytearray(FRAME_BYTES)
    prev_small = None
    union_small = np.zeros((H // 2, W // 2), bool)
    n = 0
    peaks = []
    first = last = None
    try:
        while True:
            f = read_frame(proc, buf)
            if f is None:
                break
            small = f[::2, ::2].astype(np.int16)
            res = small - plate16s
            # Global tint is removed before local dog detection: a whole-frame
            # grade must not be mistaken for the dog.
            med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
            dev = max3(np.abs(res - med))
            dog = dev > DOG_T
            if prev_small is not None:
                dog |= max3(np.abs(small - prev_small)) > MOTION_T
            else:
                dog |= max3(np.abs(res)) > DOG_T
            # Existing pose masks only corroborate a local detection.
            if (dog & G["static_dog_small"]).sum() > 125:
                dog |= G["static_dog_small"]
            # Soft shadow and motion halo around the dog. A difference of only
            # 6-15 levels is invisible to the dog threshold but would otherwise
            # leak into the rug and floor zones as fake drift.
            near = dilate(dog, SHADOW_NEAR)
            res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
            dog |= near & ((res_l < -SHADOW_T) | (dev > 10))
            dog = dilate(dog, DOG_DILATE // 2)
            union_small |= dog
            peaks.append(int(dog.sum()) * 4)
            if n == 0:
                first = f.copy()
            last = f.copy()
            prev_small = small.copy()
            n += 1
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf8", "replace")
        proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg {file}: {err[-800:]}")

    union_dog = np.repeat(np.repeat(union_small, 2, axis=0), 2, axis=1)
    Image.fromarray((union_dog * 255).astype(np.uint8), "L").save(
        os.path.join(MASKS, sid + ".png")
    )

    # Fixed analysis mask per zone: static pixels never covered by the dog.
    visible = {}
    ref = {}
    canon_means = {}
    canon_start_key, canon_start_relight = canon_for(job.get("poseStart"), phase)
    canon_end_key, canon_end_relight = canon_for(job.get("poseEnd"), phase)
    for zname in ZONE_ORDER:
        m = G["zones"][zname]["mask"] & ~union_dog
        count = int(m.sum())
        area = G["zones"][zname]["area"]
        visible[zname] = m
        if count < 2000 or count < 0.08 * area:
            ref[zname] = None
            continue
        ref[zname] = plate[m].mean(axis=0).astype(np.float32)

    def canon_mean(key, relight, zname, m):
        if key is None:
            return ref[zname]
        img = G["canons"].get(key)
        if img is None:
            return ref[zname]
        cm = m & ~G["canon_dog"][key]
        if int(cm.sum()) < 200:
            cm = m
        val = img[cm].mean(axis=0).astype(np.float32)
        if relight:
            val = val + (plate[cm].mean(axis=0).astype(np.float32)
                         - G["plates"]["day"][cm].mean(axis=0).astype(np.float32))
        return val

    for zname in ZONE_ORDER:
        m = visible[zname]
        if ref[zname] is None:
            canon_means[zname] = {"first": None, "last": None}
            continue
        cs = canon_mean(canon_start_key, canon_start_relight, zname, m)
        ce = canon_mean(canon_end_key, canon_end_relight, zname, m)
        canon_means[zname] = {"first": cs.tolist(), "last": ce.tolist()}

    # Second pass: zone means over the fixed masks.
    proc = decode_rgb(path, matrix)
    means = np.zeros((n, len(ZONE_ORDER), 4), np.float32)
    t = 0
    try:
        while t < n:
            f = read_frame(proc, buf)
            if f is None:
                break
            for zi, zname in enumerate(ZONE_ORDER):
                m = visible[zname]
                if not m.any():
                    means[t, zi, :] = np.nan
                    continue
                p = f[m].mean(axis=0).astype(np.float32)
                means[t, zi, 0:3] = p
                means[t, zi, 3] = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
            t += 1
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf8", "replace")
        proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg {file} (pass 2): {err[-800:]}")
    if t != n:
        raise RuntimeError(f"{file}: decoded {t} frames in pass 2, expected {n}")

    # First/last zone means.
    first_means = means[0] if n else None
    last_means = means[n - 1] if n else None

    zones_out = {}
    clips_best = []
    worst_all = {"value": -1.0, "frame": 0, "zone": None}
    for zi, zname in enumerate(ZONE_ORDER):
        m = visible[zname]
        if ref[zname] is None:
            zones_out[zname] = {
                "valid": False, "pixels": int(m.sum()),
                "tint": None, "drift": None, "flicker": None,
                "seam": None, "worst_frame": None,
            }
            continue
        series = means[:, zi, :]
        r = ref[zname]
        # Tint: mean offset over the whole clip.
        tint_vec = series[:, :3].mean(axis=0) - r[:3]
        tint = float(np.abs(tint_vec).max())
        tint_luma = float(series[:, 3].mean() - np.array([0.299 * r[0] + 0.587 * r[1] + 0.114 * r[2]]).item())
        # Drift: max-min of the zone mean over time.
        ranges = series.max(axis=0) - series.min(axis=0)
        drift = float(ranges[:3].max())
        drift_luma = float(ranges[3])
        # Flicker: p95 of frame-to-frame max-channel change.
        diffs = np.abs(np.diff(series[:, :3], axis=0)).max(axis=1) if n > 1 else np.zeros(1, np.float32)
        flicker = float(np.percentile(diffs, 95))
        flicker_luma = float(np.percentile(
            np.abs(np.diff(series[:, 3])) if n > 1 else np.zeros(1, np.float32), 95
        ))
        # Seam: first and last frame against their pose canon.
        seam_first = seam_last = float("nan")
        cs = canon_means[zname]["first"]
        ce = canon_means[zname]["last"]
        if cs is not None:
            seam_first = float(np.abs(first_means[zi, :3] - np.asarray(cs, np.float32)).max())
        if ce is not None:
            seam_last = float(np.abs(last_means[zi, :3] - np.asarray(ce, np.float32)).max())
        seam = float(np.nanmax([seam_first, seam_last]))
        # Worst frame for this zone.
        dev = np.abs(series[:, :3] - r[:3]).max(axis=1)
        wi = int(np.nanargmax(dev))
        wv = float(dev[wi])
        if wv > worst_all["value"]:
            worst_all = {"value": wv, "frame": wi, "zone": zname}
        zones_out[zname] = {
            "valid": True,
            "pixels": int(m.sum()),
            "tint": round(tint, 4),
            "tint_vec": [round(float(v), 4) for v in tint_vec],
            "tint_luma": round(tint_luma, 4),
            "drift": round(drift, 4),
            "drift_luma": round(drift_luma, 4),
            "flicker": round(flicker, 4),
            "flicker_luma": round(flicker_luma, 4),
            "seam": round(seam, 4),
            "seam_first": None if np.isnan(seam_first) else round(seam_first, 4),
            "seam_last": None if np.isnan(seam_last) else round(seam_last, 4),
            "worst_frame": wi,
            "worst_value": round(wv, 4),
            "ref": [round(float(v), 4) for v in r[:3]],
            "ref_luma": round(float(0.299 * r[0] + 0.587 * r[1] + 0.114 * r[2]), 4),
            "canon_first": cs,
            "canon_last": ce,
        }
        clips_best.append((zname, tint, drift, seam, flicker))

    score = 0.0
    worst_metric = None
    worst_zone = None
    for zname, tint, drift, seam, flicker in clips_best:
        for metric, val in (("tint", tint), ("drift", drift), ("seam", seam)):
            if val > score:
                score, worst_metric, worst_zone = float(val), metric, zname
    flags = {
        "tint": any(z["valid"] and z["tint"] > 1.5 for z in zones_out.values()),
        "drift": any(z["valid"] and z["drift"] > 1.5 for z in zones_out.values()),
        "flicker": any(z["valid"] and z["flicker"] > 1.0 for z in zones_out.values()),
        "seam": any(z["valid"] and z["seam"] > 1.0 for z in zones_out.values()),
        "colour_tag": bool(job.get("colour_tag_flags")),
    }
    rec = {
        "display_id": job["display_id"],
        "file": file,
        "stem": job["stem"],
        "phase": phase,
        "manifest_ids": job.get("manifest_ids"),
        "manifest_phases": job.get("manifest_phases"),
        "poseStart": job.get("poseStart"),
        "poseEnd": job.get("poseEnd"),
        "family": job.get("family"),
        "caveat": job.get("caveat"),
        "in_manifest": job.get("in_manifest"),
        "fps": job.get("fps"),
        "frames": n,
        "duration": job.get("duration"),
        "colour_range": job.get("color_range"),
        "colour_space": job.get("color_space"),
        "colour_transfer": job.get("color_transfer"),
        "colour_primaries": job.get("color_primaries"),
        "pix_fmt": job.get("pix_fmt"),
        "colour_tag_flags": job.get("colour_tag_flags") or [],
        "dog_px_mean": round(float(np.mean(peaks)), 1) if peaks else 0.0,
        "dog_px_max": int(max(peaks)) if peaks else 0,
        "score": round(score, 4),
        "worst_metric": worst_metric,
        "worst_zone": worst_zone,
        "worst_frame": worst_all["frame"],
        "worst_value": round(worst_all["value"], 4),
        "flags": flags,
        "zones": zones_out,
        "series": [[[round(float(v), 3) for v in row] for row in means[i]] for i in range(n)],
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(partial_path, "w", encoding="utf8") as fh:
        json.dump(rec, fh, separators=(",", ":"))

    # Three thumbnails: reference plate, worst frame, background difference x8.
    try:
        if worst_all["frame"] == 0:
            worst = first
        elif worst_all["frame"] == n - 1:
            worst = last
        else:
            worst = extract_frame(path, worst_all["frame"], matrix)
        make_thumbs(sid, plate, worst, union_dog)
    except Exception as exc:
        rec["thumb_error"] = str(exc)[-300:]

    return {
        "display_id": job["display_id"],
        "skipped": False,
        "score": rec["score"],
        "frames": n,
        "elapsed_s": rec["elapsed_s"],
    }


def extract_frame(path, index, matrix="bt709"):
    cmd = [
        FFMPEG, "-v", "error", "-i", path,
        "-vf", f"select=eq(n\\,{index}),scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
        "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0 or len(p.stdout) < FRAME_BYTES:
        raise RuntimeError((p.stderr or b"").decode("utf8", "replace")[-500:])
    return np.frombuffer(p.stdout[:FRAME_BYTES], np.uint8).reshape(H, W, 3).copy()


def make_thumbs(sid, plate, worst, dog_mask):
    tw, th = 160, 284
    ref_img = Image.fromarray(plate).resize((tw, th), Image.LANCZOS)
    worst_img = Image.fromarray(worst).resize((tw, th), Image.LANCZOS)
    diff = np.abs(worst.astype(np.int16) - plate.astype(np.int16))
    diff[dog_mask] = 0
    diff = np.clip(diff.astype(np.float32) * 8.0, 0, 255).astype(np.uint8)
    diff_img = Image.fromarray(diff).resize((tw, th), Image.LANCZOS)
    ref_img.save(os.path.join(THUMBS, sid + "_ref.jpg"), quality=82)
    worst_img.save(os.path.join(THUMBS, sid + "_worst.jpg"), quality=82)
    diff_img.save(os.path.join(THUMBS, sid + "_diff.jpg"), quality=82)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default=None, help="substring of file name")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(PARTIAL, exist_ok=True)
    os.makedirs(THUMBS, exist_ok=True)
    os.makedirs(MASKS, exist_ok=True)
    data = json.load(open(os.path.join(OUT, "clips_input.json"), encoding="utf8"))
    jobs = data["clips"]
    if args.only:
        needles = [x.strip().lower() for x in args.only.split(",") if x.strip()]
        jobs = [j for j in jobs if any(n in j["file"].lower() or n in j["display_id"].lower() for n in needles)]
    if args.limit:
        jobs = jobs[:args.limit]
    for j in jobs:
        j["force"] = args.force
    print(f"{len(jobs)} clips, {args.workers} workers", flush=True)
    t0 = time.time()
    results = []
    if args.workers <= 1:
        init_worker()
        for i, job in enumerate(jobs, 1):
            try:
                r = process_clip(job)
            except Exception:
                traceback.print_exc()
                continue
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r['display_id']} score={r['score']:.2f} frames={r.get('frames')} {r.get('elapsed_s')}s", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as ex:
            futs = {ex.submit(process_clip, j): j for j in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                job = futs[fut]
                try:
                    r = fut.result()
                except Exception:
                    print(f"[{i}/{len(jobs)}] FAILED {job['display_id']}", flush=True)
                    traceback.print_exc()
                    continue
                results.append(r)
                print(f"[{i}/{len(jobs)}] {r['display_id']} score={r['score']:.2f} {r.get('elapsed_s')}s", flush=True)
    print(f"done {len(results)}/{len(jobs)} in {time.time()-t0:.1f}s", flush=True)
    failed = [j["display_id"] for j in jobs if not os.path.exists(os.path.join(PARTIAL, safe_name(j["display_id"]) + ".json"))]
    if failed:
        print("missing partials:", failed, flush=True)


if __name__ == "__main__":
    main()
