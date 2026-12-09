#!/usr/bin/env python
"""Extract first/last frames and endpoint dog masks for exact transition steps."""
import argparse
import json
import os
import subprocess
import concurrent.futures as cf
import traceback

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("AUDIT_OUT") or os.path.join(ROOT, "out", "audit", "colour")
PARTIAL = os.path.join(OUT, "partial")
END = os.path.join(OUT, "endpoints")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
PACK = os.environ.get("AUDIT_PACK") or r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
HONOUR_TAGS = os.environ.get("AUDIT_HONOUR_TAGS") == "1"


def matrix_for(job):
    if not HONOUR_TAGS:
        return "bt709"
    space = (job.get("color_space") or "").lower()
    return "bt709" if "bt709" in space else "smpte170m"
PHASE_PLATE = {
    "day": os.path.join(PACK, "bg_day.png"),
    "morning": os.path.join(PACK, "bg_morning.png"),
    "evening": os.path.join(PACK, "bg_evening.png"),
    "night": os.path.join(ROOT, "out", "base-pack", "b4", "plates", "night_empty.png"),
}
W, H = 720, 1280
FRAME_BYTES = W * H * 3
DOG_T = 22
SHADOW_T = 6
DOG_DILATE = 8


def max3(a):
    return np.maximum(a[..., 0], np.maximum(a[..., 1], a[..., 2]))


def dilate(mask, radius):
    if radius <= 0 or not mask.any():
        return mask.copy()
    m = mask.copy()
    for i in range(1, radius + 1):
        m[i:, :] |= mask[:-i, :]
        m[:-i, :] |= mask[i:, :]
        m[:, i:] |= mask[:, :-i]
        m[:, :-i] |= mask[:, i:]
    return m


def endpoint_mask(frame, plate):
    small = frame[::2, ::2].astype(np.int16)
    p = plate[::2, ::2].astype(np.int16)
    res = small - p
    med = np.median(res[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
    dev = max3(np.abs(res - med))
    dog = dev > DOG_T
    near = dilate(dog, 15)
    res_l = 0.299 * res[..., 0] + 0.587 * res[..., 1] + 0.114 * res[..., 2]
    dog |= near & ((res_l < -SHADOW_T) | (dev > 10))
    dog = dilate(dog, DOG_DILATE // 2)
    return np.repeat(np.repeat(dog, 2, axis=0), 2, axis=1)


def first_frame(path, matrix="bt709"):
    cmd = [FFMPEG, "-v", "error", "-i", path, "-frames:v", "1",
           "-vf", f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode or len(p.stdout) < FRAME_BYTES:
        raise RuntimeError((p.stderr or b"").decode("utf8", "replace")[-500:])
    return np.frombuffer(p.stdout[:FRAME_BYTES], np.uint8).reshape(H, W, 3).copy()


def last_frame(path, n, matrix="bt709"):
    cmd = [FFMPEG, "-v", "error", "-i", path,
           "-vf", f"select=eq(n\\,{n-1}),scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:out_color_matrix={matrix},format=rgb24",
           "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode or len(p.stdout) < FRAME_BYTES:
        raise RuntimeError((p.stderr or b"").decode("utf8", "replace")[-500:])
    return np.frombuffer(p.stdout[:FRAME_BYTES], np.uint8).reshape(H, W, 3).copy()


def work(job):
    sid = job["sid"]
    f1 = os.path.join(END, sid + "_first.bin")
    f2 = os.path.join(END, sid + "_last.bin")
    m1 = os.path.join(END, sid + "_first_mask.png")
    m2 = os.path.join(END, sid + "_last_mask.png")
    if all(os.path.exists(p) for p in (f1, f2, m1, m2)):
        return sid, True
    plate = np.asarray(Image.open(PHASE_PLATE[job["phase"]]).convert("RGB"))
    matrix = matrix_for(job)
    first = first_frame(job["path"], matrix)
    last = last_frame(job["path"], job["frames"], matrix)
    first.tofile(f1)
    last.tofile(f2)
    Image.fromarray((endpoint_mask(first, plate) * 255).astype(np.uint8), "L").save(m1)
    Image.fromarray((endpoint_mask(last, plate) * 255).astype(np.uint8), "L").save(m2)
    return sid, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of display-id substrings")
    args = ap.parse_args()
    os.makedirs(END, exist_ok=True)
    recs = {}
    for name in os.listdir(PARTIAL):
        if not name.endswith(".json") or name.startswith("PROF"):
            continue
        r = json.load(open(os.path.join(PARTIAL, name), encoding="utf8"))
        sid = name[:-5]
        recs[sid] = {
            "sid": sid,
            "path": os.path.join(PACK, r["file"]),
            "phase": r["phase"],
            "frames": r["frames"],
            "color_space": r.get("colour_space"),
        }
    jobs = list(recs.values())
    if args.only:
        needles = [x.strip() for x in args.only.split(",") if x.strip()]
        jobs = [j for j in jobs if any(n in j["sid"] for n in needles)]
    print(len(jobs), "clips", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in cf.as_completed(futs):
            try:
                sid, skipped = fut.result()
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(done, "/", len(jobs), flush=True)
            except Exception:
                print("FAILED", futs[fut]["sid"], flush=True)
                traceback.print_exc()
    print("done", flush=True)


if __name__ == "__main__":
    main()
