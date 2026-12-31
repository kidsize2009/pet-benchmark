#!/usr/bin/env python3
"""Review videos, pass 1: every take of the pack in all its rooms side by side.

One take = one mp4 (window 720x1280 per room, in the order morning, day, evening,
night), with a short piece of the neighbour clip before and after it, joined the
way the app does it (SeamPolicy: 3 mixed frames; RoomFadePass: 660 ms room fade).
Bedtime uses the evening files, so it is not a room of its own here.

  python3 render_pass1.py <packs root base> <packs root plus> <out dir> [--shard i/n] [--budget seconds] [--only id,id]
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qa"))
from pack_frames import Pack  # noqa: E402

W, H, FPS = 720, 1280, 24
PRE, POST = 18, 24
ROOMS = ["morning", "day", "evening", "night"]
PLATE = {"morning": "bg_morning.png", "day": "bg_day.png", "evening": "bg_evening.png", "night": "bg_night.png"}


def take_of(clip):
    return clip["id"].split("__")[0]


def load(base, plus):
    pack = Pack([Path(base), Path(plus)])
    takes, by_room = {}, {r: [] for r in ROOMS}
    for folder, clip in pack.clips:
        if clip["phase"] not in ROOMS:
            continue
        by_room[clip["phase"]].append((folder, clip))
        takes.setdefault(take_of(clip), {}).setdefault(clip["phase"], (folder, clip))
    return pack, takes, by_room


def loop(clip):
    return clip["kind"] == "idle" and clip["poseStart"] == clip["poseEnd"]


def neighbour(clip, by_room, before):
    """The clip that plays before (or after) this one: a still loop of the pose if there is one."""
    if loop(clip):
        return None                                      # the loop itself
    pose = clip["poseStart"] if before else clip["poseEnd"]
    side = "poseEnd" if before else "poseStart"
    pool = [(f, c) for f, c in by_room[clip["phase"]] if c[side] == pose and take_of(c) != take_of(clip)]
    for want in (lambda c: loop(c) and not c.get("hiddenOnly"), loop, lambda c: True):
        for f, c in pool:
            if want(c):
                return f, c
    return None


def count(folder, clip):
    v = cv2.VideoCapture(str(folder / clip["file"]))
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    v.release()
    return n


def piece(pack, folder, clip, start, stop):
    if start == 0 and stop is None:
        yield from (f for _, f in pack.frames(folder, clip))
        return
    n = count(folder, clip)
    stop = n if stop is None else min(stop, n)
    for i, f in pack.frames(folder, clip, set(range(max(0, start), stop))):
        yield f
        if i >= stop - 1:
            break


def room_fade(now, old, seconds):
    t = min(max(seconds / 0.66, 0), 1)
    weight = 1 - t * t * (3 - 2 * t)
    if weight <= 0:
        return now
    a, b = now.astype(np.float32), old.astype(np.float32)
    d = np.abs(cv2.resize(a - b, (W // 8, H // 8), interpolation=cv2.INTER_AREA)).max(2)
    cells = cv2.resize(cv2.dilate(d, np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_LINEAR)
    s = np.clip((cells - 6) / 8, 0, 1)
    keep = (1 - s * s * (3 - 2 * s))[..., None] * weight
    return np.rint(a + (b - a) * keep).clip(0, 255).astype(np.uint8)


def window(pack, folder, clip, by_room, total):
    """Frames of one room: piece before, the clip, piece after; joined like in the app."""
    me = (folder, clip)
    before, after = neighbour(clip, by_room, True) or me, neighbour(clip, by_room, False) or me
    parts = [(before, count(*before) - PRE, None), (me, 0, None), (after, 0, POST)]
    last, made, prev = None, 0, None
    for source, start, stop in parts:
        c = source[1]
        blend = (last is not None and not c.get("hardJoin") and not c.get("place") and not prev.get("place"))
        still = last
        for i, f in enumerate(piece(pack, source[0], c, start, stop)):
            if still is not None and i < 3 and blend:
                w = (i + 1) / 4
                f = np.rint(still + (f.astype(np.float32) - still) * w).astype(np.uint8)
            if still is not None and i < 16:
                f = room_fade(f, still, i / FPS)
            last = f
            made += 1
            yield f
        prev = c
    while made < total:
        made += 1
        yield last


def names(clip, by_room):
    return [(take_of((neighbour(clip, by_room, b) or (None, clip))[1])) for b in (True, False)]


def render(pack, rooms, by_room, out, preset="veryfast", crf=17):
    n = [count(f, c) for f, c in rooms.values()]
    total = PRE + max(n) + POST
    size = f"{W * len(rooms)}x{H}"
    tmp = out.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p", "-c:v", "libx264", "-preset", preset,
           "-crf", str(crf), "-g", "12", "-bf", "0", "-threads", "1", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(tmp)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    streams = [window(pack, f, c, by_room, total) for f, c in rooms.values()]
    thumb = None
    for i, frames in enumerate(zip(*streams)):
        row = np.hstack(frames)
        if i == PRE + max(n) // 2:
            thumb = row
        enc.stdin.write(row.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    os.replace(tmp, out)
    cv2.imwrite(str(out.with_suffix(".jpg")), cv2.resize(thumb, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), [1, 88])
    return {"frames": max(n), "pre": PRE, "post": POST}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("plus"); ap.add_argument("out")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--budget", type=float, default=1e9); ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pack, takes, by_room = load(a.base, a.plus)
    k, m = map(int, a.shard.split("/"))
    t0, slow = time.time(), 0.0
    todo = [t for t in sorted(takes) if not a.only or t in a.only.split(",")][k::m]
    for t in todo:
        mp4, meta = out / f"{t}.mp4", out / f"{t}.json"
        if mp4.exists() and meta.exists():
            continue
        if time.time() - t0 + slow * 1.15 > a.budget:
            break
        s = time.time()
        rooms = {r: takes[t][r] for r in ROOMS if r in takes[t]}
        info = render(pack, rooms, by_room, mp4)
        first = next(iter(rooms.values()))[1]
        info.update(id=t, rooms=list(rooms), neighbours=names(first, by_room), kind=first["kind"], family=first["family"],
                    poseStart=first["poseStart"], poseEnd=first["poseEnd"], hiddenOnly=bool(first.get("hiddenOnly")),
                    place=bool(first.get("place")), clips=[c["id"] for _, c in pack.clips if take_of(c) == t])
        meta.write_text(json.dumps(info, ensure_ascii=False))
        slow = max(slow, time.time() - s)
        print(t, len(rooms), info["frames"], f"{time.time() - s:.1f}s", mp4.stat().st_size // 1024, "KB", flush=True)
    print("left", sum(not (out / f"{t}.json").exists() for t in todo))
