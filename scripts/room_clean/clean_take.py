"""Clean room for ONE take, any animal, no hand-made points: the animal and its shadow stay from the clip, the room is the plate.

Why it exists: on 1-2 Jan 2027 three rounds of repairs (197 files) went into rooms that the video model had redrawn behind
Mikki. Every repair was a hand-tuned script for one clip. This is the same work as one normal step between the raw take and
the first look, so a take with an invented room is never shown, packed, lit or photographed for the album.

    python scripts/room_clean/clean_take.py --animal daisy --jobs jobs.json --out build/clean/<batch> [--ids DS-S-01_a,...]
    python scripts/room_clean/clean_take.py --animal mikki --npz aligned.npz --box 0,760 --phase day --take MK-S-68_a --out ...

jobs.json is the one of the pack builder (take, raw, base_phase, rect) plus "first" and "last", the approved anchors. Steps: align the raw frames to the plate -> track the
animal forwards and backwards (SAM 2.1; the first prompt is the difference between the first frame and the plate, which is exact,
because an anchor is the plate plus the animal) -> compose -> write
    <take>.mp4        the cleaned full frames (near lossless), and <take>__morning.mp4, <take>__evening.mp4 on their own plates
    <take>_first.png, <take>_last.png   the two ends on the exact plate. The last one of a birth clip is the picture of the new
                      pose: loops are generated from it, so room and shadow are the same in every clip of the pose
    jobs_clean.json   the jobs with these files in "clean": this is what the pack builder gets
    <take>_mask.npz   A (uint8, n x h x w), box: the ONE silhouette of this take. The gate, the sun tracks, the window
                      silhouettes, the size ruler and the album crop read this file; nobody cuts the animal out again
    <take>_clean.jpg  before / after / mask at twelve moments: open it
    clean.csv         agreement of the two tracks, lost pixels, what needs eyes

What comes from where (passport block "clean"):
  support    the cushion: it bends under the animal, so it stays from the clip while it carries him; when he has left, its
             stripes move to the plate's stripes (optical flow), no cross-fade of two patterns
  shadow     polygons where the light of this room can throw his shadow. The plate is only made darker there, its own texture
             stays. Outside these polygons nothing but the animal may differ from the plate
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("PET_BENCHMARK", Path(__file__).resolve().parents[2]))
W, H = 720, 1280


def disc(n: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def blur(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), s)


def step(x, a, b):
    t = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Room:
    """Plate and zones of one phase, cut to the working box."""

    def __init__(self, passport: dict, phase: str, box, place: str | None = None):
        x0, y0, x1, y1 = self.box = [int(v) for v in box]
        plate = cv2.imread(str(ROOT / passport["plates"][phase]))
        if plate is None or plate.shape[:2] != (H, W):
            raise SystemExit(f"plate for {phase} is missing or not {W}x{H}")
        self.plate = plate[y0:y1, x0:x1].astype(np.float32)
        self.night = phase == "night"
        spec = passport.get("clean")
        if not spec:
            raise SystemExit("the passport has no block 'clean' (support, shadow): fill it at stage 2, see reference/room-clean.md")
        spec = {**spec, **spec.get("places", {}).get(place, {})}
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        self.support = np.zeros(self.plate.shape[:2], np.float32)
        if spec.get("support"):
            cx, cy, rx, ry = spec["support"]
            self.support = 1 - step(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2, .97, 1.07)
        self.soft = np.zeros_like(self.support)                      # softness of a shadow, 0 = no shadow can fall here
        for zone in spec.get("shadow", []):
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.array(zone["polygon"], np.int32)], 1)
            self.soft = np.where(m[y0:y1, x0:x1] > 0, float(zone.get("sigma", 2)), self.soft)
        self.allow = blur((self.soft > 0).astype(np.float32), 3)
        self.reach = float(spec.get("reach", 260))


def is_shade(ratio: np.ndarray) -> np.ndarray:
    """A shadow takes the same share from every channel; fur, however dark, has its own colour."""
    spread, mean = ratio.max(2) - ratio.min(2), ratio.mean(2)
    return (mean < 1.03) & np.where(mean > .45, spread < .2, (spread < .12) & (mean > .22))


def differs(frame: np.ndarray, room: Room) -> tuple:
    """(what is not the plate and not its shadow, what is only darker)."""
    f, p = blur(frame, 1), blur(room.plate, 1)
    d = np.abs(f - p).max(2)
    r = (f + 6) / (p + 6)
    dark = is_shade(r)
    hit = d > (10 if room.night else 24) * (1 + 1.4 * room.support)              # the cushion is pressed down: a little change is no animal
    return hit & ~(dark & (room.soft > 0)), hit & dark


def first_mask(frame: np.ndarray, room: Room) -> tuple:
    """(animal, its shadow) on an anchor frame: the largest thing that is not the plate. (None, None) on an empty frame."""
    body, dark = differs(frame, room)
    b = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, disc(5))
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, disc(13))
    n, l, s, _ = cv2.connectedComponentsWithStats(b)
    if n < 2 or s[1:, 4].max() < 1200:
        return None, None
    m = (l == 1 + s[1:, 4].argmax()).astype(np.uint8)
    n, l, s, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)        # holes: eyes, tag, tan fur on a tan plate
    for i in range(1, n):
        if s[i, 4] < 2500:
            m[l == i] = 1
    near = cv2.dilate(m, disc(121)) > 0
    return m, (cv2.morphologyEx((dark & near & (room.support < .5)).astype(np.uint8), cv2.MORPH_OPEN, disc(7)) * (1 - m))


class Tracker:
    """SAM 2.1 through ultralytics."""

    def __init__(self, model: str, size: int):
        import torch
        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 2)))
        from ultralytics.models.sam import SAM2VideoPredictor
        self.make = lambda: SAM2VideoPredictor(overrides=dict(conf=0.1, task="segment", mode="predict", imgsz=size, model=model,
                                                              device=os.environ.get("DEVICE", "cpu"), save=False, verbose=False))

    def run(self, frames: np.ndarray, prompt: tuple, work: Path, gamma: float, points=None) -> np.ndarray:
        h, w = frames.shape[1:3]
        tmp = str(work) + "_track.avi"
        video = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 24, (w * 2, h * 2))
        video.set(cv2.VIDEOWRITER_PROP_QUALITY, 98)
        lut = (np.power(np.arange(256) / 255.0, gamma) * 255).astype(np.uint8)
        for f in frames:
            video.write(cv2.resize(cv2.LUT(f, lut), (w * 2, h * 2), interpolation=cv2.INTER_CUBIC))
        video.release()
        points, labels = points or seeds(*prompt)
        out = []
        for r in self.make()(source=tmp, stream=True, points=[[[x * 2, y * 2] for x, y in points]], labels=[labels]):
            m = np.zeros((h, w), np.float32)
            if r.masks is not None and len(r.masks.data):
                m = cv2.resize(r.masks.data[0].cpu().numpy().astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
            out.append((m * 255).astype(np.uint8))
        os.remove(tmp)
        return np.array(out)


def seeds(mask: np.ndarray, shade: np.ndarray, count: int = 5) -> tuple:
    """A few points deep inside the animal (one per big part), a few around it and one or two in its shadow. Many points give a
    mask full of holes."""
    d = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    left, points = d.copy(), []
    for _ in range(count):
        y, x = np.unravel_index(left.argmax(), left.shape)
        if left[y, x] < max(4, .35 * d.max()):
            break
        points.append((int(x), int(y)))
        cv2.circle(left, (int(x), int(y)), int(max(18, 1.9 * d[y, x])), 0, -1)
    labels = [1] * len(points)
    ring = cv2.dilate(mask, disc(61)) - cv2.dilate(mask, disc(41))
    ys, xs = np.nonzero(ring)
    for a in (-2.4, -1.2, 0.1, 1.2, 2.4):                       # above, beside and below him: the room
        if len(xs):
            cx, cy = xs.mean(), ys.mean()
            i = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(ys - cy, xs - cx) - a))))))
            points.append((int(xs[i]), int(ys[i])))
            labels.append(0)
    d = cv2.distanceTransform(shade, cv2.DIST_L2, 5)
    for _ in range(2):
        y, x = np.unravel_index(d.argmax(), d.shape)
        if d[y, x] < 5:
            break
        points.append((int(x), int(y)))
        labels.append(0)
        cv2.circle(d, (int(x), int(y)), 45, 0, -1)
    return points, labels


def thin_parts(frame: np.ndarray, mask: np.ndarray, room: Room) -> list:
    """A raised tail, a stretched paw on an anchor: what an opening takes off the body. Each gets its own pass of the tracker, with
    points on it and "not this" points on the body and the cushion; otherwise the tracker drops it on a dark background."""
    clear = (differs(frame, room)[0] & (room.support < .5) & (cv2.dilate(mask, disc(41)) > 0)).astype(np.uint8)
    whole = cv2.morphologyEx(mask | clear, cv2.MORPH_CLOSE, disc(13))
    c, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(whole, c, -1, 1, -1)
    body = cv2.dilate(cv2.morphologyEx(whole, cv2.MORPH_OPEN, disc(41)), disc(7))
    rest = cv2.morphologyEx(clear * (1 - body), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    k, l, s, _ = cv2.connectedComponentsWithStats(rest)
    got = []
    for i in range(1, k):
        part = (l == i).astype(np.uint8)
        long = max(s[i, 2], s[i, 3])
        if s[i, 4] < 150 or long < 35 or s[i, 4] > .5 * long * long:
            continue
        e, points = cv2.distanceTransform(part, cv2.DIST_L2, 5), []
        for _ in range(4):
            y, x = np.unravel_index(e.argmax(), e.shape)
            if e[y, x] < 1.5:
                break
            points.append((int(x), int(y)))
            cv2.circle(e, (int(x), int(y)), int(long / 4), 0, -1)
        b, off = d.copy(), []
        for _ in range(3):
            y, x = np.unravel_index(b.argmax(), b.shape)
            off.append((int(x), int(y)))
            cv2.circle(b, (int(x), int(y)), int(1.5 * d[y, x]), 0, -1)
        got.append((points + off, [1] * len(points) + [0] * len(off)))
    return got


def track(frames: np.ndarray, room: Room, tracker: Tracker, work: Path, anchors=(None, None)) -> tuple:
    """anchors: the approved first and last picture, cut to the box. They are the plate plus the animal, so the prompt is exact;
    without them the first and last frame of the take are used (old takes: the model may have redrawn the room there already)."""
    gamma = .5 if room.night else 1.0
    n, tracks = len(frames), []
    ends = [(frames[i] if k is None else k).astype(np.float32) for i, k in zip((0, -1), anchors)]
    a, b = (first_mask(e, room) for e in ends)
    thin = np.zeros(frames.shape[:3], np.uint8)
    if room.night:
        for end, (mask, _), back in zip(ends, (a, b), (False, True)):
            for points in thin_parts(end, mask, room) if mask is not None else []:
                got = tracker.run(frames[::-1].copy() if back else frames, None, work, gamma, points)
                thin = np.maximum(thin, got[::-1] if back else got)
    if a[0] is not None:
        tracks.append(tracker.run(frames, a, work, gamma))
    if b[0] is not None:
        tracks.append(tracker.run(frames[::-1].copy(), b, work, gamma)[::-1])
    if not tracks:
        return np.zeros(frames.shape[:3], np.uint8), np.ones(n, np.float32)
    if len(tracks) == 1:
        return np.maximum(tracks[0], thin), np.full(n, np.nan, np.float32)
    agree = []
    for t in range(n):
        p, q = tracks[0][t] > 127, tracks[1][t] > 127
        agree.append((p & q).sum() / max(1, (p | q).sum()))
    w = np.linspace(1, 0, n)[:, None, None]                     # each track is best near the frame it started from
    return np.maximum((tracks[0] * w + tracks[1] * (1 - w)).astype(np.uint8), thin), np.array(agree, np.float32)


def own_room(frames: np.ndarray, soft: np.ndarray, away: int = 12) -> tuple:
    """What the model drew behind him: the median of the take wherever he is not (at least [away] px off). And where it was seen."""
    pick = np.unique(np.linspace(0, len(frames) - 1, 48).astype(int))
    v = frames[pick].astype(np.float32)
    for i, t in enumerate(pick):
        v[i][cv2.distanceTransform((soft[t] <= 40).astype(np.uint8), cv2.DIST_L2, 5) < away] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmedian(v, 0)
    seen = ~np.isnan(m[..., 0]) & ((~np.isnan(v[..., 0])).sum(0) >= 4)
    return np.nan_to_num(m), seen


def palette(frames: np.ndarray, soft: np.ndarray, room: Room, count: int = 10) -> np.ndarray:
    """The colours of this animal in this light, from deep inside the silhouette."""
    got = []
    for t in np.unique(np.linspace(0, len(frames) - 1, 24).astype(int)):
        core = cv2.erode((soft[t] > 200).astype(np.uint8), disc(13)) > 0
        core &= np.abs(frames[t].astype(np.float32) - room.plate).max(2) > (12 if room.night else 30)
        px = blur(frames[t].astype(np.float32), .8)[core]
        if len(px):
            got.append(px[:: max(1, len(px) // 400)])
    if not got:
        return np.zeros((0, 3), np.float32)
    px = np.concatenate(got).astype(np.float32)
    cv2.setRNGSeed(1)
    _, _, c = cv2.kmeans(px, min(count, len(px)), None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS)
    return c


def refine(frames: np.ndarray, soft: np.ndarray, room: Room) -> np.ndarray:
    """The tracker knows WHERE he is, its border is a few pixels rough. The border is decided by colour: nearer to the animal's own
    colours than to the plate. What looks like the plate is given back, a tail tip or an ear in his colours is taken in, a speck
    that lives one frame is voted out."""
    n, hard = len(frames), []
    plate = blur(room.plate, .8)
    limit = 16 if room.night else 26
    colours = palette(frames, soft, room)
    sample = plate[::4, ::4].reshape(-1, 3)
    only_his = np.array([c for c in colours if (np.abs(sample - c).max(1) < 28).mean() < .04], np.float32).reshape(-1, 3)   # tan fur on an orange armchair proves nothing
    guess = soft.copy()                                         # parts the tracker drops must not become part of "his own room"
    for t in range(n if len(only_his) else 0):
        f = blur(frames[t].astype(np.float32), .8)
        part = (np.abs(f - plate).max(2) > limit * 1.5) & (np.min([np.abs(f - c).max(2) for c in only_his], 0) < (9 if room.night else 26))
        guess[t][part & (cv2.dilate((soft[t] > 110).astype(np.uint8), disc(91)) > 0)] = 255
    mine, seen = own_room(frames, guess)
    mine = blur(mine, .8)
    for t in range(n):
        f = blur(frames[t].astype(np.float32), .8)
        b = (soft[t] > 110).astype(np.uint8)
        if b.sum() < 60:
            hard.append(np.zeros_like(b))
            continue
        dp = np.abs(f - plate).max(2)
        own = np.min([np.abs(f - c).max(2) for c in colours], 0) if len(colours) else np.zeros_like(dp)
        sure = np.min([np.abs(f - c).max(2) for c in only_his], 0) if len(only_his) else np.full_like(dp, 999)
        can_shade = (room.soft > 0) & (sure > (7 if room.night else 14))               # the deepest shadow is brown, he is black
        unlike = (dp > limit) & ~(is_shade((f + 6) / (plate + 6)) & can_shade)
        new_here = ~seen | ((np.abs(f - mine).max(2) > limit) & ~(is_shade((f + 6) / (mine + 6)) & can_shade))
        his = unlike & new_here & (own < np.maximum(10 if room.night else 16, .5 * dp))
        his &= (cv2.dilate(b, disc(7)) > 0) | (sure < np.maximum(10 if room.night else 16, .5 * dp))
        deep = cv2.erode(b, disc(9))
        band = (cv2.dilate(b, disc(31)) > 0) & (deep == 0) & (room.support < .5)
        flat = (blur(dp, 2.5) < (6 if room.night else 9)) & (room.support < .5)       # the tracker took a piece of the room along
        m = np.where(band, his | ((b > 0) & (own < dp)), b > 0) & ~flat
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disc(3))
        far = cv2.morphologyEx((his & (sure < (9 if room.night else 26)) & (room.support < .5)).astype(np.uint8), cv2.MORPH_OPEN, disc(3)) * (1 - m)
        k, l, s, _ = cv2.connectedComponentsWithStats(far)
        near, joined, body = cv2.dilate(m, disc(61)), cv2.dilate(m, disc(9)), int(m.sum())
        for i in range(1, k):
            part = l == i
            if s[i, 4] > 25 and ((joined[part].any() and s[i, 4] < .5 * body) or (s[i, 4] < 2500 and near[part].mean() > .6)):   # an ear or a tail the tracker lost in a fast turn
                m[part] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(7))
        k, l, s, _ = cv2.connectedComponentsWithStats(m)
        big = s[1:, 4].max() if k > 1 else 0
        for i in range(1, k):
            if s[i, 4] < max(25, .004 * big):
                m[l == i] = 0
        k, l, s, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
        for i in range(1, k):
            hole = l == i
            if s[i, 4] < 250 or (s[i, 4] < 2500 and dp[hole].mean() > limit and not (is_shade((f + 6) / (plate + 6))[hole]).mean() > .6):
                m[hole] = 1
        hard.append(m)
    hard = np.array(hard)
    q = np.pad(hard, ((1, 1), (0, 0), (0, 0)), "edge").astype(np.int8)
    vote = ((q[:-2] + q[1:-1] + q[2:]) >= 2).astype(np.uint8)
    out = []
    for t in range(n):
        m = hard[t].copy()
        for diff, value, limit in ((m & (1 - vote[t]), 0, 40), (vote[t] & (1 - m), 1, 120)):     # a fast tail is no noise: only specks
            k, l, s, _ = cv2.connectedComponentsWithStats(diff)
            small = np.flatnonzero(s[:, 4] < limit)
            m[np.isin(l, small[small > 0])] = value
        d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5) if m.any() else np.full(m.shape, 99, np.float32)
        out.append((np.clip(.5 - (blur(d.astype(np.float32), 1.1) - 1.0) / 2.4, 0, 1) * 255).astype(np.uint8))
    return np.array(out)


def level(f: np.ndarray, room: Room, a: np.ndarray) -> np.ndarray:
    """One number per channel for the whole frame, measured on the quiet room."""
    quiet = (blur(a, 6) < .02) & (np.abs(f - room.plate).max(2) < 22)
    return f + (room.plate - f)[quiet].mean(0) if quiet.sum() > 2000 else f


def shade_of(f: np.ndarray, room: Room, a: np.ndarray, calm: np.ndarray) -> np.ndarray:
    """His shadow as a factor for the plate (1 = no shadow): only darker, its own texture, only where light allows it and not far from him. Darker than what?
    Than the same place in this take while he was far away (calm): a door that the model drew darker all the time is no shadow."""
    ok = (cv2.dilate(a, disc(7)) < .05).astype(np.float32)
    far = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5) if (a > .5).any() else np.full(a.shape, 1e6, np.float32)
    out = np.ones_like(room.plate)
    gate = room.allow * (1 - step(far, room.reach * .7, room.reach)) * (1 - room.support)
    for s in np.unique(room.soft[room.soft > 0]):
        w = blur(ok, s)
        r = (blur(f * ok[..., None], s) + 1) / (blur(calm * ok[..., None], s) + 1)
        r = np.where((w > .02)[..., None], r, 1)
        k = np.clip(1 - np.clip(1 - r - .03, 0, None), .2, 1)
        g = gate * (room.soft == s)
        out = out * (1 - g[..., None]) + out * k * g[..., None]
    return out


def carried(A: np.ndarray, room: Room) -> np.ndarray:
    """1 while the cushion carries him, 0 when it is free; eases over 18 frames after he has left and 12 before he comes."""
    if room.support.max() <= 0:
        return np.zeros(len(A), np.float32)
    on = np.array([((a > 127) & (room.support > .5)).sum() > 250 for a in A])
    w = on.astype(np.float32)
    for t in np.flatnonzero(~on):
        before, after = np.flatnonzero(on[:t]), np.flatnonzero(on[t:])
        gone = t - before[-1] if len(before) else 999
        comes = after[0] if len(after) else 999
        w[t] = max(1 - step(gone, 0, 18), 1 - step(comes, 0, 12))
    return w


def spring(f: np.ndarray, room: Room, a: np.ndarray, u: float, light=None) -> np.ndarray:
    """The cushion between the clip's picture (u=0) and the plate's (u=1): its stripes move, they do not fade."""
    plate, ratio = light or (room.plate, 1)
    if u >= 1:
        return plate
    grey = lambda z: np.clip(cv2.cvtColor(np.clip(z, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), 0, 255)
    seen = np.where(((cv2.dilate(a, disc(9)) < .05) & (room.support > .02))[..., None], f, room.plate)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(grey(room.plate), grey(seen), None)
    flow = blur(flow, 3) * room.support[..., None]
    y, x = np.mgrid[:f.shape[0], :f.shape[1]].astype(np.float32)
    one = cv2.remap(f * ratio, x + flow[..., 0] * u, y + flow[..., 1] * u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    two = cv2.remap(plate, x - flow[..., 0] * (1 - u), y - flow[..., 1] * (1 - u), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return one * (1 - u) + two * u


def compose(frames: np.ndarray, A: np.ndarray, room: Room, light=None) -> np.ndarray:
    """light = (plate of another phase, ratio to it): the same animal, shadow and cushion in the morning or evening room."""
    plate, ratio = light or (room.plate, 1)
    on, out = carried(A, room), []
    far, seen = own_room(frames, A, 140)
    calm = np.where(seen[..., None], np.minimum(far, room.plate), room.plate)
    for t, raw in enumerate(frames):
        a = A[t].astype(np.float32) / 255
        f = level(raw.astype(np.float32), room, a)
        bg = plate * shade_of(f, room, a, calm)
        if on[t] > 0:
            c = room.support[..., None]
            under = f * ratio if on[t] >= 1 else spring(f, room, a, 1 - float(on[t]), light)
            bg = bg * (1 - c) + under * c
        out.append(np.clip(np.rint(f * ratio * a[..., None] + bg * (1 - a[..., None])), 0, 255).astype(np.uint8))
    return np.array(out)


def lost(frames: np.ndarray, soft: np.ndarray, A: np.ndarray, room: Room) -> tuple:
    """Largest part near him that is neither plate, nor the take's own room, nor shadow, and is not in the silhouette."""
    worst = (0, 0)
    mine, seen = own_room(frames, soft)
    refs = [blur(room.plate, 1), blur(mine, 1)]
    for t in range(0, len(frames), 2):
        m = (A[t] > 60).astype(np.uint8)
        if not m.any():
            continue
        f = blur(frames[t].astype(np.float32), 1)
        miss = seen & (room.support < .5) & (cv2.dilate(m, disc(7)) == 0) & (cv2.dilate(m, disc(81)) > 0)
        for ref in refs:
            r = (f + 6) / (ref + 6)
            miss &= (np.abs(f - ref).max(2) > (26 if room.night else 50)) & ~is_shade(r)
        k, _, s, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, disc(3)))
        worst = max(worst, (int(s[1:, 4].max()) if k > 1 else 0, t))
    return worst


def sheet(name: str, frames, out, A, room: Room, path: Path):
    n, cells = len(frames), []
    lut = (np.power(np.arange(256) / 255.0, .6 if room.night else 1) * 255).astype(np.uint8)
    used = np.nonzero(A.max(0) > 60)
    x0, x1, y0, y1 = (used[1].min(), used[1].max(), used[0].min(), used[0].max()) if len(used[0]) else (0, W, 0, H)
    x0, x1, y0, y1 = max(0, x0 - 40), min(A.shape[2], x1 + 60), max(0, y0 - 30), min(A.shape[1], y1 + 30)
    for t in sorted({round(i * (n - 1) / 11) for i in range(12)}):
        m = frames[t].copy()
        c, _ = cv2.findContours((A[t] > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(m, c, -1, (0, 255, 0), 1)
        d = np.clip(128 + 5 * (out[t].astype(np.float32) - room.plate), 0, 255).astype(np.uint8)
        cell = np.hstack([cv2.LUT(z[y0:y1, x0:x1], lut) if i < 2 else z[y0:y1, x0:x1] for i, z in enumerate((m, out[t], d))])
        cell = cv2.resize(cell, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
        cv2.putText(cell, f"{name} {t}", (5, 16), 0, .5, (0, 0, 255), 1)
        cells.append(cell)
    cells += [cells[0] * 0] * (-len(cells) % 3)
    cv2.imwrite(str(path), np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def clean(name: str, frames: np.ndarray, room: Room, tracker, out: Path, anchors=(None, None), keep_mask: bool = False) -> tuple:
    """frames: n x h x w x 3 BGR uint8, aligned to the plate, cut to room.box."""
    out.mkdir(parents=True, exist_ok=True)
    kept = out / f"{name}_track.npz"                            # the slow part: reused when only the composition changes
    if kept.exists():
        z = np.load(kept)
        soft, agree = z["soft"], z["agree"]
    else:
        soft, agree = track(frames, room, tracker, out / name, anchors)
        np.savez_compressed(kept, soft=soft, agree=agree)
    if keep_mask:                                               # the silhouette was corrected by hand: take it as it is
        z = np.load(out / f"{name}_mask.npz")
        if tuple(z["box"]) != tuple(room.box) or len(z["A"]) != len(frames):
            raise SystemExit(f"{name}_mask.npz belongs to another box or length")
        A = z["A"]
    else:
        A = refine(frames, soft, room)
    done = compose(frames, A, room)
    np.savez_compressed(out / f"{name}_mask.npz", A=A, box=np.array(room.box))
    sheet(name, frames, done, A, room, out / f"{name}_clean.jpg")
    miss, at = lost(frames, soft, A, room)
    areas = (A > 127).sum((1, 2)).astype(np.float32)
    jump = float((np.abs(np.diff(areas)) / np.maximum(areas[:-1], 1500)).max()) if len(areas) > 1 else 0
    row = dict(take=name, frames=len(frames), agree_min=None if np.isnan(agree).all() else round(float(np.nanmin(agree)), 3),
               agree_at=None if np.isnan(agree).all() else int(np.nanargmin(agree)), lost=miss, lost_at=at, area_jump=round(jump, 3))
    row["look"] = bool((row["agree_min"] or 1) < .93 or miss > 60 or jump > .12)
    return row, done


ENCODE = ["-c:v", "libx264", "-crf", "6", "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=smpte170m:flags=accurate_rnd+full_chroma_int+bicubic,format=yuv420p",
          "-pix_fmt", "yuv420p", "-colorspace", "smpte170m", "-color_range", "tv", "-an"]
SHIFT = {}


def codec_shift(plate: np.ndarray, work: Path) -> np.ndarray:
    """What a picture loses on the way through this encoder and the builder's decoder (1-2 levels); added before writing."""
    import subprocess
    key = plate[::64, ::64].tobytes()
    if key not in SHIFT:
        still, trial = np.clip(np.rint(plate), 0, 255).astype(np.uint8), work / "_shift.mp4"
        raw = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-"]
        subprocess.run([*raw, *ENCODE, str(trial)], input=still.tobytes() * 2, check=True)
        back = subprocess.run(["ffmpeg", "-v", "error", "-i", str(trial), "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:out_color_matrix=smpte170m,format=rgb24",
                               "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        back = np.frombuffer(back, np.uint8).reshape(H, W, 3)[..., ::-1].astype(np.float32)
        SHIFT[key] = (still.astype(np.float32) - back).mean((0, 1))
    return SHIFT[key]


def write(path: Path, done: np.ndarray, plate: np.ndarray, box):
    """A full 720x1280 picture, near lossless, with the colour matrix of a raw take: the pack builder reads it as it reads a raw take."""
    import subprocess
    x0, y0, x1, y1 = box
    shift = codec_shift(plate, path.parent)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", *ENCODE, str(path)], stdin=subprocess.PIPE)
    full = plate.copy()
    for f in done:
        full[y0:y1, x0:x1] = f
        p.stdin.write(np.clip(np.rint(full + shift), 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed for {path}")


def whole_plate(passport: dict, phase: str) -> np.ndarray:
    return cv2.imread(str(ROOT / passport["plates"][phase])).astype(np.float32)


def aligned(job: dict, passport: dict, room: Room) -> np.ndarray:
    sys.path.insert(0, str(ROOT / "scripts" / "pack_v2"))
    import simple_profile as sp
    plate = sp._plate(passport, job["base_phase"])
    count = sp._count_frames(job["raw"])
    _, p = sp._measure_registration(job["raw"], plate, count)
    x0, y0, x1, y1 = room.box
    frames = []
    for _, f, valid in sp._aligned_frames(job["raw"], p, job["base_phase"], plate, count):
        if valid is not None:
            f[~valid] = plate[~valid]
        frames.append(np.clip(np.rint(f), 0, 255).astype(np.uint8)[y0:y1, x0:x1, ::-1])
    return np.array(frames)


def pictures(job: dict, room: Room) -> tuple:
    """"first" and "last" of the job: approved anchors in plate coordinates."""
    x0, y0, x1, y1 = room.box
    got = []
    for key in ("first", "last"):
        im = cv2.imread(str(ROOT / job[key])) if job.get(key) else None
        if job.get(key) and (im is None or im.shape[:2] != (H, W)):
            raise SystemExit(f"{job['take']}: {key} anchor {job[key]} is missing or not {W}x{H}")
        got.append(None if im is None else im[y0:y1, x0:x1])
    return tuple(got)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--jobs", help="jobs.json of the pack builder")
    ap.add_argument("--ids")
    ap.add_argument("--npz", help="already aligned frames (F, RGB) instead of --jobs")
    ap.add_argument("--box", default="0,700", help="left,top of the npz in the room picture")
    ap.add_argument("--phase", default="day")
    ap.add_argument("--take")
    ap.add_argument("--first", help="with --npz: approved first picture (720x1280, plate coordinates)")
    ap.add_argument("--last")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("SAM_MODEL", "build/models/sam2.1_t.pt"))
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--keep-mask", action="store_true", help="do not make the silhouette again: use <take>_mask.npz as it was corrected")
    a = ap.parse_args(argv)
    passport = json.loads((ROOT / "animals" / a.animal / "animal.json").read_text(encoding="utf-8"))
    out, rows = Path(a.out), []
    tracker = Tracker(a.model, a.size)
    if a.npz:
        frames = np.load(a.npz)["F"][..., ::-1]
        x, y = (int(v) for v in a.box.split(","))
        room = Room(passport, a.phase, (x, y, x + frames.shape[2], y + frames.shape[1]))
        row, done = clean(a.take, frames, room, tracker, out, pictures(dict(take=a.take, first=a.first, last=a.last), room), a.keep_mask)
        write(out / f"{a.take}.mp4", done, whole_plate(passport, a.phase), room.box)
        rows.append(row)
    else:
        done_jobs = []
        wanted = set(filter(None, (a.ids or "").split(",")))
        for job in json.loads(Path(a.jobs).read_text(encoding="utf-8"))["takes"]:
            if wanted and job["take"] not in wanted:
                continue
            x0, y0, x1, y1 = job.get("rect") or (0, 0, W, H)
            room = Room(passport, job["base_phase"], (x0, y0, x1, y1), job.get("place") or job.get("placeFlag"))
            base, take, frames = job["base_phase"], job["take"], aligned(job, passport, room)
            row, done = clean(take, frames, room, tracker, out, pictures(job, room), a.keep_mask)
            files = {base: out / f"{take}.mp4"}
            for name, picture in (("first", done[0]), ("last", done[-1])):           # the last one of a birth is the picture of the new pose
                still = whole_plate(passport, base)
                still[y0:y1, x0:x1] = picture
                cv2.imwrite(str(out / f"{take}_{name}.png"), still)
            write(files[base], done, whole_plate(passport, base), room.box)
            A = np.load(out / f"{take}_mask.npz")["A"]
            import simple_profile as sp
            for phase in job.get("phases") or []:               # the morning and evening copies get their own plate and the same silhouette
                if phase in (base, "bedtime"):
                    continue
                plate, ratio = whole_plate(passport, phase), sp._phase_ratio(passport, phase)
                cut = (slice(y0, y1), slice(x0, x1))
                files[phase] = out / f"{take}__{phase}.mp4"
                write(files[phase], compose(frames, A, room, (plate[cut], ratio[cut][..., ::-1])), plate, room.box)
            done_jobs.append({**job, "clean": {k: os.path.relpath(v.resolve(), ROOT.resolve()).replace(os.sep, "/") for k, v in files.items()}})
            rows.append(row)
            print(row, flush=True)
        (out / "jobs_clean.json").write_text(json.dumps({"takes": done_jobs}, ensure_ascii=False, indent=2), encoding="utf-8")
    new = {r["take"] for r in rows}
    table = out / "clean.csv"
    if table.exists():
        rows = [r for r in csv.DictReader(open(table, encoding="utf-8")) if r["take"] not in new] + rows
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(new)} takes cleaned; open every *_clean.jpg, first the rows with look=True")
    return 0


if __name__ == "__main__":
    sys.exit(main())
