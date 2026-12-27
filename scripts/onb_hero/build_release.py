# -*- coding: utf-8 -*-
"""Onboarding hero clips (packed colour + alpha), release v5.

Same key, crop, bookend and encoder as release v3 (19 Dec 2026), plus one
repair: the anchor picture was cut out without the light cushion stripe behind
the tail, so in every settled pose the cushion had a dark notch and a white
crumb between the tail and the body.  The stripe is complete in the first half
of the enter take, in exactly the same place; it is stored as
``cushion_patch.png`` (colour + alpha, canvas offset PATCH_XY) and put behind
the dog in all five clips and in the canon frame.

Second repair (27 Dec 2026): the enter take starts from an empty-cushion picture
with a badly patched middle; Seedance cleans it within 4 frames, which is seen as
a flicker.  Until the dog appears nothing else moves, so the first frames repeat
the clean frame ENTER_CLEAN.

Third repair (release v5, 27 Dec 2026): when the ear lifts, the raw takes show an
orange crumb in the gap between the ear and the neck, and later a yellow rim on
the ear.  Nothing of the dog has that colour there, so in the settled pose the
gap is cleared by colour (``clear_gap``).

The two poster pictures are the first decoded frames of the clips, so the change
from picture to video cannot be seen.

Usage (repo root):  python scripts/onb_hero/build_release.py [out_dir]
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FF = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
RAW = os.path.join(ROOT, "out", "onb-hero", "raw")
W, H, CROP_Y, CW, CH, FPS = 720, 1280, 132, 720, 900, 24
KEY = np.array([0.0, 177.0, 64.0], np.float32)
Q_LO, Q_HI = 20.0, 92.0
HEAD = [1.0, 0.75, 0.5, 0.25]
TAIL = [0.25, 0.5, 0.75, 1.0]
CANON = ("MK-O-03_t2", 118)
PATCH_XY = (200, 608)
ENTER_CLEAN = 10  # last frame before the dog comes into the picture
GAP = (slice(452, 512), slice(336, 378))  # between the ear and the neck, settled pose
# name, take, bookend head, frames where the cushion stands in the settled
# place, frames where the head does: (index, weight) points, linear in between
CLIPS = [
    ("onb_enter", "MK-O-01_t1", False, [(57, 0), (60, 1)], [(56, 0), (57, 1)]),
    ("onb_wink", "MK-O-02_t1", True, [(0, 1)], [(0, 1)]),
    ("onb_happy", "MK-O-03_t2", True, [(0, 1)], [(30, 1), (33, 0), (95, 0), (97, 1)]),
    ("onb_tilt", "MK-O-04_t1", True, [(0, 1)], [(11, 1), (14, 0), (95, 0), (98, 1)]),
    ("onb_spin", "MK-O-05_t1", True, [(5, 1), (11, 0), (111, 0), (114, 1)],
     [(4, 1), (5, 0), (113, 0), (116, 1)]),
]


def frames(tag):
    cmd = [FF, "-v", "error", "-i", os.path.join(RAW, tag + ".mp4"),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    while True:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)[CROP_Y:CROP_Y + CH].astype(np.float32)
    p.wait()


def key(im):
    q = im[..., 1] - np.maximum(im[..., 0], im[..., 2])
    a = np.clip((Q_HI - q) / (Q_HI - Q_LO), 0.0, 1.0)
    a[a < 0.02] = 0.0
    f = np.clip((im - (1.0 - a[..., None]) * KEY) / np.maximum(a, 0.05)[..., None], 0.0, 255.0)
    f[..., 1] = np.minimum(f[..., 1], np.maximum(f[..., 0], f[..., 2]))
    f[a <= 0.0] = 0.0
    return f, a


def over(f, a, lf, la):
    """(f, a) over (lf, la), straight alpha."""
    out = a + la * (1 - a)
    c = (f * a[..., None] + lf * (la * (1 - a))[..., None]) / np.maximum(out, 1e-4)[..., None]
    return c, out


def clear_gap(raw, a, weight):
    """Take the orange crumb and the yellow rim out of the ear gap (in place)."""
    if weight <= 0:
        return
    im = raw[GAP]
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    top = np.maximum(r, g)
    s = np.clip((top - 62.0) / 40.0, 0, 1) \
        * np.clip((g / np.maximum(r, 1.0) - 0.36) / 0.10, 0, 1) \
        * np.clip((0.80 - b / np.maximum(top, 1.0)) / 0.10, 0, 1)
    # one pixel wider for the crumb's dark lower edge; the dark coat stays
    p = np.pad(s, 1, mode="edge")
    wide = np.max([p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    s = np.maximum(s, wide * np.clip((top - 40.0) / 25.0, 0, 1))
    a[GAP] *= 1.0 - s * weight


class Patch:
    def __init__(self):
        p = np.asarray(Image.open(os.path.join(HERE, "cushion_patch.png")).convert("RGBA"), np.float32)
        self.f, self.a = p[..., :3], p[..., 3] / 255.0
        self.m = np.asarray(Image.open(os.path.join(HERE, "cushion_patch_mask.png")).convert("L"),
                            np.float32) / 255.0
        h, w = self.a.shape
        x, y = PATCH_XY
        self.box = (slice(y, y + h), slice(x, x + w))

    def apply(self, raw, f, a, weight):
        if weight <= 0:
            return
        r, f0, a0 = raw[self.box], f[self.box], a[self.box]
        # 1. whole patch behind the keyed frame
        c1, o1 = over(f0, a0, self.f, self.a)
        # 2. on the light stripe only the dark dog may stay: drops the crumb
        mx = r.max(-1)
        d = np.clip((140.0 - mx) / 55.0, 0.0, 1.0)
        dog = np.minimum(np.where((a0 > 0.3)[..., None], f0, 25.0), mx[..., None])
        c2, o2 = over(dog, d, self.f, self.a)
        o = o1 * (1 - self.m) + o2 * self.m
        c = np.where((self.m > 0.5)[..., None], c2, c1)
        oa = a0 * (1 - weight) + o * weight
        fa = (f0 * (a0 * (1 - weight))[..., None] + c * (o * weight)[..., None]) \
            / np.maximum(oa, 1e-4)[..., None]
        touched = (np.abs(o - a0) > 1e-3) | (self.m > 0.5)
        f[self.box] = np.where(touched[..., None], fa, f0)
        a[self.box] = np.where(touched, oa, a0)


def poster(clip, out):
    """First decoded frame of a packed clip as colour + alpha."""
    cmd = [FF, "-v", "error", "-i", clip, "-frames:v", "1", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    b = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    im = np.frombuffer(b, np.uint8).reshape(CH * 2, CW, 3)
    Image.fromarray(np.dstack([im[:CH], im[CH:, :, 0]])).save(out)


def weight_at(points, i):
    return float(np.interp(i, [p[0] for p in points], [p[1] for p in points]))


def pack(f, a):
    f8 = np.clip(f, 0, 255).round().astype(np.uint8)
    a8 = np.clip(a * 255.0, 0, 255).round().astype(np.uint8)
    return f8, a8


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "onb-hero", "release-v5")
    os.makedirs(out, exist_ok=True)
    patch = Patch()
    for i, raw in enumerate(frames(CANON[0])):
        if i == CANON[1]:
            cf, ca = key(raw)
            patch.apply(raw, cf, ca, 1.0)
            clear_gap(raw, ca, 1.0)
            break
    for name, tag, head, points, gap in CLIPS:
        n = 121
        path = os.path.join(out, name + ".mp4")
        enc = subprocess.Popen(
            [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH * 2}",
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt",
             "yuv420p", "-crf", "18", "-preset", "veryfast", "-r", str(FPS), "-movflags",
             "+faststart", path], stdin=subprocess.PIPE)
        count = 0
        clean = None
        if name == "onb_enter":
            clean = next(im for i, im in enumerate(frames(tag)) if i == ENTER_CLEAN).copy()
        for i, raw in enumerate(frames(tag)):
            if clean is not None and i < ENTER_CLEAN:
                raw = clean
            f, a = key(raw)
            patch.apply(raw, f, a, weight_at(points, i))
            clear_gap(raw, a, weight_at(gap, i))
            w = HEAD[i] if head and i < 4 else TAIL[i - (n - 4)] if i >= n - 4 else 0.0
            if w >= 1.0:
                f, a = cf, ca
            elif w > 0.0:
                f, a = f * (1 - w) + cf * w, a * (1 - w) + ca * w
            f8, a8 = pack(f, a)
            enc.stdin.write(f8.tobytes())
            enc.stdin.write(np.repeat(a8[..., None], 3, 2).tobytes())
            count += 1
        enc.stdin.close()
        if enc.wait() != 0 or count != n:
            raise RuntimeError(f"{name}: {count} frames")
        print(name, count, os.path.getsize(path), flush=True)
    poster(os.path.join(out, "onb_enter.mp4"), os.path.join(out, "onb_mikki_poster_enter.png"))
    poster(os.path.join(out, "onb_wink.mp4"), os.path.join(out, "onb_mikki_poster.png"))


if __name__ == "__main__":
    main()
