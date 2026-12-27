# -*- coding: utf-8 -*-
"""Onboarding hero clips (packed colour + alpha), release v6.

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

Release v6 (27 Dec 2026), outline: the takes have half-resolution colour, so the key
left a purple / green rim 1-2 px wide and small steps around the dog and the
cushion.  ``clean_edge`` gives the rim the hue of the inside (its own light and
shade stay), carries that colour under the soft pixels and smooths the steps.
Bits of the floor shadow by the paws (``drop_crumbs``) and the orange corner of the
ear in the head tilt (``ear_corner``) are removed too.  The site takes its
clips from this release (pawscreen-site ``scripts/encode-final-mikki.mjs``).

The two poster pictures are the first decoded frames of the clips, so the change
from picture to video cannot be seen.

Usage (repo root):  python scripts/onb_hero/build_release.py [out_dir]
"""
import os
import subprocess
import sys

import cv2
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
K3 = np.ones((3, 3), np.uint8)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
# head tilt: centre of the orange ear corner by frame
EAR_CORNER = {43: (339, 528), 44: (336, 527), 45: (333, 519), 46: (335, 514), 47: (337, 508),
              48: (341, 504), 49: (349, 493), 50: (352, 489), 51: (356, 484), 52: (358, 480),
              53: (365, 469), 54: (367, 466), 55: (371, 464), 56: (374, 464)}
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


def ear_corner(f, centre):
    """Turn the small orange corner of the ear into the dark coat (in place)."""
    x, y = centre
    box = (slice(y - 16, y + 17), slice(x - 16, x + 17))
    yy, xx = np.mgrid[-16:17, -16:17]
    im = f[box]
    r, b = im[..., 0], im[..., 2]
    s = np.clip((15.0 - np.hypot(xx, yy)) / 4.0, 0, 1) * np.clip((r - b - 6.0) / 14.0, 0, 1)
    dark = np.minimum((im * LUMA).sum(-1), 34.0)[..., None] * np.array([1.0, 1.0, 0.95], np.float32)
    f[box] = im * (1 - s[..., None]) + dark * s[..., None]


def drop_crumbs(a, smallest=120):
    """Remove loose bits that touch neither the dog nor the cushion (in place)."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats((a > 0.02).astype(np.uint8), connectivity=8)
    for j in range(1, n):
        if stat[j, 4] < smallest:
            a[lab == j] = 0.0


def spread(f, core):
    """Colour of ``core`` carried outwards: near pixels first, wider where there is none."""
    out, left = np.zeros_like(f), np.ones(core.shape, np.float32)
    for s in (1.0, 2.2, 5.0, 11.0):
        k = int(s * 3) * 2 + 1
        w = cv2.GaussianBlur(core, (k, k), s)
        c = cv2.GaussianBlur(f * core[..., None], (k, k), s)
        u = np.clip(w / 0.03, 0, 1) * left
        out += c / np.maximum(w, 1e-5)[..., None] * u[..., None]
        left -= u
    return out, 1 - left


def clean_edge(raw, f, a):
    """Outline without the key's colour rim and steps."""
    f, a = f.astype(np.float32), a.astype(np.float32)
    solid = (a >= 0.97).astype(np.uint8)
    e1 = cv2.erode(solid, K3)
    e2 = cv2.erode(e1, K3)
    e3 = cv2.erode(e2, K3)
    thick = cv2.dilate(e3, np.ones((9, 9), np.uint8))
    middle = cv2.dilate(e2, np.ones((7, 7), np.uint8))
    core = np.where(thick > 0, e3, np.where(middle > 0, e2, e1)).astype(np.float32)
    # 1. hue of the inside for the opaque rim, its own light and shade kept
    ext, have = spread(f, core)
    lum, le = (f * LUMA).sum(-1), (ext * LUMA).sum(-1)
    spill = np.clip((raw[..., 1] - (raw[..., 0] + raw[..., 2]) * 0.5) / 18.0, 0, 1)
    lum = np.minimum(lum, (le * 1.25 + 12) * (1 - spill) + (le * 1.05 + 3) * spill)
    d = lum - le
    tint = np.where((d > 0)[..., None], ext + d[..., None], ext * (lum / np.maximum(le, 1.0))[..., None])
    # light and neutral (studs, teeth, the light stripe) is a true colour, not spill
    true = (np.clip((raw.min(-1) - 105) / 35, 0, 1) * (1 - spill))[..., None]
    tint = np.clip(tint, 0, 255) * (1 - true) + f * true
    rim = (solid > 0) & (core == 0) & (have > 0.5)
    c = np.where(rim[..., None], tint, f)
    # 2. the soft pixels take the colour of the nearest opaque rim
    out, have = spread(c.astype(np.float32), solid.astype(np.float32))
    c = np.where(((solid == 0) & (have > 0.5))[..., None], out, c)
    # 3. steps of the half-resolution colour key smoothed, a hair tighter
    b = cv2.GaussianBlur(a, (5, 5), 0.9)
    band = cv2.dilate(a, K3) - cv2.erode(a, K3)
    a = np.where(band > 0.02, np.clip((b - 0.16) / 0.70, 0, 1), a)
    # 4. nothing faint further out: what is left there is the floor shadow
    near = cv2.dilate((a > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))
    return c, a * near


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


def encoder(path):
    return subprocess.Popen(
        [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH * 2}",
         "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt",
         "yuv420p", "-crf", "18", "-preset", "veryfast", "-r", str(FPS), "-movflags",
         "+faststart", path], stdin=subprocess.PIPE)


def pack(f, a):
    f8 = np.clip(f, 0, 255).round().astype(np.uint8)
    a8 = np.clip(a * 255.0, 0, 255).round().astype(np.uint8)
    return f8, a8


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "onb-hero", "release-v6")
    os.makedirs(out, exist_ok=True)
    patch = Patch()
    for i, raw in enumerate(frames(CANON[0])):
        if i == CANON[1]:
            cf, ca = key(raw)
            patch.apply(raw, cf, ca, 1.0)
            clear_gap(raw, ca, 1.0)
            cf, ca = clean_edge(raw, cf, ca)
            break
    for name, tag, head, points, gap in CLIPS:
        n = 121
        path = os.path.join(out, name + ".mp4")
        enc = encoder(path)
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
            if name == "onb_tilt" and i in EAR_CORNER:
                ear_corner(f, EAR_CORNER[i])
            drop_crumbs(a)
            f, a = clean_edge(raw, f, a)
            w = HEAD[i] if head and i < 4 else TAIL[i - (n - 4)] if i >= n - 4 else 0.0
            if w >= 1.0:
                f, a = cf, ca
            elif w > 0.0:
                mix = a * (1 - w) + ca * w
                both = (f * (a * (1 - w))[..., None] + cf * (ca * w)[..., None]) \
                    / np.maximum(mix, 1e-3)[..., None]
                f = np.where((mix > 1e-3)[..., None], both, f * (1 - w) + cf * w)
                a = mix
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
