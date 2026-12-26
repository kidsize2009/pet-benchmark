# -*- coding: utf-8 -*-
"""Contour repair of raw takes that were generated from a badly cut anchor.

MK-S-60 (frog sploot): the anchor dog was enlarged 1.63x together with its
sharpened cut-out edge, so the anchor carries a jagged light/dark line around
the ears, neck and paws.  Seedance kept that line near the first and last
frame.  The dog itself is fine, so the takes are repaired, not regenerated:

  1. a stored foreground mask (ISNet, one per frame) says where the dog is;
  2. inside it the dog is narrowed to dog colours (black / tan), which drops
     the thin line, and the contour is smoothed;
  3. the line is found as thin light/dark detail that the empty room does not
     have, smoothed over +-2 frames;
  4. only there the ring around the dog is redrawn: clean dog edge over the day
     plate, multiplied by the local light of the take (contact shadow kept).

Everything outside the detected line stays exactly the raw frame.  The provider
file is not touched; the result goes to paths.loops.raw_fixed.

Usage: python scripts/pack_v2/raw_repair.py [take ...]      (needs opencv)
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as P  # noqa: E402

W, H, FPS = 720, 1280, 24


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def decode(path):
    cmd = [P.ffmpeg_path(), "-v", "error", "-i", path, "-vf",
           "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
           "out_color_matrix=smpte170m,format=bgr24", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W, 3)


def encode(path, frames):
    """Visually lossless 4:4:4 in the raw takes' own matrix."""
    tmp = path + ".tmp.mp4"
    cmd = [P.ffmpeg_path(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=smpte170m:out_range=tv,format=yuv444p",
           "-c:v", "libx264", "-crf", "4", "-preset", "medium",
           "-colorspace", "smpte170m", "-color_range", "tv", "-an", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode {path}")
    os.replace(tmp, path)


def load_mask(rel):
    z = np.load(P.repo_path(rel))
    n = int(np.prod(z["shape"]))
    return np.unpackbits(z["bits"])[:n].reshape(z["shape"]).astype(np.uint8)


def room_behind(spec):
    """Empty-room plate moved into the raw frame of the take.

    The transform is the accepted stage 5b registration of the take, stored in
    the config: registration itself reads the repaired file.
    """
    m = np.array(spec["transform"], np.float64).reshape(2, 3)
    img = cv2.imdecode(np.fromfile(P.repo_path(
        P.cfg()["paths"]["base"]["plates"][spec["plate"]]), np.uint8), cv2.IMREAD_COLOR)
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def dog_mask(f, room, net):
    """(dog without the line, tail) from the net mask and dog colours."""
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(2), f.min(2)
    diff = np.abs(f - room).max(2)
    dark = mx < 92
    tan = ((r - b) > 75) & (r > 95) & (g < 0.80 * r)
    grey = (mx < 135) & (mx - mn < 42) & (net > 0)
    near = cv2.dilate(net, disk(2))
    core = cv2.erode(net, disk(8))
    cand = grey | (dark & ((diff > 28) | (net > 0))) | (tan & (net > 0) & (diff > 18))
    c = (cand & (near > 0)).astype(np.uint8)
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN, disk(1))
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = ((c > 0) | (core > 0)).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, disk(2))
    _n, lab = cv2.connectedComponents(d)
    keep = np.unique(lab[core > 0])
    d = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(1 - d)
    for i in range(1, n):
        if st[i, 4] < 60:
            d[lab == i] = 1
    # the net misses the thin tail
    t = (dark & (diff > 45) & (near == 0)).astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(t)
    away = cv2.distanceTransform(1 - net, cv2.DIST_L2, 5)
    tail = np.zeros_like(d)
    for i in range(1, n):
        # a real tail leaves the dog; a thick crumb of the line stays beside it
        if st[i, 4] > 60 and away[lab == i].max() > 14:
            tail[lab == i] = 1
    if tail.any():
        tail = ((cv2.dilate(tail, disk(8)) > 0) & dark & (diff > 30)).astype(np.uint8)
    return d, tail


def line_strength(f, room, net):
    """Thin light/dark detail at the contour that the empty room does not have."""
    def thin(img):
        x = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        k = disk(2)
        return np.maximum(x - cv2.morphologyEx(x, cv2.MORPH_OPEN, k),
                          cv2.morphologyEx(x, cv2.MORPH_CLOSE, k) - x)
    t = np.maximum(thin(f) - thin(room) - 14, 0)
    band = (cv2.dilate(net, disk(4)) - cv2.erode(net, disk(6))) > 0
    return blur((np.minimum(t, 60) * band).astype(np.float32), 3.5)


def smooth_time(a, s=2.0):
    r = int(4 * s + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    pad = np.pad(a, ((r, r), (0, 0), (0, 0)), mode="symmetric")
    return sum(w * pad[i:i + len(a)] for i, w in enumerate(k)).astype(np.float32)


def redraw(f, room, net, weight):
    d, tail = dog_mask(f, room, net)
    d = (blur(d.astype(np.float32), 2.2) > 0.5).astype(np.uint8)
    dog = ((d | tail) > 0).astype(np.uint8)
    zone = cv2.dilate(dog | cv2.erode(net, disk(1)), disk(4))
    # light of the take on the empty room, taken from outside the zone
    w = (1 - zone).astype(np.float32)
    ratio = (blur(f, 1) + 4) / (blur(room, 1) + 4)
    num = blur(ratio * w[..., None], 7) + 1e-3 * blur(ratio * w[..., None], 25)
    den = (blur(w, 7) + 1e-3 * blur(w, 25))[..., None]
    back = np.clip(room * np.clip(num / np.maximum(den, 1e-6), 0.25, 1.6), 0, 255)
    a = np.clip(blur(dog.astype(np.float32), 0.9) * 1.2 - 0.2, 0, 1)[..., None]
    # dog colour at the edge comes from 1 px inside, not from the line
    inn = cv2.erode(dog, disk(1)).astype(np.float32)
    ib = blur(inn, 1.2)
    fg = blur(f * inn[..., None], 1.2) / np.maximum(ib[..., None], 1e-3)
    fg = np.where(((inn == 0) & (ib > 0.02))[..., None], fg, f)
    out = fg * a + back * (1 - a)
    z = (np.clip(blur(zone.astype(np.float32), 1.5), 0, 1) * weight)[..., None]
    return np.clip(out * z + f * (1 - z), 0, 255)


def repair(take, spec):
    raw = decode(os.path.join(P.repo_path(P.cfg()["paths"]["loops"]["raw_dir"]), take + ".mp4"))
    net = load_mask(spec["mask"])
    if len(net) != len(raw):
        raise RuntimeError(f"{take}: {len(raw)} frames, {len(net)} masks")
    x, y, w, h = spec["crop"]
    room = room_behind(spec)[y:y + h, x:x + w]
    part = raw[:, y:y + h, x:x + w].astype(np.float32)
    line = smooth_time(np.stack([line_strength(f, room, m) for f, m in zip(part, net)]))
    out = raw.copy()
    changed = 0.0
    for i in range(len(raw)):
        wt = np.clip((line[i] - 2.5) / 3.5, 0, 1)
        wt = blur(cv2.dilate(wt, disk(4)), 2)
        out[i, y:y + h, x:x + w] = np.round(redraw(part[i], room, net[i], wt)).astype(np.uint8)
        changed += float((np.abs(out[i].astype(np.int16) - raw[i]).max(2) > 3).mean())
    dst = P.repo_path(P.cfg()["paths"]["loops"]["raw_fixed"][take])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    encode(dst, out)
    print(f"{take}: {len(raw)} frames, {100 * changed / len(raw):.2f} % of pixels redrawn -> {dst}")


def main():
    todo = P.cfg()["raw_repair"]
    for take in sys.argv[1:] or sorted(todo):
        repair(take, todo[take])


if __name__ == "__main__":
    main()
