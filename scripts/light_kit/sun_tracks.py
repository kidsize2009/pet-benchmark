"""Where the dog is in the sun on the rug, for every day clip (track format 3).

Clouds, rain, dusk and the lamp take the direct sun off the room.  Judging every
pixel by its colour left white scraps of the sunny rug around him when he ran
across it (MK-R-04, 29 Dec): inside the loops of his toy, along his back, next to
the collar, and holes in his muzzle and eyes.  So his silhouette is found here
once, with the whole picture in view, and the renderer only looks it up.

Track pixel (half size of the canvas, box below):
    0    room: take the sun off
    255  dog: leave him alone
    128  his edge: the renderer looks at the colour of the pixel
The player reports a position, not a frame number, so 0 and 255 hold for the
frame before and after as well; only the thin band between them is judged.

File: the 14-byte POCC header with version=3 and the width in the flags field,
then zlib of w*h bytes per frame, XOR delta to the previous frame.

    python -m light_kit.sun_tracks --model u2net.onnx [--clips MK-R-04 ...]
The silhouette network (u2net, 176 MB, rembg release) is needed only to build.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

from .common import W, H, KIT_DIR
from .render import Kit, OFF_RUG_X, OFF_RUG_Y

X0, Y0, X1, Y1 = 60, 700, W, H                       # the lower room, where he is looked for
BOX = (OFF_RUG_X, OFF_RUG_Y, W, 1156)                # the sun on the rug; the spots beside it need no track
SCALE = 2
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
FORBIDDEN = {"MK-V-14"}


def ellipse(n: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


class Piece:
    """One connected piece of a mask, cut to its box: the pictures are large, the pieces small."""

    def __init__(self, labels: np.ndarray, i: int, stats: np.ndarray):
        x, y, w, h, self.area = (int(v) for v in stats)
        self.box = (slice(y, y + h), slice(x, x + w))
        self.x0, self.y0, self.x1, self.y1 = x, y, x + w, y + h
        self.mask = labels[self.box] == i

    def of(self, a: np.ndarray) -> np.ndarray:
        return a[self.box][self.mask]

    def put(self, a: np.ndarray, value) -> None:
        a[self.box][self.mask] = value


def components(mask: np.ndarray, connectivity: int = 8, least: int = 1) -> list[Piece]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    return [Piece(labels, i, stats[i]) for i in range(1, n) if stats[i, 4] >= least]


def fill_small(m: np.ndarray, below: int) -> None:
    """Holes smaller than [below] pixels are his."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    small = stats[:, 4] < below
    small[0] = False
    m[small[labels]] = 1


class Network:
    """u2net on a square around him; None when the clip has nobody in it."""

    def __init__(self, path: str):
        import onnxruntime as ort
        self.net = ort.InferenceSession(path)
        self.name = self.net.get_inputs()[0].name

    def __call__(self, frame: np.ndarray, rough: np.ndarray) -> np.ndarray:
        out = np.zeros(rough.shape, np.float32)
        ys, xs = np.nonzero(rough)
        if len(ys) < 200:
            return out
        h, w = rough.shape
        x0, x1 = np.percentile(xs, [0.5, 99.5])
        y0, y1 = np.percentile(ys, [0.5, 99.5])
        size = min(max(x1 - x0, y1 - y0) * 1.25 + 20, h)
        a = int(np.clip((x0 + x1 - size) / 2, 0, w - size))
        b = int(np.clip((y0 + y1 - size) / 2, 0, h - size))
        size = int(size)
        x = cv2.resize(frame[b:b + size, a:a + size], (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        y = self.net.run(None, {self.name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        out[b:b + size, a:a + size] = cv2.resize(y, (size, size), interpolation=cv2.INTER_LINEAR)
        return out


class Finder:
    def __init__(self, kit: Kit):
        self.plate = kit.day_plate[Y0:Y1, X0:X1].astype(np.float32)
        self.plate3 = cv2.blur(self.plate, (3, 3))
        self.tone = self.plate[..., 2] / np.maximum(self.plate[..., 0], 1)
        self.luma = self.plate @ LUMA
        box = np.ones((9, 9), np.uint8)                  # some takes have the room a few pixels off
        self.low, self.high = cv2.erode(self.plate3, box), cv2.dilate(self.plate3, box)
        self.ratio = kit.sun_map[Y0:Y1, X0:X1]
        limit = float(kit.meta["sun_map"]["dog_weight"]["area_max_ratio"])
        self.sun = kit.sun_map.min(axis=2) < limit
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        self.on_rug = (xx >= OFF_RUG_X) & (yy >= OFF_RUG_Y)

    def rough(self, part: np.ndarray) -> np.ndarray:
        """What neither the empty room nor any shade of it explains."""
        d = part.astype(np.float32)
        d3 = cv2.blur(d, (3, 3))
        ly, lp = d3 @ LUMA + 1, self.plate3 @ LUMA + 1
        soft = np.abs(d3 - self.plate3 * np.clip(ly / lp, 0.55, 1.06)[..., None]).max(2)
        ln = (self.plate3 * self.ratio) @ LUMA + 1
        t = np.clip(np.log(ly / lp) / np.minimum(np.log(ln / lp), -0.02), 0, 1)[..., None]
        shade = np.abs(d3 - self.plate3 * np.power(self.ratio, t)).max(2)
        unlike = np.minimum(soft, shade)
        m = cv2.morphologyEx((unlike > 16).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(5))
        black = d.max(2) < 62
        keep = np.zeros(m.shape, np.uint8)
        parts = components(m, least=25)
        for p in parts:
            if p.area >= 150 and (p.of(black).sum() > 0.12 * p.area or p.area > 6000):
                p.put(keep, 1)
        big = cv2.dilate(keep, np.ones((25, 25), np.uint8))
        for p in parts:
            if not p.of(keep).any() and p.of(big).mean() > 0.9:
                p.put(keep, 1)
        border = np.ones_like(keep)
        border[1:-1, 1:-1] = 0
        for p in components(1 - keep, 4, least=30):
            inside = p.x0 > 0 and p.y0 > 0 and p.x1 < m.shape[1] and p.y1 < m.shape[0]
            if inside and np.median(p.of(unlike)) > 9:
                p.put(keep, 1)
        edge = keep.copy()
        fill_small(keep, 30)
        keep[border > 0] = edge[border > 0]
        return keep

    def dog(self, part: np.ndarray, rough: np.ndarray, net: np.ndarray) -> np.ndarray:
        """On the rug the difference finds him and the network throws out changes of the
        rug itself; in front of the orange armchair it is the other way round."""
        d = part.astype(np.float32)
        change = np.abs(cv2.blur(d, (3, 3)) - self.plate3).max(2)
        bright = d.max(2)
        d3 = cv2.blur(d, (3, 3))
        moved = np.maximum(np.maximum(self.low - d3, d3 - self.high), 0).max(2)
        lum, tone = d @ LUMA, d[..., 2] / np.maximum(d[..., 0], 1)
        cream = (lum > 150) & (tone > 0.58) & (tone < 0.90) & ~self.on_rug    # sun on floor and armchair
        change = np.where(cream, np.minimum(change, moved), change)
        near = cv2.dilate((net > 0.5).astype(np.uint8), ellipse(11)) > 0
        body = np.zeros(rough.shape, bool)
        for p in components(rough, least=40):
            if (p.of(bright) < 62).sum() > max(0.15 * p.area, 40):
                p.put(body, True)
        by_body = cv2.dilate(body.astype(np.uint8), ellipse(15)) > 0
        rug = (rough > 0) & (near | body) & (body | by_body)
        chair = ((net > 0.5) & (change > 14)) | ((rough > 0) & near & (bright < 70))
        m = np.where(self.on_rug, rug, chair).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(5))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(3))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        m[(stats[:, 4] < 60)[labels]] = 0
        red = (d[..., 0] > 120) & (d[..., 1] < 0.45 * d[..., 0]) & (d[..., 2] < 0.5 * d[..., 0])
        fill_small(m, 25)
        for p in components(1 - m, 4, least=25):
            if p.area > 1500:
                continue
            wide = (slice(max(p.y0 - 2, 0), p.y1 + 2), slice(max(p.x0 - 2, 0), p.x1 + 2))
            hole = np.zeros(m[wide].shape, np.uint8)
            hole[p.y0 - wide[0].start:p.y1 - wide[0].start, p.x0 - wide[1].start:p.x1 - wide[1].start] = p.mask
            ring = (cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0) & (hole == 0)
            room = np.median(p.of(change)) < 11
            toy = red[wide][ring].mean() >= 0.25             # the loops of his rope stay open
            small = p.area < 500 or not self.on_rug[p.y0, p.x0]
            if not room or (not toy and small and p.of(cream).mean() < 0.5 and np.median(p.of(net)) > 0.6):
                p.put(m, 1)
        return m

    @staticmethod
    def toy(part: np.ndarray) -> np.ndarray:
        d = part.astype(np.float32)
        r = (d[..., 0] > 110) & (d[..., 1] < 0.42 * d[..., 0]) & (d[..., 2] < 0.55 * d[..., 0])
        r = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_OPEN, ellipse(3))
        out = np.zeros_like(r)
        for p in components(r, least=121):
            p.put(out, 1)
        return out

    def tag(self, part: np.ndarray, dog: np.ndarray) -> np.ndarray:
        """The tag that hangs beside him: grey like a shadow on the rug, but a small whole
        spot next to his fur.  A piece of shadow taken for it does no harm: the shade has
        no sun to lose."""
        d = part.astype(np.float32)
        d3 = cv2.blur(d, (3, 3))
        change, tone = np.abs(d3 - self.plate3).max(2), d3[..., 2] / np.maximum(d3[..., 0], 1)
        light = d3 @ LUMA                                    # it is never as bright as the sun on the rug
        spot = self.on_rug & (change > 28) & (tone > 0.66) & (tone < 1.08) & (light > 85) & (light < 0.9 * self.luma)
        spot = cv2.morphologyEx(spot.astype(np.uint8), cv2.MORPH_OPEN, ellipse(5))
        fur = cv2.dilate(((dog > 0) & (d.max(2) < 90)).astype(np.uint8), ellipse(23)) > 0
        out = np.zeros_like(spot)
        for p in components(spot, 4, least=45):
            wide, high = p.x1 - p.x0, p.y1 - p.y0            # a flat strip is a shadow
            if p.area > 1100 or p.area < 0.45 * wide * high or high < 0.5 * wide or p.of(fur).mean() < 0.4:
                continue
            thick = cv2.distanceTransform(np.pad(p.mask.astype(np.uint8), 1), cv2.DIST_L2, 5).max()
            if thick >= 4:                                   # a blurred outline is thinner than a tag
                p.put(out, 1)
        return out

    def rug_pieces(self, part: np.ndarray, net: np.ndarray) -> np.ndarray:
        """Pieces of the sunny rug that were closed in between ear, neck and paws.
        His eyes have nearly the same colour: they are what the network is sure of and
        what does not look like the empty room at this place."""
        d = part.astype(np.float32)
        br, lum = d[..., 2] / np.maximum(d[..., 0], 1), d @ LUMA
        change = np.abs(cv2.blur(d, (3, 3)) - self.plate3).max(2)
        c = (self.on_rug & (lum > 130) & (br > 0.60) & (br < 1.0)).astype(np.uint8)
        c = cv2.morphologyEx(c, cv2.MORPH_OPEN, ellipse(3))
        out = np.zeros_like(c)
        for p in components(c, least=14):
            tone, light = float(np.median(p.of(br))), float(np.median(p.of(lum)))
            seen = np.median(p.of(net)) >= (0.55 if tone < 0.90 else 0.30)
            same = (np.median(p.of(change)) < 30 and tone < 0.912 and tone - np.median(p.of(self.tone)) < 0.075
                    and abs(light - np.median(p.of(self.luma))) < 11)
            if same or not seen:
                p.put(out, 1)
        return cv2.dilate(out, ellipse(5))

    def sure(self, part: np.ndarray, dog: np.ndarray, net: np.ndarray) -> tuple[np.ndarray, ...]:
        """(certainly dog, possibly dog, his tag) of one frame, cut to BOX."""
        toy = self.toy(part)
        d = part.astype(np.float32)
        br = d[..., 2] / np.maximum(d[..., 0], 1)
        cream = ((br > 0.6) & (br < 0.92) & (d.max(2) > 130)).astype(np.uint8)
        c = cv2.erode(dog, ellipse(7), borderValue=1)
        for p in components(cream, 4, least=6):              # the rug inside the loops of his rope
            wide = (slice(max(p.y0 - 3, 0), p.y1 + 3), slice(max(p.x0 - 3, 0), p.x1 + 3))
            piece = np.zeros(cream[wide].shape, np.uint8)
            piece[p.y0 - wide[0].start:p.y1 - wide[0].start, p.x0 - wide[1].start:p.x1 - wide[1].start] = p.mask
            ring = cv2.dilate(piece, ellipse(7)) - piece
            if toy[wide][ring > 0].mean() > 0.2:
                c[wide][cv2.dilate(piece, ellipse(5)) > 0] = 0
        c[self.rug_pieces(part, net) > 0] = 0
        tag = self.tag(part, dog)
        c = np.maximum(c, cv2.erode((d.max(2) < 50).astype(np.uint8), ellipse(3)))
        o = cv2.dilate(np.maximum(np.maximum(dog, toy), tag), ellipse(13))
        cut = (slice(BOX[1] - Y0, BOX[3] - Y0), slice(BOX[0] - X0, BOX[2] - X0))
        return c[cut], o[cut], tag[cut]

    def track(self, pairs) -> np.ndarray | None:
        """frames x h x w of 0 / 128 / 255, or None when he is never in the sun."""
        cores, reach, tags = (np.stack(x) for x in zip(*pairs))
        n, h, w = len(cores), cores.shape[1] // SCALE, cores.shape[2] // SCALE
        sun = self.sun[BOX[1]:BOX[3], BOX[0]:BOX[2]].reshape(h, SCALE, w, SCALE).max((1, 3))
        out = np.zeros((n, h, w), np.uint8)
        for i in range(n):
            a, z = max(0, i - 1), min(n, i + 2)
            tag = tags[i] & np.maximum(reach[a], reach[z - 1])      # small and quick: one neighbour is enough
            c = np.maximum(cores[a:z].min(0), tag).reshape(h, SCALE, w, SCALE).min((1, 3))
            o = reach[a:z].max(0).reshape(h, SCALE, w, SCALE).max((1, 3))
            out[i] = np.where(c > 0, 255, np.where(o > 0, 128, 0))
        out[:, ~sun] = 0
        return out if out.any() else None


def write_track(path: Path, track: np.ndarray) -> int:
    n, h, w = track.shape
    delta = track.copy()
    delta[1:] ^= track[:-1]
    data = struct.pack("<4sBBHHHH", b"POCC", 3, 0, h, n, w, 0) + zlib.compress(delta.tobytes(), 9)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data)


def network_frames(kit: Kit, finder: Finder, clip: str, net: Network):
    for _, frame in kit.decode_frames(clip):
        part = frame[Y0:Y1, X0:X1]
        rough = finder.rough(part)
        matte = net(part, rough)
        yield finder.sure(part, finder.dog(part, rough, matte), matte)


def build(kit: Kit, clips, frames_of, out_dir: Path) -> dict:
    finder, tracks = Finder(kit), {}
    for clip in clips:
        track = finder.track(frames_of(kit, finder, clip))
        if track is None:
            print(clip, "never in the sun", flush=True)
            continue
        rel = f"textures/sun_tracks/{clip}.occ"
        size = write_track(out_dir / rel, track)
        tracks[clip] = {"file": rel, "width": track.shape[2], "height": track.shape[1], "frames": len(track), "bytes": size}
        print(clip, len(track), size, flush=True)
    return tracks


def write_meta(kit_dir: Path, tracks: dict) -> None:
    path = kit_dir / "light_kit.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["sun_tracks"] = {
        "box": list(BOX), "scale": SCALE,
        "levels": {"room": 0, "look_at_pixel": 128, "dog": 255},
        "note": "a clip without a track has no dog in the sun on the rug",
        "tracks": dict(sorted(tracks.items())),
    }
    path.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args(argv)
    kit, net = Kit(KIT_DIR), Network(a.model)
    old = kit.meta.get("sun_tracks", {}).get("tracks", {})
    todo = a.clips or [c for c in kit.meta["clips"] if c not in FORBIDDEN and kit.clip_path(c).exists()]
    new = build(kit, todo, lambda k, f, c: network_frames(k, f, c, net), KIT_DIR)
    write_meta(KIT_DIR, {**{c: t for c, t in old.items() if c not in todo}, **new})
    return 0


if __name__ == "__main__":
    sys.exit(main())
