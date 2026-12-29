"""Look for sunny scraps around the animal and dark patches on it, in every day clip.

Clouds, rain, dusk and the lamp take the direct sun off the room.  Two things go wrong:
    scrap  a piece of the sunny room stays white at the animal's outline (MK-R-04, 29 Dec)
    patch  a piece of the animal loses light as if it were room (eyes, tag, chest)
Both are counted on the frames of every clip and the worst ones are drawn, sun removed.

    python -m light_kit.check_sun --out sheet.jpg [--clips MK-R-04 ...] [--packs <base> <plus>]

The numbers only put the clips in order.  Look at the sheet: eyes, tag, collar, loops of
a toy, outline.  Run it for every new animal, room or clip, after `sun_tracks`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .common import KIT_DIR
from .render import Kit

SUNNY = 0.97        # the sun map says that the sun lights this pixel
ROOM, ANIMAL = 12, 70   # distance to the empty room: surely room, surely animal
SPOT = 9            # a fault is a spot, not a single pixel


def spot(mask: np.ndarray) -> tuple[float, int, int]:
    share = cv2.blur(mask.astype(np.float32), (SPOT, SPOT))
    y, x = np.unravel_index(int(share.argmax()), share.shape)
    return float(share[y, x]), int(x), int(y)


def faults(kit: Kit, clip: str, index: int, day: np.ndarray, sunny: np.ndarray, plate: np.ndarray):
    out = kit.remove_sun(day, 1.0, levels=kit.sun_levels(clip, index))
    away = np.abs(day.astype(np.int16) - plate.astype(np.int16)).max(2)
    loss = (day.astype(np.int16) - out.astype(np.int16)).max(2)
    # the room far from the animal always loses its sun; what counts is the room next to it
    near = cv2.dilate((away > ANIMAL).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    scrap = sunny & near & (away < ROOM) & (loss < 8)
    patch = sunny & (away > ANIMAL) & (loss > 25)
    return out, spot(scrap), spot(patch)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(KIT_DIR))
    ap.add_argument("--packs", nargs="*", help="pack folders with the clips (default: the pack of the kit)")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--step", type=int, default=4, help="look at every Nth frame")
    ap.add_argument("--top", type=int, default=24, help="clips on the sheet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    kit = Kit(a.kit)
    if a.packs:
        kit.clip_path = lambda clip: next(p for p in (Path(f) / "clips" / kit.meta["clips"][clip]["file"]
                                                      for f in a.packs) if p.exists())
    sunny, plate = kit.sun_map.min(2) < SUNNY, kit.day_plate
    rows = []
    for clip in a.clips or sorted(kit.meta["clips"]):
        worst = {}
        for i, day in kit.decode_frames(clip, list(range(0, kit.meta["clips"][clip]["frames"], a.step))):
            out, scrap, patch = faults(kit, clip, i, day, sunny, plate)
            for name, found in (("scrap", scrap), ("patch", patch)):
                if name not in worst or found[0] > worst[name][0][0]:
                    worst[name] = (found, i, day, out)
        if not worst:
            raise SystemExit(f"{clip}: no frames could be read (ffmpeg 5.1 or newer is needed)")
        rows.append((max(w[0][0] for w in worst.values()), clip, worst))
        print(clip, " ".join(f"{n} {w[0][0]:.2f} @{w[1]}" for n, w in worst.items()), flush=True)
    rows.sort(key=lambda r: -r[0])
    tiles = []
    for _, clip, worst in rows[:a.top]:
        line = []
        for name, ((score, x, y), i, day, out) in worst.items():
            x0, y0 = int(np.clip(x - 80, 0, day.shape[1] - 160)), int(np.clip(y - 60, 0, day.shape[0] - 120))
            for picture in (day, out):
                tile = cv2.resize(picture[y0:y0 + 120, x0:x0 + 160, ::-1], None, fx=2, fy=2,
                                  interpolation=cv2.INTER_CUBIC)
                line.append(tile)
            cv2.putText(line[-2], f"{clip} {name} {score:.2f} @{i}", (6, 20), 0, 0.55, (0, 0, 255), 2)
        tiles.append(np.hstack(line))
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
