"""Frame check of finished clips: does the room stay the room, is the outline of the animal clean, do the joins hold.

Written on 1 Jan 2027, after Pavel found on the phone what the brightness and join numbers had missed: a post
growing out of the skirting board, a cushion with broken stripes, torn cut-out edges around the whole dog.

    python scripts/qa/clip_review.py <pack folder> [<second half of the split>] --out <folder> [--ids MK-S-50b,MK-S-60_v2]

Per clip one sheet <id>.jpg:
  top     difference from the room plate x5 at five moments (flat grey = the room is untouched; the animal and his
          shadow are the only thing that may be seen)
  bottom  the whole outline of the animal at 3x: first frame, middle, last frame
and a second sheet <id>_things.jpg: the furniture around the animal (armchair and plaid by default) at twelve moments,
each with its difference from the plate. Three or four moments are not enough: a plaid that hangs another way
for two seconds, or an arm of the chair that grows back when he lies down, is seen on the phone at once.
and one line in review.csv:
  things      pixels of that furniture that are not the plate's, at the worst of the twelve moments (dark fur and what
              lies next to it is left out; a first-look number for dark animals only)
  tail_jump   how much the room changes in the last five frames (a redrawn room that snaps back)
  step        the largest change of the room between two neighbouring frames
  join_out / join_with   worst join with a clip that may follow (blurred difference of last and first frame)
The numbers only sort the list, worst first. Every sheet is looked at at full size, by a person or by Claude.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from pack_frames import Pack

ROOM, EDGE = (0.05, 0.25, 0.5, 0.75, 0.95), (0.0, 0.5, 1.0)


def blur(a: np.ndarray, s: float = 2.0) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), s)


def animal(frame: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """The largest thing that is not the plate (the animal, his toy, his shadow)."""
    low = 26 if plate[700:].mean() > 80 else 11          # a dark animal in the dark room differs less
    d = (blur(np.abs(frame.astype(np.float32) - plate).max(2)) > low).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(d, np.ones((15, 15), np.uint8)))
    return (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8) if n > 1 else np.zeros(d.shape, np.uint8)


def crop(frame: np.ndarray, mask: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.zeros((height, width, 3), np.uint8)
    if not mask.any():
        return out
    x, y, w, h = cv2.boundingRect(mask)
    part = frame[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
    s = min(width / part.shape[1], height / part.shape[0], 3.0)
    part = cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)[:height, :width]
    out[:part.shape[0], :part.shape[1]] = part
    return out


def things(clip: dict, frames: list, plate: np.ndarray, box: tuple, out: Path) -> tuple:
    """Armchair and plaid at twelve moments: the picture, and under it what is not the plate."""
    x0, y0, x1, y1 = box
    night = clip["phase"] == "night"
    p, n = plate[y0:y1, x0:x1].astype(np.float32), len(frames)
    limit, dark_to, worst, cells = (7 if night else 15), (26 if night else 62), (0, 0), []
    for i in sorted({round(t * (n - 1) / 11) for t in range(12)}):
        f = frames[i][y0:y1, x0:x1].astype(np.float32)
        d = np.abs(blur(f, 1) - blur(p, 1)).max(2)
        fur = cv2.morphologyEx(((blur(f, 1).mean(2) < dark_to) & (d > limit)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        bad = ((d > limit) & (cv2.dilate(fur, np.ones((23, 23), np.uint8)) == 0)).astype(np.uint8)
        count = int(cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum())
        worst = max(worst, (count, i))
        look = (np.power(f / 255.0, 0.6) * 255 if night else f).astype(np.uint8)
        grey = cv2.cvtColor(np.clip(d * (9 if night else 5), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cell = np.vstack([look, grey])
        cv2.putText(cell, f"{i}  {count}", (5, 16), 0, 0.5, (0, 0, 255), 1)
        cells.append(cell)
    cells += [np.zeros_like(cells[0])] * (-len(cells) % 6)
    sheet = np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)])
    cv2.imwrite(str(out / f"{clip['id']}_things.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return worst


def review(pack: Pack, folder: Path, clip: dict, out: Path, box: tuple):
    plate = pack.plate(f"bg_{clip['phase']}.png")
    frames = [f for _, f in pack.frames(folder, clip)]
    n, last = len(frames), len(frames) - 1
    top = []
    for t in ROOM:
        d = frames[round(t * last)].astype(np.float32) - plate
        d -= np.median(d.reshape(-1, 3), 0)
        top.append(cv2.resize(np.clip(128 + 5 * d, 0, 255).astype(np.uint8)[560:], (420, 420), interpolation=cv2.INTER_AREA))
    top = np.hstack(top)
    masks = [animal(frames[i], plate) for i in range(0, n, 6)] + [animal(frames[last], plate)]
    low = []
    for t in EDGE:
        i = round(t * last)
        low.append(crop(frames[i], animal(frames[i], plate), 700, 620))
    night = clip["phase"] == "night"
    low = np.hstack(low)
    if night:                                       # dark fur on a dark room: lift it for the eye only
        low = (np.power(low / 255.0, 0.65) * 255).astype(np.uint8)
    for x, text in ((6, f"{clip['id']}  {clip['poseStart']} > {clip['poseEnd']}  {n} frames"),):
        cv2.putText(top, text, (x, 24), 0, 0.7, (0, 0, 255), 2)
    for k, name in enumerate(("first", "middle", "last")):
        cv2.putText(low, name, (700 * k + 6, 610), 0, 0.7, (0, 255, 255), 2)
    cv2.imwrite(str(out / f"{clip['id']}.jpg"), np.vstack([top, low]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    room = cv2.dilate(np.maximum.reduce(masks), np.ones((9, 9), np.uint8)) == 0      # never touched by the animal
    small = [blur(cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2), 1.5) for f in frames]
    half = lambda m: cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
    step = max((float((np.abs(small[i] - small[i - 1]) * half(room)).max()) for i in range(1, n)), default=0.0)
    near = cv2.dilate(masks[-1], np.ones((9, 9), np.uint8)) == 0
    jump = float((np.abs(small[last] - small[max(0, last - 5)]) * half(near)).max())
    return frames[0], frames[last], round(jump, 1), round(step, 1), things(clip, frames, plate, box, out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", help="clip names without the phase (MK-S-50b) or full ids; without it: the whole pack")
    ap.add_argument("--things", default="40,760,440,1040", help="x0,y0,x1,y1 of the furniture around the animal, in room pixels")
    a = ap.parse_args(argv)
    box = tuple(int(v) for v in a.things.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pack, wanted = Pack(a.packs), set(filter(None, (a.ids or "").split(",")))
    asked = lambda c: not wanted or c["id"] in wanted or c["id"].split("__")[0] in wanted
    chosen = [(f, c) for f, c in pack.clips if asked(c)]
    if not chosen:
        raise SystemExit("no such clips in the manifest")
    ends, rows = {}, []
    for folder, clip in chosen:
        first, last, jump, step, (count, at) = review(pack, folder, clip, out, box)
        ends[clip["id"]] = (first, last)
        rows.append({"id": clip["id"], "start": clip["poseStart"], "end": clip["poseEnd"], "tail_jump": jump, "step": step,
                     "things": count, "things_at": at})
        print(clip["id"], "tail_jump", jump, "step", step, "things", count, "at", at, flush=True)
    phase, entry = {c["id"]: c["phase"] for _, c in chosen}, {c["id"]: c for _, c in chosen}
    for row in rows:
        worst = (0.0, "")
        for other, (first, _) in ends.items():
            if phase[other] == phase[row["id"]] and entry[other]["poseStart"] == row["end"] and row["end"] != "empty":
                d = float(blur(np.abs(ends[row["id"]][1].astype(np.float32) - first).mean(2)).max())
                worst = max(worst, (d, other))
        row["join_out"], row["join_with"] = round(worst[0], 1), worst[1]
    rows.sort(key=lambda r: -max(r["tail_jump"], r["step"], r["join_out"], r["things"] / 20))
    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} sheets in {out}: look at every one of them at full size")
    return 0


if __name__ == "__main__":
    sys.exit(main())
