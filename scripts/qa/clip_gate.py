"""The one question behind every repair of January 2027, asked of EVERY frame: is the room still the plate, except for the
animal and its shadow? Red or green, no list to interpret.

    python scripts/qa/clip_gate.py --animal mikki --masks <folder of *_mask.npz> --out <folder> <pack> [<second half>] [--ids A,B]
    python scripts/qa/clip_gate.py --animal mikki --self-test          known faulty clips must be red, their repairs green

For each clip (all lights of it share one mask):
  changing   largest spot outside the animal that changes while the clip runs (pixels). The plaid, an arm of the chair, door
             planks, a patch of sun, a mark that vanishes at the end: everything Pavel found on 1-2 Jan is in this number
  ends       largest spot that changes in the first or last six frames although he stands still there
  steady     largest spot that differs from the plate all the time: another plaid, another arm of the chair. Quiet inside the clip,
             seen the moment he moves away or another clip follows
  bright     the same for spots that are lighter than the plate: a shadow never makes the floor lighter
Red when changing >= 60, ends >= 40, bright >= 60 or steady >= 150 (pixels). Yellow: steady 60-149, look at the join.
Left out: the animal and 7 px around it; the cushion while it carries him (it bends) and 20 frames after; a darker, smooth spot inside the shadow
zones of the passport (block "clean"), not farther from him than "reach".

Exit code 1 when a clip is red: such a clip is not shown to Pavel and not packed. Green does not accept a clip: it proves the
ROOM, not the animal. A hole in the silhouette is green here (the plate shows through it): that is what "lost" and "look" in
clean.csv and the two sheets of clip_review.py are for. The same for a second tail, a wrong face, a torn edge.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_frames import Pack                                    # noqa: E402

W, H = 720, 1280
CHANGING, ENDS, BRIGHT, STEADY = 60, 40, 60, 150


def disc(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def blur(a, s=1.0):
    return cv2.GaussianBlur(a, (0, 0), s)


def largest(m: np.ndarray, box) -> tuple:
    n, _, s, c = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    if n < 2:
        return 0, None
    i = 1 + int(s[1:, 4].argmax())
    return int(s[i, 4]), (int(c[i][0]) + box[0], int(c[i][1]) + box[1])


class Zones:
    def __init__(self, spec: dict, place: str | None):
        spec = {**spec, **spec.get("places", {}).get(place, {})}
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.support = np.zeros((H, W), bool)
        if spec.get("support"):
            cx, cy, rx, ry = spec["support"]
            self.support = ((xx - cx) / (rx * 1.1)) ** 2 + ((yy - cy - 4) / (ry * 1.28)) ** 2 < 1       # its soft shadow too
        m = np.zeros((H, W), np.uint8)
        for zone in spec.get("shadow", []):
            cv2.fillPoly(m, [np.array(zone["polygon"], np.int32)], 1)
        self.shadow = m > 0
        self.reach = float(spec.get("reach", 260))


def gate(frames, plate: np.ndarray, mask: np.ndarray, box, zones: Zones, night: bool, every: int = 1) -> tuple:
    """frames: iterable of (index, full BGR frame); mask n x h x w for box. Returns numbers and the map of changes."""
    x0, y0, x1, y1 = (int(v) for v in box)
    cut = (slice(y0, y1), slice(x0, x1))
    p = blur(plate[cut].astype(np.float32))
    th = np.maximum(8 if night else 15, p.mean(2) * .10)
    support, shadow = zones.support[cut], zones.shadow[cut]
    lo, hi = np.full(p.shape, 999, np.float32), np.full(p.shape, -999, np.float32)
    seen, always = np.zeros(p.shape[:2], np.int32), np.zeros(p.shape[:2], np.int32)
    bright, kept, n = (0, None, None), {}, len(mask)
    on = np.array([((m > 25) & support).sum() > 250 for m in mask])
    busy = np.array([on[max(0, t - 20):t + 14].any() for t in range(n)])          # the cushion springs back for 20 frames after he has left
    for t, frame in frames:
        t = min(t, n - 1)
        f = blur(frame[cut].astype(np.float32))
        d = f - p
        a = (mask[t] > 25).astype(np.uint8)
        skip = cv2.dilate(a, disc(15)) > 0
        if busy[t]:
            skip |= support
        hit = np.abs(d).max(2) > th
        if a.any():
            far = cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
            skip |= cv2.morphologyEx((hit & shadow & (d.max(2) < th * .8) & (far < zones.reach)).astype(np.uint8), cv2.MORPH_CLOSE, disc(5)) > 0
        free = ~skip
        if a.any():                                             # the soft rim of his shadow: darker does not count there, lighter does
            d = np.where((shadow & (far < zones.reach))[..., None], np.maximum(d, 0), d)
            hit = np.abs(d).max(2) > th
        size, where = largest(free & hit & ((f - p).min(2) > 0) & shadow, box)
        if size > bright[0]:
            bright = (size, t, where)
        lo, hi = np.where(free[..., None], np.minimum(lo, d), lo), np.where(free[..., None], np.maximum(hi, d), hi)
        seen += free
        always += free & hit
        if t < 6 or t >= n - 6:
            kept[t] = (f, a)
    ok = seen > 1
    moving = np.where(ok, (hi - lo).max(2), 0)
    changing, where = largest(moving > th * 1.15, box)
    steady, _ = largest(ok & (always > .9 * seen), box)
    ends = (0, None, None)
    for e, other in ((n - 1, n - 6), (0, 5)):
        if e in kept and other in kept:
            a = cv2.dilate(np.maximum(kept[e][1], kept[other][1]), disc(23)) > 0
            size, at = largest((np.abs(kept[e][0] - kept[other][0]).max(2) > th * .8) & ~a & ~support, box)
            if size > ends[0]:
                ends = (size, e, at)
    row = dict(changing=changing, changing_at=where, ends=ends[0], ends_frame=ends[1], ends_at=ends[2], bright=bright[0],
               bright_frame=bright[1], bright_at=bright[2], steady=steady)
    red = changing >= CHANGING or ends[0] >= ENDS or bright[0] >= BRIGHT or steady >= STEADY
    row["gate"] = "RED" if red else "yellow" if steady >= STEADY * .4 else "green"
    return row, moving


def widen(mask: np.ndarray, box, rect) -> tuple:
    """The gate looks at everything the clip can change, not only at the box the animal was tracked in."""
    x0, y0, x1, y1 = (int(v) for v in box)
    u0, v0, u1, v1 = min(x0, rect[0]), min(y0, rect[1]), max(x1, rect[2]), max(y1, rect[3])
    if (u0, v0, u1, v1) == (x0, y0, x1, y1):
        return mask, (x0, y0, x1, y1)
    out = np.zeros((len(mask), v1 - v0, u1 - u0), np.uint8)
    out[:, y0 - v0:y1 - v0, x0 - u0:x1 - u0] = mask
    return out, (u0, v0, u1, v1)


def find_mask(folder: Path, clip: dict):
    """One mask for all lights; <take>r is the take played backwards."""
    name = clip["id"].split("__")[0]
    for cand, back in ((name, False), (name[:-1] if name.endswith("r") else "", True)):
        p = folder / f"{cand}_mask.npz"
        if cand and p.exists():
            z = np.load(p)
            return (z["A"][::-1] if back else z["A"]), [int(v) for v in z["box"]]
    return None, None


def self_test(passport: dict) -> int:
    """scripts/qa/known_faults: before/<clip>.mp4 was found by Pavel or by Claude, after/<clip>.mp4 is the accepted repair."""
    folder, bad = ROOT / "scripts" / "qa" / "known_faults", 0
    for case in json.loads((folder / "cases.json").read_text(encoding="utf-8"))["cases"]:
        z = np.load(folder / case["mask"])
        plate = cv2.imread(str(ROOT / passport["plates"][case["phase"]]))
        zones = Zones(passport["clean"], case.get("place"))
        was = 1
        for side in ("before", "after"):
            mask, box = widen(z["A"], z["box"], case["rect"])
            row, _ = gate(read(folder / side / case["file"], plate, case["rect"]), plate, mask, box, zones, case["phase"] == "night")
            worst = max(row["changing"], row["ends"], row["bright"], row["steady"])
            if side == "before":
                was, good = max(worst, 1), row["gate"] == "RED"
            else:                                               # the hand-made repairs of Mikki may keep a rest, the common tool may not
                good = row["gate"] != "RED" or ("clean_take" not in case.get("after", "") and worst <= .15 * was)
            bad += not good
            print("ok  " if good else "FAIL", side, case["file"], {k: row[k] for k in ("gate", "changing", "changing_at", "ends", "bright", "steady")}, "|", case["fault"], flush=True)
    print("self-test", "passed" if not bad else f"FAILED: {bad}")
    return 1 if bad else 0


def read(path: Path, plate: np.ndarray, rect):
    from pack_frames import feather
    v, i = cv2.VideoCapture(str(path)), 0
    x0, y0, x1, y1 = rect
    a = None if (x0, y0, x1, y1) == (0, 0, W, H) else feather(rect, 32.0, plate.shape)
    while True:
        ok, f = v.read()
        if not ok:
            break
        if a is not None:
            full = plate.astype(np.float32).copy()
            full[y0:y1, x0:x1] += a * (f.astype(np.float32) - full[y0:y1, x0:x1])
            f = full
        yield i, f
        i += 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="*")
    ap.add_argument("--animal", required=True)
    ap.add_argument("--masks")
    ap.add_argument("--out")
    ap.add_argument("--ids")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    passport = json.loads((ROOT / "animals" / a.animal / "animal.json").read_text(encoding="utf-8"))
    if a.self_test:
        return self_test(passport)
    if not (a.packs and a.masks and a.out):
        ap.error("give the pack, --masks and --out")
    out, pack, rows, none = Path(a.out), Pack(a.packs), [], []
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(filter(None, (a.ids or "").split(",")))
    files = set()
    for folder, clip in pack.clips:
        if (folder, clip["file"]) in files:                     # bedtime plays the evening file
            continue
        if wanted and clip["id"] not in wanted and clip["id"].split("__")[0] not in wanted:
            continue
        mask, box = find_mask(Path(a.masks), clip)
        if mask is None:
            none.append(clip["id"])
            continue
        files.add((folder, clip["file"]))
        phase = {"bedtime": "evening"}.get(clip["phase"], clip["phase"])
        plate = pack.plate(f"bg_{phase}.png")
        mask, box = widen(mask, box, clip["patch"]["rect"] if clip.get("mode") == "patch" else (0, 0, W, H))
        row, moving = gate(pack.frames(folder, clip), plate, mask, box, Zones(passport["clean"], clip.get("place")), clip["phase"] == "night")
        rows.append({"id": clip["id"], **row})
        print(clip["id"], row, flush=True)
        if row["gate"] == "RED":
            x0, y0, x1, y1 = box
            heat = cv2.applyColorMap(np.clip(moving * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(out / f"{clip['id']}_changes.jpg"), np.hstack([plate[y0:y1, x0:x1].astype(np.uint8), heat]))
    rows.sort(key=lambda r: ({"RED": 0, "yellow": 1, "green": 2}[r["gate"]], -r["changing"]))
    if rows:
        with open(out / "gate.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    red = [r["id"] for r in rows if r["gate"] == "RED"]
    print(f"{len(rows)} clips, {len(red)} red: {', '.join(red) or '-'}")
    if none:
        print(f"{len(none)} clips have no mask and were NOT checked: {', '.join(none)}")
    return 1 if red or none else 0


if __name__ == "__main__":
    sys.exit(main())
