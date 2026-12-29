"""One picture per pose: every clip that starts or ends in a pose must do it on the same picture.

The app joins clips of one manifest pose without a cut.  On 28 Dec six takes of Mikki used
another picture of the same anchor and he changed his size at the join (237 times in 240
simulated days).  This check compares the first and last frame of every clip with the
middle picture of its pose and phase.

    python scripts/qa/check_pose_pictures.py <pack folder> [<second half of the split>] [--out sheet.jpg]

Exit code 1 when a pose has two pictures: give the odd takes their own pose
(`s5_spec.SECOND_PICTURE`, `<anchor>_b`) or make them again from the right anchor.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import cv2
import numpy as np

from pack_frames import Pack

TILE, STEP = 64, 56
MOVED = 0.5         # pixels; clips that belong together measure below 0.1
TILES = 3           # that many tiles must have moved, one alone is noise


def grey(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)


def shift(a: np.ndarray, b: np.ndarray) -> float | None:
    """How far tile b lies from tile a, in pixels; None on a tile without detail."""
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8
    s = (slice(4, -4), slice(4, -4))
    x, y = gx[s], gy[s]
    if np.linalg.eigvalsh([[float((x * x).mean()), float((x * y).mean())],
                           [float((x * y).mean()), float((y * y).mean())]])[0] < 6:
        return None
    j = np.stack([x.ravel(), y.ravel(), b[s].ravel(), np.ones(x.size, np.float32)], 1).astype(np.float64)
    h, t = j.T @ j, np.zeros(2)
    for _ in range(6):
        moved = cv2.warpAffine(b, np.float32([[1, 0, t[0]], [0, 1, t[1]]]), b.shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        step = np.linalg.lstsq(h, j.T @ (a[s] - moved[s]).ravel().astype(np.float64), rcond=None)[0][:2]
        t += np.clip(step, -1, 1)
        if np.abs(step).max() < 0.01:
            break
    return float(np.hypot(*t))


def distance(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """(tiles that moved, largest shift) between two grey frames."""
    count, worst = 0, 0.0
    for y in range(0, a.shape[0] - TILE + 1, STEP):
        for x in range(0, a.shape[1] - TILE + 1, STEP):
            box = (slice(y, y + TILE), slice(x, x + TILE))
            if np.abs(a[box] - b[box]).max() < 6:
                continue
            m = shift(a[box], b[box])
            if m is not None and m > MOVED:
                count, worst = count + 1, max(worst, m)
    return count, worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--out", help="sheet with the odd clips next to the picture of the pose")
    a = ap.parse_args(argv)
    pack, groups = Pack(a.packs), defaultdict(list)
    for folder, clip in pack.clips:
        first, last = pack.ends(folder, clip)
        groups[clip["poseStart"], clip["phase"]].append((clip["id"], "start", first[::2, ::2], grey(first)))
        groups[clip["poseEnd"], clip["phase"]].append((clip["id"], "end", last[::2, ::2], grey(last)))
    bad, rows = 0, []
    for (pose, phase), ends in sorted(groups.items()):
        if len(ends) < 2:
            continue
        middle = np.median(np.stack([e[3] for e in ends[:25]]), 0).astype(np.float32)
        good = min(ends, key=lambda e: float(np.abs(e[3] - middle).mean()))
        for clip, side, small, picture in ends:
            tiles, worst = distance(good[3], picture)
            if tiles < TILES:
                continue
            bad += 1
            print(f"TWO PICTURES  {pose} / {phase}: {clip} {side} - {tiles} tiles moved, up to {worst:.1f} px"
                  f" (pose picture: {good[0]} {good[1]})")
            row = np.hstack([good[2], small, cv2.absdiff(good[2], small) * 3])[330:]
            cv2.putText(row, f"{pose} {phase}: {good[0]} | {clip} {side} | difference x3", (8, 24), 0, 0.6, (0, 0, 255), 2)
            rows.append(row)
    print(f"{len(pack.clips)} clips, {len(groups)} poses x phases, {bad} ends on another picture")
    if a.out and rows:
        cv2.imwrite(a.out, np.vstack(rows[:20]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
