"""Album cards against the clips: card picture | title and caption | 12 frames of the clip.

On 28 Dec the picture of "Whole-body wag" and five others came from another clip and twelve
captions told something that does not happen.  Look at every row: is the picture a moment of
this clip, does the caption say what he really does?  Run it after every retake or new clip.

    python scripts/qa/album_sheet.py --app <petanimation-android> --out <folder>

"match" is how well the card picture is found inside the clip.  Correct cards give 0.70-0.99
(some pictures are touched up), so it only says where to look first.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from pack_frames import Pack

DATA = "app/src/main/java/com/petanimation/app/data"


def cards(app: Path) -> list[dict]:
    habits = (app / DATA / "Habits.kt").read_text(encoding="utf-8")
    previews = (app / DATA / "HabitPreviews.kt").read_text(encoding="utf-8")
    art = dict(re.findall(r"^    (\w+)\(R\.drawable\.(\w+)\)", habits, re.M))
    families = {name: re.findall(r'"(\w+)"', body)
                for name, body in re.findall(r"HabitFamily\.(\w+) -> listOf\(([^)]*)\)", previews)}
    found = re.findall(r'title = "([^"]+)",\s*category = "([^"]+)",\s*description = "([^"]+)",'
                       r"\s*family = HabitFamily\.(\w+)", habits)
    return [dict(title=t, caption=d, art=art[f], families=families[f]) for t, _, d, f in found]


def match(card: np.ndarray, frames: list[np.ndarray]) -> tuple[float, int]:
    grey = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    best = (-1.0, 0)
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (360, 640)) for f in frames[::4]]
    for width in range(120, 361, 20):
        height = width * grey.shape[0] // grey.shape[1]
        if height > 640:
            continue
        piece = cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA)
        for i, frame in enumerate(small):
            best = max(best, (float(cv2.matchTemplate(frame, piece, cv2.TM_CCOEFF_NORMED).max()), i * 4))
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--packs", nargs="+", help="default: the Mikki packs of the app")
    ap.add_argument("--rows", type=int, default=8, help="cards on one sheet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    app, out = Path(a.app), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pack = Pack(a.packs or [app / m / "src/main/assets/packs/mikki_room_v2" for m in ("mikkiplus", "mikkibase")])
    rows, scores = [], []
    for card in cards(app):
        same = [(f, c) for name in card["families"] for f, c in pack.clips if c["family"] == name]
        if not same:
            print(f"NO CLIP  {card['title']}")
            continue
        folder, clip = next((x for x in same if x[1]["phase"] == "day"), same[0])
        frames = [f for _, f in pack.frames(folder, clip)]
        picture = cv2.imread(str(app / f"app/src/main/res/drawable-nodpi/{card['art']}.webp"))
        score, at = match(picture, frames)
        scores.append((score, card["title"], clip["id"], at))
        tiles = [cv2.resize(picture, (200, 200))]
        tiles += [cv2.resize(frames[int(i)][560:, :], (200, 200)) for i in np.linspace(0, len(frames) - 1, 12)]
        bar = np.full((26, 2600, 3), 255, np.uint8)
        cv2.putText(bar, f"{card['title']} | {card['caption']} | {clip['id']} | match {score:.2f} at frame {at}",
                    (4, 19), 0, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, np.hstack(tiles)]))
    for i in range(0, len(rows), a.rows):
        cv2.imwrite(str(out / f"album_{i // a.rows + 1}.jpg"), np.vstack(rows[i:i + a.rows]))
    for score, title, clip, at in sorted(scores):
        print(f"{score:.2f}  {title}: {clip} frame {at}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
