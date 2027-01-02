"""The film Pavel judges: a clip exactly as the app plays it, on the plate, between its real neighbours, in every light it has.

Before January he judged raw takes on the PC and saw the joins, the other lights and the cleaned room for the first time on the
phone, after the pack, the weather and the album had been made from them.

    python scripts/qa/preview_chain.py <pack> [<second half>] --ids MK-S-69_b,MK-S-68_a --out build/preview/<batch>

One mp4 per clip and light: a clip that ends in the start pose > the clip > a loop of the end pose. The name of the clip is
written above the room, a red dot marks the eight frames around each join. --slow adds the joins again at quarter speed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_frames import Pack                                    # noqa: E402


def neighbour(pack: Pack, clip: dict, before: bool):
    """A clip of the same light whose end (start) is this clip's start (end); loops first, not the clip itself."""
    pose = clip["poseStart"] if before else clip["poseEnd"]
    fits = []
    for folder, c in pack.clips:
        if c["phase"] != clip["phase"] or c["file"] == clip["file"]:
            continue
        if (c["poseEnd"] if before else c["poseStart"]) != pose or pose == "empty":
            continue
        if (clip["id"] in c.get("avoidNext", [])) if before else (c["id"] in clip.get("avoidNext", [])):
            continue
        fits.append((c["poseStart"] != c["poseEnd"], c["id"], folder, c))
    return min(fits, key=lambda f: f[:2])[2:] if fits else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slow", action="store_true")
    a = ap.parse_args(argv)
    pack, out, made = Pack(a.packs), Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    wanted, done = set(a.ids.split(",")), set()
    for folder, clip in pack.clips:
        if (clip["id"] not in wanted and clip["id"].split("__")[0] not in wanted) or clip["file"] in done:
            continue
        done.add(clip["file"])
        chain = [x for x in (neighbour(pack, clip, True), (folder, clip), neighbour(pack, clip, False)) if x]
        path = out / f"{clip['id']}.mp4"
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "720x1280", "-r", "24", "-i", "-",
                              "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                             stdin=subprocess.PIPE)
        films, joins = [], []
        for f, c in chain:
            films.append((c["id"], [x for _, x in pack.frames(f, c)]))
        total = 0
        for _, film in films[:-1]:
            total += len(film)
            joins.append(total)
        flat = [(name, im) for name, film in films for im in film]

        def put(i, tag=""):
            name, im = flat[i]
            im = im.copy()
            cv2.putText(im, f"{name}{tag}", (24, 60), 0, .9, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(im, f"{name}{tag}", (24, 60), 0, .9, (40, 40, 40), 2, cv2.LINE_AA)
            if any(-4 <= i - j < 4 for j in joins):
                cv2.circle(im, (680, 50), 14, (0, 0, 255), -1)
            p.stdin.write(im.tobytes())
        for i in range(len(flat)):
            put(i)
        if a.slow:
            for j in joins:
                for i in range(max(0, j - 12), min(len(flat), j + 12)):
                    for _ in range(4):
                        put(i, "  x0.25")
        p.stdin.close()
        if p.wait():
            raise SystemExit(f"ffmpeg failed for {path}")
        made.append(path)
        print(path.name, " > ".join(n for n, _ in films), flush=True)
    if not made:
        raise SystemExit("no such clips in the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
