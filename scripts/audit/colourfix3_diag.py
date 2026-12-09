#!/usr/bin/env python
"""Diagnostic: decoded gate/wrap for selected packs and clips."""
import os
import sys

import numpy as np

import colourfix3_common as C3
import colourfix3_trial as T


def main():
    packs = {"colourfix2": C3.EXP2}
    builds = C3.load_build2()
    masks = C3.zones()
    dog_cache = {}
    clips = {c["stem"]: c for c in C3.clip_list()}
    for stem in ("MK-S-01", "MK-S-16c", "MK-S-17", "MK-S-16d", "MK-G-08"):
        rec = builds[stem]
        c = clips[stem]
        path = os.path.join(C3.EXP2, "clips", stem + ".mp4")
        res = T.measure(path, int(c["frames"]), C3.load_static(stem), masks, dog_cache, rec)
        print(stem, "authored", round(rec["worst_after"], 3), "decoded gate", round(res["gate"]["value"], 3),
              res["gate"]["zone"], res["gate"]["channel"], res["gate"]["end"],
              "wrap", round(res["wrap"]["value"], 3), res["wrap"]["zone"], res["wrap"]["channel"])
        print("  loop", rec.get("poseStart") == rec.get("poseEnd"))


if __name__ == "__main__":
    main()
