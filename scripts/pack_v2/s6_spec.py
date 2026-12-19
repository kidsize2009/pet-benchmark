"""Stage 6 spec: pack v2.2 = pack v2.1b + the accepted locomotion A1 takes.

Only the five takes Pavel accepted for the pack are registered here.  Every
value is either read from the library take (family, id, phase) or is an explicit
decision written in this file (poses, day copies, cooldown, mask source).
"""
import csv
import json
import os
import re
from functools import lru_cache

import paths as P

ROOT = str(P.REPO_ROOT)
LIB = P.repo_path(P.cfg()["paths"]["library_dir"])
RAW6 = P.repo_path(P.cfg()["paths"]["a1"]["raw_dir"])
METRICS6 = P.repo_path(P.cfg()["paths"]["a1"]["metrics_dir"])
SIT_CANON = P.repo_path("out/room-v2/bases/base_day_sitting_S18_c2.png")
PACK_21B = str(P.work_root() / "unused_pack")
PACK_22 = str(P.work_root() / "unused_pack")

# accepted A1 takes (Pavel, 16 Dec): (library id, take id)
TAKES = [
    ("MK-E-04", "MK-E-04_t2"),
    ("MK-E-05", "MK-E-05_t1"),
    ("MK-E-05", "MK-E-05_t2"),
    ("MK-E-06", "MK-E-06_t1"),
    ("MK-E-06", "MK-E-06_t2"),
]

# Day takes publish morning and evening copies, like every other active day
# episode.  Night/bedtime are deliberately NOT added: running at bedtime/night
# contradicts the calm night logic.
PHASES = [("", "day"), ("__morning", "morning"), ("__evening", "evening")]
PHASE_PLATE = {"morning": "bg_morning.png", "day": "bg_day.png",
               "evening": "bg_evening.png", "night": "bg_night.png"}

POSE = "sitting"
KIND = "episode"
ENERGY = "active"          # manifest has no "high"; active is the top value
COOLDOWN_MIN = int(P.cfg()["thresholds"]["a1"]["cooldown_min"])
WEIGHT = int(P.cfg()["thresholds"]["a1"]["weight"])

# mask margin around every per-frame A1 bbox.  The A1 bbox already contains the
# dog, its contact shadow and the motion smear; +12 covers the registration
# zoom and the frames between the 24 fps samples.
MASK_PAD = int(P.cfg()["thresholds"]["a1"]["mask_pad"])

FIELD_MS = {}


def take_raw(take):
    return os.path.join(RAW6, take + ".mp4")


@lru_cache(maxsize=1)
def library():
    lib = {}
    for f in sorted(os.listdir(LIB)):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(LIB, f), encoding="utf8"))
        lib[d["id"]] = d
    return lib


def entry_of(take):
    for eid, t in TAKES:
        if t == take:
            d = library()[eid]
            return d
    raise KeyError(take)


def family_of(take):
    return entry_of(take)["family"]


def entry_id(take):
    return entry_of(take)["id"]


def frames_from_metrics(take):
    """Frame count from the A1 per-frame CSV (ffprobe agrees)."""
    rows = list(csv.DictReader(open(os.path.join(METRICS6, take + "_frames.csv"),
                                    encoding="utf8")))
    if not rows:
        raise RuntimeError(take + ": no A1 metrics rows")
    return len(rows)


def boxes(take):
    rows = list(csv.DictReader(open(os.path.join(METRICS6, take + "_frames.csv"),
                                    encoding="utf8")))
    out = []
    for r in rows:
        x0 = max(0, int(r["bbox_x"]) - MASK_PAD)
        y0 = max(0, int(r["bbox_y"]) - MASK_PAD)
        x1 = min(720, int(r["bbox_x"]) + int(r["bbox_w"]) + MASK_PAD)
        y1 = min(1280, int(r["bbox_y"]) + int(r["bbox_h"]) + MASK_PAD)
        out.append((x0, y0, x1, y1))
    return out
