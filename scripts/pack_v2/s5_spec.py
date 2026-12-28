"""Stage 5 spec: pack v2.1 = pack v2 + accepted loops-20 takes.

Every value here is either read from out/loops-20/manifest_draft.json +
prompts/library/mikki/*.json, or is an explicit pose/phase decision written in
this file because the draft has no field for it (belly-up pose names, which
loops-20 take feeds which phase).
"""
import json
import os
import re
from functools import lru_cache

import paths as P

ROOT = str(P.REPO_ROOT)
LIB = P.repo_path(P.cfg()["paths"]["library_dir"])
RAW20 = P.repo_path(P.cfg()["paths"]["loops"]["raw_dir"])
DRAFT = P.repo_path("out/loops-20/manifest_draft.json")

# ------------------------------------------------------------------ takes
# take id -> (raw colour phase, extra phase copies)
# day   = build day + morning + evening (bedtime aliases evening), as v2 does
# night = night only; morning = morning only
DAY, NIGHT, MORNING = "day", "night", "morning"

# 36 accepted loops-20 takes (Pavel's verdicts, out/loops-20/review/verdicts.json)
TAKES = [
    # cushion, day
    ("MK-S-45", DAY), ("MK-S-45_fal", DAY), ("MK-S-46", DAY), ("MK-S-47", DAY),
    ("MK-S-48", DAY), ("MK-S-49", DAY), ("MK-S-50_fal", DAY), ("MK-S-50b", DAY),
    ("MK-S-50b_fal", DAY), ("MK-S-51_v2", DAY), ("MK-S-52", DAY), ("MK-S-53", DAY),
    ("MK-S-62", DAY), ("MK-S-62_3d", DAY), ("MK-S-63", DAY), ("MK-S-63_3f", DAY),
    # cushion, night
    ("MK-S-53__night", NIGHT), ("MK-S-59", NIGHT), ("MK-S-59_fal", NIGHT),
    # window
    ("MK-S-54", DAY),
    # rug (60 = frog sploot, 61 = sun spot; 61 is morning per manifest_draft)
    ("MK-S-60_v2", DAY), ("MK-S-60_v2_fal", DAY),
    ("MK-S-61_v2", MORNING), ("MK-S-61_v3draft", MORNING),
    # door lying
    ("MK-S-64_c1", DAY), ("MK-S-64_c3", DAY),
    # belly-up transitions and loops
    ("MK-S-65_t1", DAY), ("MK-S-65_t2", DAY),
    ("MK-S-66_t1", NIGHT), ("MK-S-66_t2", NIGHT),
    ("MK-S-57_t1", DAY), ("MK-S-57_t2", DAY), ("MK-S-57b_t1", DAY),
    ("MK-S-58_t1", NIGHT), ("MK-S-58_t2", NIGHT), ("MK-S-58b_t1", NIGHT),
]
# way back: reversed transitions, built from the same raw in one step
REVERSED = [
    ("MK-S-65_t1r", DAY, "MK-S-65_t1"),
    ("MK-S-65_t2r", DAY, "MK-S-65_t2"),
    ("MK-S-66_t1r", NIGHT, "MK-S-66_t1"),
    ("MK-S-66_t2r", NIGHT, "MK-S-66_t2"),
]
REV_SRC = {t: src for t, _, src in REVERSED}

# takes that are explicitly NOT added, and why (for the report)
EXCLUDED = [
    ("MK-S-51", "брак (Pavel): old take, replaced by 51_v2"),
    ("MK-S-60", "брак (Pavel): dog too small, replaced by 60_v2"),
    ("MK-S-64", "брак (Pavel): old door take, replaced by 64_c1/c3"),
    ("MK-S-57", "superseded by the accepted 57_t1/t2 loops (old take)"),
    ("MK-S-57_3f", "с оговоркой + superseded: not in the accepted list"),
    ("MK-S-58", "с оговоркой: old take, superseded by 58_t1/t2"),
    ("MK-S-58_3d", "с оговоркой: old take, not in the accepted list"),
    ("MK-S-61", "superseded by 61_v2 / 61_v3draft"),
    ("MK-S-61_3d", "с оговоркой: not in the accepted list"),
]

# ------------------------------------------------------------------- poses
ANCHOR_POSE = {
    "day_sitting": "sitting",
    "day_standing": "standing",
    "day_lying": "lying",
    "day_sleeping": "sleeping",
    "day_chin_on_paws": "day_chin_on_paws",
    "day_guard_toy": "day_guard_toy",
    "day_chew_toy": "day_chew_toy",
    "day_frog_sploot": "day_frog_sploot",
    "day_sun_spot": "day_sun_spot",
    "day_door_lying": "day_door_lying",
    "day_window_sill": "day_window_sill",
    "night_donut": "night_donut",
    "night_sleeping": "night_sleeping",
}

# The two transition takes end in different poses. 65_t2/66_t2 end where the
# 57/58 loops live; 65_t1/66_t1 end where the 57b/58b loops live.
POSE_OVERRIDE = {
    "MK-S-57_t1": ("day_belly_up", "day_belly_up"),
    "MK-S-57_t2": ("day_belly_up", "day_belly_up"),
    "MK-S-57b_t1": ("day_belly_up_b", "day_belly_up_b"),
    "MK-S-58_t1": ("night_belly_up", "night_belly_up"),
    "MK-S-58_t2": ("night_belly_up", "night_belly_up"),
    "MK-S-58b_t1": ("night_belly_up_b", "night_belly_up_b"),
    "MK-S-65_t1": ("lying", "day_belly_up_b"),
    "MK-S-65_t2": ("lying", "day_belly_up"),
    "MK-S-66_t1": ("lying", "night_belly_up_b"),
    "MK-S-66_t2": ("lying", "night_belly_up"),
    "MK-S-65_t1r": ("day_belly_up_b", "lying"),
    "MK-S-65_t2r": ("day_belly_up", "lying"),
    "MK-S-66_t1r": ("night_belly_up_b", "lying"),
    "MK-S-66_t2r": ("night_belly_up", "lying"),
}

# Takes of one anchor name that were made from different pictures: the dog has
# another size or head position, so one take must never follow the other while the
# phone is being looked at. The manifest gives the second picture its own pose; the
# app only joins clips of the same pose. Masks and rects keep the anchor name.
SECOND_PICTURE = {
    "MK-S-50b", "MK-S-50b_fal", "MK-S-61_v3draft", "MK-S-62_3d",
    "MK-S-63_3f", "MK-S-64_c3",
}


def manifest_poses(take):
    """(poseStart, poseEnd) as written to the pack manifest."""
    ps, pe = pose_of(take)
    if take in SECOND_PICTURE:
        return ps + "_b", pe + "_b"
    return ps, pe


# new poses that have no visible transition in or out -> hiddenOnly
HIDDEN = {
    "day_chin_on_paws", "day_guard_toy", "day_chew_toy", "day_frog_sploot",
    "day_sun_spot", "day_door_lying",
}
# window sill is an existing place pose; 54 links to it, so it is a place clip
# (hidden place cut), not hiddenOnly.
PLACE_POSES = {"day_window_sill"}

# belly-up pose canons (first frame of the accepted loop takes); used for the
# canon blend at the ends of full-frame transitions only.
BELLY_CANON = {
    "day_belly_up": "out/loops-20/anchors4e/MK-S-57_anchor.png",
    "day_belly_up_b": "out/loops-20/anchors4f/MK-S-57b_anchor.png",
    "night_belly_up": "out/loops-20/anchors4e/MK-S-58_anchor.png",
    "night_belly_up_b": "out/loops-20/anchors4f/MK-S-58b_anchor.png",
}

# stop-motion studio alignment for every loops-20 raw (calibrated on 45:
# pack frame -> raw frame = 1/0.97941 with offset -7.11,-13.27)
ALIGN = [1.02102, 0.0, -7.11, 0.0, 1.02102, -13.27]


@lru_cache(maxsize=1)
def load_library():
    lib = {}
    takes = {}
    for f in sorted(os.listdir(LIB)):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(LIB, f), encoding="utf8"))
        lib[d["id"]] = d
        for t in d.get("takes", []):
            b = os.path.splitext(os.path.basename(t.get("file") or ""))[0]
            if b:
                takes[b] = (d, t)
    return lib, takes


def raw_path(take):
    # takes with a repaired contour (raw_repair.py); the provider file stays as is
    fixed = P.cfg()["paths"]["loops"].get("raw_fixed") or {}
    if take in fixed:
        return P.repo_path(fixed[take])
    return os.path.join(RAW20, take + ".mp4")


def entry_meta(take):
    """Kind/family/place/lookAtViewer/energy for a take, from library + draft."""
    take = REV_SRC.get(take, take)
    lib, takes = load_library()
    if take not in takes:
        raise KeyError(take + " is not a library take")
    d, t = takes[take]
    kind = "transition" if d.get("type") == "transition" else "idle"
    fam = d.get("family")
    action = ""
    for v in d.get("versions", []):
        if int(v.get("v", -1)) == int(t.get("v", -1)):
            action = v.get("action", "")
    prompt = ""
    for v in d.get("versions", []):
        if int(v.get("v", -1)) == int(t.get("v", -1)):
            prompt = v.get("full_prompt", "")
    lv = bool(re.search(r"looking at the viewer|looks at the viewer|keeps looking at the viewer",
                        action + " " + prompt, re.I))
    if kind == "transition":
        lv = False
    return {"kind": kind, "family": fam, "lookAtViewer": lv, "entry_id": d["id"]}


def pose_of(take):
    override = POSE_OVERRIDE.get(take)
    if override:
        return override
    lib, takes = load_library()
    d, _ = takes[take]
    anchor = d.get("anchor")
    if anchor not in ANCHOR_POSE:
        raise KeyError(f"{take}: anchor {anchor!r} has no pose mapping")
    p = ANCHOR_POSE[anchor]
    return p, p


def is_reversed(take):
    return take.endswith("r") and take not in ("",)


def hidden_of(take, pose):
    return pose in HIDDEN


def place_of(take, pose):
    return pose in PLACE_POSES


def energy_of(take, pose):
    if pose in ("standing", "sitting"):
        return "active"
    if pose in ("sleeping", "night_sleeping", "night_donut", "day_chew_toy"):
        return "sleep"
    if pose.startswith("day_guard") or pose.startswith("day_chew"):
        return "active" if pose.startswith("day_guard") else "sleep"
    return "rest"
