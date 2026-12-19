"""Canon images used by the bookends (adapted from e4b_raw_v2/build_pack.py)."""
import os

import numpy as np
from PIL import Image

import paths as P
import e4b2_common as E

C = E.C
BASE_CFG = P.cfg()["paths"]["base"]
CANON = P.repo_path(BASE_CFG["canon_dir"])
POSE_MAP = {
    "standing": "day_standing", "sitting": "day_sitting", "lying": "day_lying",
    "sleeping": "day_sleeping", "empty": None, "day_rest": "day_lying",
    "day_window": "day_sitting", "day_sleep_side": "day_sleeping",
    "day_door": "day_standing", "day_door_wait": "day_standing",
    "day_bowls": "day_sitting", "day_bowls_eat": "day_sitting",
    "day_window_sill": "day_sitting", "day_standing_toy": "day_standing",
    "armchair": "day_sleeping", "night_rest": "night_lying",
    "night_lying": "night_lying", "night_sleeping": "night_sleeping",
    "night_sleep_side": "night_sleeping", "sleeping_night": "night_sleeping",
}


def canon_for(phase, pose):
    key = POSE_MAP.get(pose or "empty")
    if phase == "night" and key and key.startswith("day_"):
        key = key.replace("day_", "night_", 1)
    if key is None:
        return None
    p = os.path.join(CANON, key + ".png")
    if not os.path.exists(p):
        return None
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    if phase in ("morning", "evening"):
        img = img * C.phase_ratio(phase)
    return img


CUSHION_POSES = {"standing", "sitting", "lying", "sleeping",
                 "day_rest", "night_rest", "night_lying", "night_sleeping",
                 "sleeping_night"}
