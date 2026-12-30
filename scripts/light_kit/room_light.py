"""Room light of the kit after the fit: full-size sun map, dusk, lamp, weather rooms."""
from __future__ import annotations

import json

import cv2
import numpy as np
from PIL import Image

from . import common as C
from . import room_nosun_math as N

# under clouds: a greyer evening, a night without the moon (multiplied with nothing else)
EVENING_ROOM = {"gain": [0.87, 0.85, 0.86], "saturation": 0.82, "sun_attenuation": 1.0}
NIGHT_ROOM = {"gain": [0.88, 0.90, 0.94], "saturation": 0.92, "sun_attenuation": 1.0}
LAMP_ROOM = {"gain": [1.0, 1.0, 1.0], "saturation": 1.0, "sun_attenuation": 1.0}
# A warm lamp on the right against a blue window on the left (owner's choice, 26 Dec 2026).
# light = ambient + lamp * lamp_pool + window * window_pool, on the day room without sun.
# Whites stay cream near the lamp and cool far from it; no orange over the whole room.
LAMP_POOL = ((690.0, 790.0), (430.0, 520.0))
WINDOW_POOL = ((95.0, 640.0), (190.0, 360.0))
NIGHT_LIGHT = {
    "dusk": {"ambient": [0.44, 0.475, 0.555], "lamp": [0.45, 0.355, 0.205], "window": [0.04, 0.09, 0.155],
             "saturation": 0.88, "lift": 12.0},
    "lamp": {"ambient": [0.335, 0.38, 0.45], "lamp": [0.715, 0.58, 0.375], "window": [0.02, 0.07, 0.13],
             "saturation": 0.86, "lift": 12.0},
}
LUMA = np.array([0.299, 0.587, 0.114])
CHAIR_ARM, CHAIR_SUN = (345, 845, 425, 955), 0.55       # box of the sunny arm; share of the sun that leaves it
ROOMS = {
    "clear": {"gain": [1.0, 1.0, 1.0], "saturation": 1.0, "sun_attenuation": 0.0},
    "overcast": {"gain": [0.93, 0.95, 0.99], "saturation": 0.92, "sun_attenuation": 1.0},
    "rain": {"gain": [0.86, 0.90, 0.96], "saturation": 0.88, "sun_attenuation": 1.0},
    "thunder": {"gain": [0.72, 0.77, 0.86], "saturation": 0.82, "sun_attenuation": 1.0},
    "snow": {"gain": [0.95, 0.98, 1.03], "saturation": 0.90, "sun_attenuation": 1.0},
    "fog": {"gain": [0.93, 0.95, 0.98], "saturation": 0.86, "sun_attenuation": 1.0},
}


def pool(w: int, h: int, centre, radii) -> np.ndarray:
    """Soft pool of light, exp(-d2), in canvas pixels."""
    xs = (np.arange(w)[None] + 0.5) * C.W / w - 0.5
    ys = (np.arange(h)[:, None] + 0.5) * C.H / h - 0.5
    return np.exp(-((xs - centre[0]) / radii[0]) ** 2 - ((ys - centre[1]) / radii[1]) ** 2)[..., None]


def night_light(name: str, w: int, h: int):
    """Light map, tone curve and colour matrix of dusk or lamp.

    Curve in 1/64 and matrix in 1/1024: their products are exact in 32-bit floats, so
    the phone and this renderer give the same pixels."""
    p = NIGHT_LIGHT[name]
    light = (np.array(p["ambient"]) + np.array(p["lamp"]) * pool(w, h, *LAMP_POOL)
             + np.array(p["window"]) * pool(w, h, *WINDOW_POOL)).astype(np.float32)
    v = np.arange(256) / 255.0
    curve = np.rint(np.clip(255.0 * v + p["lift"] * (1.0 - v) ** 3, 0, 255) * 64.0) / 64.0
    grey = np.rint((1.0 - p["saturation"]) * LUMA * 1024.0) / 1024.0
    matrix = np.eye(3) * (1.0 - grey.sum()) + np.tile(grey, (3, 1))
    return light, curve, matrix


def encode(arr: np.ndarray):
    lo, hi = arr.reshape(-1, 3).min(0), arr.reshape(-1, 3).max(0)
    scale = np.maximum(hi - lo, 1e-6)
    code = np.clip(np.rint((arr - lo) / scale * 255.0), 0, 255).astype(np.uint8)
    return code, [float(v) for v in lo], [float(v) for v in scale]


def night_ratio(day: np.ndarray, nosun: np.ndarray, ratio: np.ndarray, night: np.ndarray) -> np.ndarray:
    """Moonless / night: the moon patch lies exactly where the sun patch does.
    The shade colours of the rug at night follow from its shaded part (affine fit)."""
    rug = N.poly(N.RUG)
    lit = ratio.min(2) < 0.985
    shade = rug & ~cv2.dilate(lit.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    x = np.concatenate([cv2.GaussianBlur(day.astype(np.float32), (0, 0), 1)[shade], np.ones((int(shade.sum()), 1), np.float32)], 1)
    fit, *_ = np.linalg.lstsq(x, cv2.GaussianBlur(night.astype(np.float32), (0, 0), 1)[shade], rcond=None)
    est = np.concatenate([nosun.astype(np.float32), np.ones(day.shape[:2] + (1,), np.float32)], 2) @ fit
    r = np.where(rug[..., None], (est + 1.0) / (night.astype(np.float32) + 1.0), np.power(ratio, 0.8))
    r = np.where(lit[..., None], np.clip(r, 0.0, 1.0), 1.0)
    return r


def write_night_light(kit: dict, tex=None) -> None:
    """Dusk and lamp of the kit: light map files, curves and matrices."""
    for name, p in NIGHT_LIGHT.items():
        m = kit["light_maps"][name]
        light, curve, matrix = night_light(name, m["width"], m["height"])
        code, off, scale = encode(light)
        C.save_rgb((tex or C.TEX_DIR) / f"lightmap_{name}.png", code)
        m["encoding"].update(offset=off, scale=scale)
        look = kit["looks"][name]
        look["tone_curves"] = [[float(v) for v in curve]] * 3
        look["matrix"] = [[float(v) for v in row] for row in matrix]
        look["offset"] = [0.0, 0.0, 0.0]
        look["derivation"] = {
            "from": "day room without sun", "light_map": "ambient + lamp * lamp_pool + window * window_pool",
            "pool": "exp(-((x-cx)/rx)^2 - ((y-cy)/ry)^2)", "lamp_pool": LAMP_POOL, "window_pool": WINDOW_POOL,
            **p, "tone_curve": "v + lift * (1 - v/255)^3", "glas": look["derivation"]["glas"],
        }


def soft_chair(ratio: np.ndarray) -> np.ndarray:
    """The sunny side of the armchair's arm.  Taking all the sun off it left a flat pale
    patch with a hard outline (seen in the store video, 29 Dec 2026), while the seat and
    the back keep their light.  Only a part of the sun leaves it now, with a soft edge."""
    x0, y0, x1, y1 = CHAIR_ARM
    logs, where = np.log(np.clip(ratio, 0.05, 1.0)).astype(np.float32), np.zeros(ratio.shape[:2], np.float32)
    where[y0:y1, x0:x1] = 1.0
    where = cv2.GaussianBlur(where, (0, 0), 2.0)[..., None]
    soft = cv2.GaussianBlur(logs, (0, 0), 2.5) * CHAIR_SUN
    return np.exp(logs * (1.0 - where) + soft * where)


def main() -> None:
    path = C.KIT_DIR / "light_kit.json"
    kit = json.loads(path.read_text(encoding="utf-8"))
    day = C.load_rgb(C.PACK / "bg_day.png")
    nosun = np.clip(np.rint(N.build(day)[0]), 0, 255)
    ratio = np.clip((nosun + 1.0) / (day.astype(np.float32) + 1.0), 0.0, 1.0)
    full = ratio                                             # the moon map is made from the full removal
    ratio = soft_chair(np.rint(ratio * 255.0) / 255.0)
    C.save_rgb(C.TEX_DIR / "sunmap.png", np.rint(ratio * 255.0).astype(np.uint8))
    kit["sun_map"] = {
        "file": "textures/sunmap.png", "width": C.W, "height": C.H,
        "encoding": {"type": "uint8 RGB", "offset": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0],
                     "value": "offset[c] + (code/255)*scale[c]"},
        "formula": "ratio = room without direct sun / day (room_nosun_math.py); multiplies the DAY frame before the tone curves",
        "dog_weight": {"rule": "Y = luma + 1; t = clamp(log(Yday/Yplate) / min(log(Ynosun/Yplate), -0.02), 0, 1); "
                               "resid = max_channel(|day - plate * ratio^t|); w = smoothstep(lo, hi, mean 3x3 of resid); "
                               "out = day * ratio^(strength * (1-t) * (1 - dog_keep*w)); only where min(ratio) < area_max_ratio",
                       "area_max_ratio": 0.985,
                       "smoothstep": [14.0, 40.0], "dog_keep": 0.65},
    }
    night = C.load_rgb(C.PACK / "bg_night.png")
    C.save_rgb(C.TEX_DIR / "moonmap.png", np.rint(night_ratio(day, nosun, full, night) * 255.0).astype(np.uint8))
    kit["moon_map"] = {**kit["sun_map"], "file": "textures/moonmap.png",
                       "formula": "the same for the NIGHT frame against night_plate; used at night in every weather except clear"}
    write_night_light(kit)
    for w, room in ROOMS.items():
        kit["weathers"][w]["room"] = room
        kit["weathers"][w]["room_evening"] = EVENING_ROOM if w != "clear" else None
        kit["weathers"][w]["room_lamp"] = LAMP_ROOM if w != "clear" else None
        kit["weathers"][w]["room_night"] = NIGHT_ROOM if w != "clear" else None
    kit["glass"].pop("dog_tracks", None)
    path.write_text(json.dumps(kit, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
