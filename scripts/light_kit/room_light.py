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
GLOW_CENTRE, GLOW_RADII = (700.0, 760.0), (430.0, 520.0)
# evening light map * (gain + add * glow)
DUSK = ([0.50, 0.53, 0.62], [0.46, 0.30, 0.06])
LAMP = ([0.68, 0.55, 0.42], [0.52, 0.42, 0.26])
LIFT = {"dusk": 14.0, "lamp": 16.0}
ROOMS = {
    "clear": {"gain": [1.0, 1.0, 1.0], "saturation": 1.0, "sun_attenuation": 0.0},
    "overcast": {"gain": [0.93, 0.95, 0.99], "saturation": 0.92, "sun_attenuation": 1.0},
    "rain": {"gain": [0.86, 0.90, 0.96], "saturation": 0.88, "sun_attenuation": 1.0},
    "thunder": {"gain": [0.72, 0.77, 0.86], "saturation": 0.82, "sun_attenuation": 1.0},
    "snow": {"gain": [0.95, 0.98, 1.03], "saturation": 0.90, "sun_attenuation": 1.0},
    "fog": {"gain": [0.93, 0.95, 0.98], "saturation": 0.86, "sun_attenuation": 1.0},
}


def glow(w: int, h: int) -> np.ndarray:
    xs = (np.arange(w, dtype=np.float32)[None] + 0.5) * C.W / w - 0.5
    ys = (np.arange(h, dtype=np.float32)[:, None] + 0.5) * C.H / h - 0.5
    d = ((xs - GLOW_CENTRE[0]) / GLOW_RADII[0]) ** 2 + ((ys - GLOW_CENTRE[1]) / GLOW_RADII[1]) ** 2
    t = np.clip(1.0 - d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def main() -> None:
    path = C.KIT_DIR / "light_kit.json"
    kit = json.loads(path.read_text(encoding="utf-8"))
    day = C.load_rgb(C.PACK / "bg_day.png")
    nosun = np.clip(np.rint(N.build(day)[0]), 0, 255)
    ratio = np.clip((nosun + 1.0) / (day.astype(np.float32) + 1.0), 0.0, 1.0)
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
    C.save_rgb(C.TEX_DIR / "moonmap.png", np.rint(night_ratio(day, nosun, ratio, night) * 255.0).astype(np.uint8))
    kit["moon_map"] = {**kit["sun_map"], "file": "textures/moonmap.png",
                       "formula": "the same for the NIGHT frame against night_plate; used at night in every weather except clear"}
    ev = kit["light_maps"]["evening"]
    enc = ev["encoding"]
    lm = np.asarray(enc["offset"], np.float32) + C.load_rgb(C.KIT_DIR / ev["file"]).astype(np.float32) / 255.0 * np.asarray(enc["scale"], np.float32)
    g = glow(lm.shape[1], lm.shape[0])[..., None]
    curve = np.asarray(kit["looks"]["evening"]["tone_curves"], np.float32)
    taper = (1.0 - np.arange(256, dtype=np.float32) / 255.0) ** 3
    for name, (gain, add) in (("dusk", DUSK), ("lamp", LAMP)):
        code, off, scale = encode(lm * (np.array(gain, np.float32) + np.array(add, np.float32) * g))
        C.save_rgb(C.TEX_DIR / f"lightmap_{name}.png", code)
        kit["light_maps"][name]["encoding"].update(offset=off, scale=scale)
        look = kit["looks"][name]
        look["tone_curves"] = [[round(float(v), 6) for v in r] for r in np.clip(curve + LIFT[name] * taper, 0, 255)]
        look["derivation"].update(gain_rgb=gain, add_rgb=add, tone_curve_lift=f"+{LIFT[name]:g} * (1 - v/255)^3 on evening LUT")
    for w, room in ROOMS.items():
        kit["weathers"][w]["room"] = room
        kit["weathers"][w]["room_evening"] = EVENING_ROOM if w != "clear" else None
        kit["weathers"][w]["room_lamp"] = LAMP_ROOM if w != "clear" else None
        kit["weathers"][w]["room_night"] = NIGHT_ROOM if w != "clear" else None
    kit["glass"].pop("dog_tracks", None)
    path.write_text(json.dumps(kit, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
