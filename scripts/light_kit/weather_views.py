"""Window views of every weather, day and night, as small looping atlases.

Paid material: the rain and snow loops, the overcast and fog rooms.  Everything
else (clouds, fog drift, thunder, all nights) is computed here from those.
Each atlas holds the glass box (157x512), 10 columns; the frame bars are filled
in, so a bright bar can never shine through the soft edge of the glass mask.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import common as C

X0, Y0, X1, Y1 = C.GLASS_BOX
BW, BH = X1 - X0, Y1 - Y0
ROOMS = C.REPO_ROOT / "out" / "light_kit" / "weather_rooms"
LOOPS = C.REPO_ROOT / "out" / "light_kit" / "weather_loops" / "atlas"
OUT = C.TEX_DIR / "weather"
COLS = 10
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
W_KEYS = ["overcast", "rain", "thunder", "snow", "fog"]
# which atlas a look uses and its gain
VIEW_RULE = {
    "day": {"atlas": "day", "gain": [1.0, 1.0, 1.0]},
    "morning": {"atlas": "day", "gain": [0.95, 0.93, 0.95]},
    "evening": {"atlas": "day", "gain": [0.84, 0.79, 0.80]},
    "dusk": {"atlas": "night", "gain": [1.45, 1.40, 1.35]},
    "lamp": {"atlas": "night", "gain": [1.0, 1.0, 1.0]},
    "night": {"atlas": "night", "gain": [0.92, 0.92, 0.95]},
}


def crop(im: np.ndarray) -> np.ndarray:
    return im[Y0:Y1, X0:X1]


def bars() -> np.ndarray:
    m = (crop(C.glass_mask_v2()) < 250).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def fill(im: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Fill the bars from both sides (row and column interpolation, then a blur)."""
    return cv2.inpaint(im, hole, 4, cv2.INPAINT_TELEA)


def read_atlas(path, frames: int) -> np.ndarray:
    a = C.load_rgb(path)
    return np.stack([a[(i // COLS) * BH:(i // COLS + 1) * BH, (i % COLS) * BW:(i % COLS + 1) * BW] for i in range(frames)])


def save_atlas(frames: np.ndarray, name: str, fps: int) -> dict:
    rows = (len(frames) + COLS - 1) // COLS
    a = np.zeros((rows * BH, COLS * BW, 3), np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, COLS)
        a[r * BH:(r + 1) * BH, c * BW:(c + 1) * BW] = f
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.webp"
    Image.fromarray(a).save(p, "WEBP", quality=82, method=4)
    return {"file": f"textures/weather/{name}.webp", "frames": len(frames), "fps": fps, "columns": COLS,
            "width": BW, "height": BH, "bytes": p.stat().st_size}


def ground_mask() -> np.ndarray:
    """Soft 0..1 mask of the hills (same horizon in every room)."""
    im = fill(crop(C.load_rgb(ROOMS / "overcast_A_composite.png")), bars()).astype(np.float32)
    g = (im[..., 1] - im[..., 2] > 24).astype(np.uint8)
    g[:200] = 0
    g[280:] = 1
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    top = np.array([np.argmax(g[:, x]) for x in range(BW)], np.float32)
    top = np.polyval(np.polyfit(np.arange(BW), top, 4), np.arange(BW))
    return np.clip(np.arange(BH)[:, None] - top[None] + 0.5, 0, 1).astype(np.float32)[..., None]


def u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def drift(tex: np.ndarray, n: int, speed: float, w: int, h: int) -> np.ndarray:
    """Endless drift of a still texture: two copies half a loop apart, cross-faded."""
    out = []
    span = speed * n
    for i in range(n):
        acc = 0.0
        for k in (0.0, 0.5):
            ph = (i / n + k) % 1.0
            off = 6 + (k * 2) * (tex.shape[1] - w - span - 12) + ph * span
            m = np.array([[1, 0, off], [0, 1, 0]], np.float32)
            wgt = 0.5 - 0.5 * np.cos(2 * np.pi * ph)
            acc = acc + wgt * cv2.warpAffine(tex, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        out.append(acc)
    return np.stack(out)


def overcast_day() -> np.ndarray:
    n = 120
    raw = cv2.resize(C.load_rgb(ROOMS / "raw" / "overcast_A.png"), (C.W, C.H), interpolation=cv2.INTER_AREA).astype(np.float32)
    clouds = raw[20:20 + 330, 0:C.W]                       # the model painted clouds on the ceiling: a wide cloud texture
    clouds = clouds.mean() + (clouds - clouds.mean()) * 2.0
    clouds = np.concatenate([clouds, clouds[::-1][:BH - 330]], 0) + np.array([172, 176, 184], np.float32) - clouds.mean((0, 1))
    clouds += (np.linspace(16, -12, BH)[:, None, None]).astype(np.float32) * (np.arange(BH)[:, None, None] < 330)
    sky = drift(clouds, n, 0.42, BW, BH)
    land = fill(crop(C.load_rgb(ROOMS / "overcast_A_composite.png")), bars()).astype(np.float32)
    y = (land @ LUMA)[..., None]
    land = (y + (land - y) * 0.72) * np.array([0.82, 0.85, 0.86], np.float32)
    g = ground_mask()
    return u8(sky * (1 - g) + land * g)


def noise(w: int, h: int, sx: int, sy: int, seed: int) -> np.ndarray:
    """Smooth 0..1 noise that tiles in x."""
    r = np.random.default_rng(seed).random((h // sy + 3, w // sx)).astype(np.float32)
    r = np.concatenate([r, r[:, :3]], 1)
    big = cv2.resize(r, ((r.shape[1]) * sx, r.shape[0] * sy), interpolation=cv2.INTER_CUBIC)
    big = big[:h, sx:sx + w]
    return big


def fog_day() -> np.ndarray:
    n = 120
    base = fill(crop(C.load_rgb(ROOMS / "fog_A_composite.png")), bars()).astype(np.float32)
    y = (base @ LUMA)[..., None]
    base = (y + (base - y) * 0.8) * np.array([0.93, 0.94, 0.95], np.float32)
    per = 480
    f1, f2 = noise(per, BH, 60, 32, 3), noise(per, BH, 96, 48, 7)
    out = []
    ys = np.arange(BH, dtype=np.float32)[:, None]
    band = np.clip((ys - 150) / 120, 0, 1) * np.clip((BH + 60 - ys) / 260, 0.25, 1)
    for i in range(n):
        def at(f, turns):
            s = i / n * per * turns
            k = int(np.floor(s))
            t = s - k
            return (np.roll(f, -k, 1) * (1 - t) + np.roll(f, -k - 1, 1) * t)[:, :BW]
        m = np.clip((0.55 * at(f1, 1) + 0.45 * at(f2, -1) - 0.36) / 0.34, 0, 1)
        a = (m * m * (3 - 2 * m) * band * 0.55)[..., None]
        out.append(u8(base * (1 - a) + np.array([226, 229, 228], np.float32) * a))
    return np.stack(out)


def split(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slow scene and what falls in front of it."""
    f = frames.astype(np.float32)
    n = len(f)
    slow = np.stack([np.median(f[[(i + d) % n for d in range(-14, 15, 4)]], 0) for i in range(n)])
    slow = np.stack([cv2.GaussianBlur(s, (0, 0), 1.0) for s in slow])
    return slow, f - slow


def night(frames: np.ndarray, sky_rgb, sky_gain: float, land_rgb, land_gain: float, fall: float, flakes: bool) -> np.ndarray:
    slow, front = split(frames)
    g = ground_mask()
    y = slow @ LUMA
    sky_mean = float((y * (1 - g[..., 0])).sum() / ((1 - g[..., 0]).sum() * len(y)))
    land_mean = float((y * g[..., 0]).sum() / (g[..., 0].sum() * len(y)))
    sky = np.array(sky_rgb, np.float32) + (y - sky_mean)[..., None] * sky_gain * np.array([0.85, 0.95, 1.25], np.float32)
    land = np.array(land_rgb, np.float32) * (1 + (y - land_mean)[..., None] / land_mean * land_gain)
    base = sky * (1 - g) + land * g
    s = front @ LUMA
    s = np.where(s > 0, s, s * 0.35)
    if flakes:
        s = np.maximum(s, 0) * 1.25
    return u8(base + s[..., None] * fall * np.array([0.86, 0.95, 1.12], np.float32))


def thunder(rain: np.ndarray) -> np.ndarray:
    slow, front = split(rain)
    g = ground_mask()
    y = (slow @ LUMA)[..., None]
    sky = y * np.array([0.40, 0.46, 0.58], np.float32) + (y - y.mean()) * 0.15
    land = (y + (slow - y) * 0.75) * np.array([0.58, 0.68, 0.74], np.float32)
    return u8(sky * (1 - g) + land * g + front * 0.85)


def main() -> dict:
    hole = bars()
    rain = np.stack([fill(f, hole) for f in read_atlas(LOOPS / "rain_24fps.webp", 120)])
    snow = np.stack([fill(f, hole) for f in read_atlas(LOOPS / "snow_crossblend6_24fps.webp", 114)])
    day = {"overcast": (overcast_day(), 12), "rain": (rain, 24), "thunder": (thunder(rain), 24), "snow": (snow, 24), "fog": (fog_day(), 12)}
    dark = {
        "overcast": night(day["overcast"][0], (34, 41, 68), 0.45, (11, 37, 49), 0.9, 0.0, False),
        "rain": night(rain, (33, 40, 66), 0.38, (13, 38, 50), 0.8, 0.85, False),
        "thunder": night(day["thunder"][0], (24, 30, 54), 0.42, (10, 30, 43), 0.8, 0.9, False),
        "snow": night(snow, (34, 44, 78), 0.35, (74, 92, 138), 1.2, 0.75, True),
        "fog": night(day["fog"][0], (52, 60, 80), 0.45, (44, 58, 74), 0.9, 0.0, False),
    }
    kit_path = C.KIT_DIR / "light_kit.json"
    kit = json.loads(kit_path.read_text(encoding="utf-8"))
    for w in W_KEYS:
        fr, fps = day[w]
        kit["weathers"][w]["atlases"] = {"day": save_atlas(fr, f"{w}_day", fps), "night": save_atlas(dark[w], f"{w}_night", fps)}
        for k in ("views", "view_rule", "motion"):
            kit["weathers"][w].pop(k, None)
        print(w, {k: v["bytes"] for k, v in kit["weathers"][w]["atlases"].items()})
    kit["weathers"]["thunder"]["flash"] = {
        "min_interval_s": 18.0, "max_interval_s": 45.0, "view_gain": 0.9, "view_add": [46, 50, 60], "room_gain": 0.10,
        "envelope_s": [[0.0, 0.0], [0.10, 0.75], [0.24, 0.35], [0.36, 1.0], [0.95, 0.0]],
        "note": "one soft double glow, no hard strobe; off when the system asks to reduce motion",
    }
    kit["weather_view_rule"] = VIEW_RULE
    kit.pop("view_composition", None)
    kit_path.write_text(json.dumps(kit, ensure_ascii=False, indent=1), encoding="utf-8")
    return kit


if __name__ == "__main__":
    main()
