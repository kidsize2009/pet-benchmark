#!/usr/bin/env python
"""Build the fixed 720x1280 colour-audit zones and an overlay for review.

Writes out/audit/colour/zones.json, zones_overlay.png and one mask PNG per zone.
Coordinates are in the shipped 720x1280 clip space (top-left origin).
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PACK = r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
OUT = os.path.join(ROOT, "out", "audit", "colour")
W, H = 720, 1280

ZONES = {
    # Walls: the two upper wall planes left and right of the room corner.
    "wall_left": {"kind": "rect", "rect": [0, 40, 360, 555], "priority": 8},
    "wall_right": {"kind": "rect", "rect": [360, 40, 720, 555], "priority": 8},
    # Window glass: the existing window mask rectangle used by the pack tools.
    "window": {"kind": "rect", "rect": [24, 575, 172, 952], "priority": 1},
    # Wooden door with the hanging leash on the right.
    "door": {"kind": "rect", "rect": [545, 600, 719, 1085], "priority": 2},
    # Armchair plus the plaid blanket above the cushion.
    "armchair_plaid": {"kind": "rect", "rect": [55, 735, 610, 1015], "priority": 3},
    # Striped cushion ring around the dog area (outer rect minus the dog bed).
    "cushion_ring": {
        "kind": "ring",
        "rect": [12, 1005, 548, 1248],
        "inner": [85, 1035, 405, 1228],
        "priority": 4,
    },
    # Blue-and-white striped rug in the middle-right floor.
    "rug": {"kind": "rect", "rect": [370, 990, 700, 1250], "priority": 5},
    # Remaining floor around the rug, cushion, door and armchair.
    "floor": {"kind": "rect", "rect": [0, 900, 720, 1280], "priority": 6},
}
COLORS = {
    "wall_left": (255, 64, 64),
    "wall_right": (255, 160, 64),
    "window": (64, 200, 255),
    "door": (255, 64, 200),
    "armchair_plaid": (255, 220, 64),
    "cushion_ring": (64, 255, 128),
    "rug": (160, 64, 255),
    "floor": (64, 64, 255),
}


def shape_mask(spec):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = spec["rect"]
    m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    if spec["kind"] == "ring":
        x0, y0, x1, y1 = spec["inner"]
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = False
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    plate = Image.open(os.path.join(PACK, "bg_day.png")).convert("RGB")
    assert plate.size == (W, H), plate.size

    # Assign each pixel to its highest-priority zone so the masks partition the
    # frame (apart from the ring hole and unassigned wall/floor edges).
    order = sorted(ZONES.items(), key=lambda kv: kv[1]["priority"])
    taken = np.zeros((H, W), bool)
    masks = {}
    for name, spec in order:
        m = shape_mask(spec and ZONES[name])
        masks[name] = m & ~taken
        taken |= masks[name]

    overlay = np.asarray(plate).copy()
    for name in ZONES:
        m = masks[name]
        color = np.array(COLORS[name], np.float32)
        overlay[m] = (overlay[m].astype(np.float32) * 0.45 + color * 0.55).astype(np.uint8)
    ov = Image.fromarray(overlay)
    draw = ImageDraw.Draw(ov, "RGBA")
    try:
        font = ImageFont.truetype("segoeui.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    for name, spec in ZONES.items():
        x0, y0, x1, y1 = spec["rect"]
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=COLORS[name] + (255,), width=3)
        if spec["kind"] == "ring":
            ix0, iy0, ix1, iy1 = spec["inner"]
            draw.rectangle([ix0, iy0, ix1 - 1, iy1 - 1], outline=(0, 0, 0, 220), width=2)
        label = f"{name}  {int(masks[name].sum())}px"
        tx, ty = min(max(4, x0 + 4), W - 260), min(max(4, y0 + 3), H - 34)
        draw.rectangle([tx - 2, ty - 2, tx + 245, ty + 28], fill=(0, 0, 0, 170))
        draw.text((tx, ty), label, fill=COLORS[name] + (255,), font=font)
    ov.save(os.path.join(OUT, "zones_overlay.png"))

    for name, m in masks.items():
        Image.fromarray((m * 255).astype(np.uint8), "L").save(
            os.path.join(OUT, f"zone_{name}.png")
        )

    data = {
        "canvas": [W, H],
        "source": os.path.join(PACK, "bg_day.png"),
        "note": "Static semantics only. Dog is excluded per frame at audit time.",
        "zones": {
            name: dict(spec, pixels=int(masks[name].sum()))
            for name, spec in ZONES.items()
        },
        "order_high_to_low_priority": [n for n, _ in order],
    }
    with open(os.path.join(OUT, "zones.json"), "w", encoding="utf8") as fh:
        json.dump(data, fh, indent=2)
    print(json.dumps({n: int(m.sum()) for n, m in masks.items()}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
