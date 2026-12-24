#!/usr/bin/env python3
"""Matte colour / alpha diagnostics (promoted from build/matte_color.py, stage 0).

Animal-aware and path-free: pass --image, --matte and optionally --animal/--phase
to compare against the animal's passport plate. No hard-coded Mikki paths.

Usage:
  python scripts/anchors/matte_color.py --animal mikki --image <gen.png> --matte <alpha.png> [--phase day]
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def abs_path(value):
    return value if os.path.isabs(value) else os.path.join(ROOT, value)


def rgb(path):
    return np.asarray(Image.open(abs_path(path)).convert("RGB"), dtype=np.float32)


def gray(path):
    return np.asarray(Image.open(abs_path(path)).convert("L"), dtype=np.float32) / 255.0


def plate_for(animal, phase):
    with open(os.path.join(ROOT, "animals", animal, "animal.json"), encoding="utf-8") as fh:
        passport = json.load(fh)
    rel = (passport.get("plates") or {}).get(phase)
    return rgb(rel) if rel else None


def stats(image, matte, plate=None):
    m = matte > 0.5
    px = image[m]
    if not len(px):
        return {"area": 0}
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    blue = (b > r + 18) & (b > g + 8)
    tan = (r > g + 14) & (g >= b - 3) & (r - b > 34) & (lum < 212)
    dark = lum < 80
    ys, xs = np.where(m)
    out = {
        "area": int(m.sum()),
        "mean_rgb": [round(float(v), 1) for v in px.mean(axis=0)],
        "mean_lum": round(float(lum.mean()), 1),
        "blue_pct": round(float(blue.mean() * 100), 1),
        "tan_pct": round(float(tan.mean() * 100), 1),
        "dark_pct": round(float(dark.mean() * 100), 1),
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "haze_px": int(((matte > 0.02) & (matte < 0.6)).sum()),
    }
    if plate is not None and plate.shape == image.shape:
        diff = np.abs(image - plate).mean(axis=2)
        out["plate_mad_inside"] = round(float(diff[m].mean()), 2)
        out["plate_mad_outside"] = round(float(diff[~m].mean()), 2) if (~m).any() else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--matte", required=True)
    ap.add_argument("--phase", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    image = rgb(args.image)
    matte = gray(args.matte)
    plate = plate_for(args.animal, args.phase) if args.phase else None
    res = stats(image, matte, plate)
    res.update({"animal": args.animal, "image": args.image, "matte": args.matte, "phase": args.phase})
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(abs_path(args.out)), exist_ok=True)
        with open(abs_path(args.out), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
