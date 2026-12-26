"""Clean window frame for the weather: no old sky or grass left in it.

The day plate is soft. Next to every pane 1-4 pixels of the frame hold a share of
the painted sky or grass; under another weather they shine as a blue or
yellow-green hem. This recolours them with the frame's own colours and marks the
pale surfaces that the sky lights (the reveal and the lit edges of the bars), so
that a dark sky does not leave them glowing. Free, from the plate alone:

  textures/window_fix.png    RGB, code - 128 = clean frame - day_plate
  textures/window_light.png  gray, 0..255 = how much the sky lights the pixel

Also takes the old view's colour out of the window part of the light maps, and with
--pictures the painted bar edges out of the window pictures.

Run once on a freshly built kit:
  python -m light_kit.window_edge --kit <light dir> --write-json --pictures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BOX = (13, 373, 221, 905)       # both textures, plate pixels
BAND = 4.5                      # pixels around a pane that can hold the old view
LUMA = np.array([0.299, 0.587, 0.114])
KNEE, SPAN = 174.0, 0.26         # surfaces brighter than the wall; 0.26 = white reveal
# their brightness when the sky is darker than on the clear day
GAIN = {"clear": 1.0, "overcast": 0.90, "rain": 0.88, "thunder": 0.78, "snow": 1.0, "fog": 1.0}
LOOKS = ["day", "morning", "evening"]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def frame_palette(plate, trusted):
    """Frame colour for a brightness: brown wood .. cream highlight."""
    lum = plate @ LUMA
    sel = plate[trusted] / np.maximum(lum[trusted], 1)[:, None]
    l = lum[trusted]
    xs = np.arange(120, 256, 5)
    out = np.empty((len(xs), 3))
    for i, x in enumerate(xs):
        w = np.exp(-0.5 * ((l - x) / 6.0) ** 2) + 1e-9
        out[i] = (sel * w[:, None]).sum(0) / w.sum()
    return xs, out


def clean_frame(plate, alpha):
    lum = plate @ LUMA
    inside = alpha > 0
    dist = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
    band = (alpha < 0.999) & (dist <= BAND)
    warm = (plate[..., 0] - plate[..., 1]) / np.maximum(lum, 1)      # wood +0.25, cream +0.05, sky -0.13, grass -0.03
    zone = (dist <= 14) & ~inside
    sat = (plate[..., 0] - plate[..., 2]) / np.maximum(lum, 1)
    trusted = zone & (dist > 2.5) & (warm > 0.035) & (sat < 0.55)
    xs, pal = frame_palette(plate, trusted)
    # how much of the old view the pixel holds, smooth along the edge
    grass = smoothstep(0.02, 0.09, 0.55 * sat - warm) * (sat > 0.08)  # too yellow for wood or cream
    share = np.maximum(smoothstep(0.06, -0.06, warm), grass) * band
    # the armchair touches the lowest panes on the right: it keeps its own colours
    yy, xx = np.mgrid[0:plate.shape[0], 0:plate.shape[1]]
    last = np.where(inside.any(1), plate.shape[1] - 1 - np.argmax(inside[:, ::-1], 1), -1)[:, None]
    band &= ~((yy > 781) & (xx >= last - 1))
    share = np.maximum(share * band, band * alpha)
    share = np.maximum(share, cv2.GaussianBlur(share, (0, 0), 0.8) * band)
    # brightness of the clean wood beside it
    w = (trusted | (zone & (share < 0.15))).astype(np.float64)
    core = cv2.GaussianBlur(lum * w, (0, 0), 2.2) / np.maximum(cv2.GaussianBlur(w, (0, 0), 2.2), 1e-6)
    target = np.minimum(np.minimum(lum, core + 45), 218)
    l2 = lum + (target - lum) * share
    col = np.stack([np.interp(l2, xs, pal[:, c]) for c in range(3)], 2) * l2[..., None]
    k = smoothstep(0.0, 0.45, share)[..., None]
    return np.clip(plate + (col - plate) * k, 0, 255), share, band


def sky_light(clean, alpha):
    """How far a frame surface is brighter than the wall: 0 wood .. 1 white reveal.

    Continuous in brightness, so a dimmed highlight gets no outline of its own."""
    lum = clean @ LUMA
    sat = (clean[..., 0] - clean[..., 2]) / np.maximum(lum, 1)
    yy, xx = np.mgrid[0:clean.shape[0], 0:clean.shape[1]]
    pane = alpha > 0
    near = cv2.distanceTransform((~pane).astype(np.uint8), cv2.DIST_L2, 5)
    last = np.where(pane.any(1), clean.shape[1] - 1 - np.argmax(pane[:, ::-1], 1), -1)[:, None]
    zone = (yy >= 380) & (yy <= 781) & (xx >= 20) & (xx <= 214)
    zone |= (yy > 781) & (yy <= 900) & (near <= 9) & (xx <= last)
    zone = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 1.0)
    m = np.clip((lum - KNEE) / np.maximum(lum, 1) / SPAN, 0, 1) * smoothstep(0.42, 0.30, sat) * (alpha < 0.999)
    return cv2.GaussianBlur((m * zone).astype(np.float32), (0, 0), 0.5)


def clean_light_map(code, alpha):
    """The fitted light maps carry the colour of the old view into the frame (orange
    above, purple below).  Fill the window from the wall around it, without a seam."""
    h, w = code.shape[:2]
    pane = cv2.morphologyEx((alpha > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    pane = cv2.dilate(pane, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    hole = cv2.resize(pane, (w, h), interpolation=cv2.INTER_AREA) > 0
    out = code.astype(np.float64)
    out[hole] = out[cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0].mean(0)
    for _ in range(4000):                       # Laplace fill
        q = cv2.blur(out, (3, 3), borderType=cv2.BORDER_REPLICATE)
        out[hole] = q[hole]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def pane_rim(alpha, view_box, deep_px):
    """Distance from the pane edge and, for every pixel, the nearest pixel deep in the pane."""
    x0, y0, x1, y1 = view_box
    inside = (alpha[y0:y1, x0:x1] >= 0.98).astype(np.uint8)
    dist = cv2.distanceTransform(cv2.copyMakeBorder(inside, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[1:-1, 1:-1]
    deep = dist > deep_px
    _, lab = cv2.distanceTransformWithLabels((~deep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(deep)
    index = np.zeros((lab.max() + 1, 2), int)
    index[lab[ys, xs]] = np.c_[ys, xs]
    near = index[lab]
    return dist, near[..., 0], near[..., 1]


def refill(image, reference, dist, ny, nx, rim_px, tolerance, zone=None):
    """Replace the painted frame edge that stayed in a window picture."""
    smooth = cv2.GaussianBlur(reference.astype(np.float32), (0, 0), 1.2)[ny, nx]
    off = np.abs(reference.astype(np.float32) - smooth).max(2) > tolerance
    off &= dist <= rim_px
    if zone is not None:
        off &= zone
    off = (cv2.dilate(off.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (dist <= rim_px + 1)
    out = image.copy()
    out[off] = cv2.medianBlur(image, 5)[ny[off], nx[off]]
    return out, int(off.sum())


def clean_pictures(kit, meta, alpha):
    box = meta["glass"]["mask"]["box"]
    dist, ny, nx = pane_rim(alpha, box, 6)
    for name, v in meta["glass"]["views"].items():
        if name == "clear_day":
            continue
        path = kit / v["file"]
        img = cv2.imread(str(path))
        out, n = refill(img, img, dist, ny, nx, 5, 9)
        cv2.imwrite(str(path), out)
        print(name, "rim pixels", n)
    h, w = dist.shape
    yy, xx = np.mgrid[0:h, 0:w]
    spots = (yy <= 16) | ((xx >= 77) & (xx <= 125) & (yy >= 45) & (yy <= 92))     # under the arch, right diagonal
    for name in ("rain", "thunder", "snow"):
        a = meta["weathers"][name]["atlases"]["day"]
        path = kit / a["file"]
        atlas = cv2.imread(str(path))
        frames = [(i // a["columns"] * h, i % a["columns"] * w) for i in range(a["frames"])]
        mean = np.mean([atlas[y:y + h, x:x + w] for y, x in frames[::4]], 0)
        for y, x in frames:
            atlas[y:y + h, x:x + w], n = refill(atlas[y:y + h, x:x + w], mean, dist, ny, nx, 5, 10, spots)
        Image.fromarray(atlas[..., ::-1]).save(path, "WEBP", quality=88, method=6)
        print(name, "day rim pixels", n, "bytes", path.stat().st_size)


def run(kit, write_json: bool = True, pictures: bool = True):
    kit = Path(kit)
    tex = kit / "textures"
    plate = cv2.imread(str(tex / "day_plate.png"))[..., ::-1].astype(np.float64)
    alpha = cv2.imread(str(tex / "glass_mask.png"), 0) / 255.0
    clean, share, _ = clean_frame(plate, alpha)
    x0, y0, x1, y1 = BOX
    delta = np.rint(clean - plate)
    delta[alpha >= 0.999] = 0
    fix = np.clip(delta[y0:y1, x0:x1] + 128, 0, 255).astype(np.uint8)
    light = np.rint(sky_light(clean, alpha)[y0:y1, x0:x1] * 255).astype(np.uint8)
    cv2.imwrite(str(tex / "window_fix.png"), fix[..., ::-1])
    cv2.imwrite(str(tex / "window_light.png"), light)
    for f in (tex / "lightmap_morning.png", tex / "lightmap_evening.png"):      # dusk and lamp are drawn, not fitted
        code = cv2.imread(str(f))
        cv2.imwrite(str(f), clean_light_map(code, alpha))
        print(f.name, "changed", int((np.abs(cv2.imread(str(f)).astype(int) - code).max(2) > 0).sum()))
    if pictures:
        clean_pictures(kit, json.loads((kit / "light_kit.json").read_text(encoding="utf-8")), alpha)
    if write_json:
        p = kit / "light_kit.json"
        meta = json.loads(p.read_text(encoding="utf-8"))
        meta["window_edge"] = {
            "box": list(BOX), "fix": "textures/window_fix.png", "fix_zero": 128,
            "light": "textures/window_light.png", "light_looks": LOOKS, "matte_outside": [20, 50],
            "light_gain": GAIN,
        }
        meta["glass"]["dog_mask"]["use"] = "not used for the window: a clip without a track has no dog there"
        p.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("recoloured", int((np.abs(delta).max(2) > 2).sum()), "max", float(np.abs(delta).max()))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--write-json", action="store_true")
    ap.add_argument("--pictures", action="store_true", help="clean the edges of the window pictures too")
    a = ap.parse_args()
    run(a.kit, a.write_json, a.pictures)


if __name__ == "__main__":
    main()
