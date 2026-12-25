#!/usr/bin/env python3
"""Animal-aware anchor tools: matte, clean, scale, seat, composite, check, size-sheet, edges-sheet.

All animal specifics (plates, frame size, cushion contact points, canon, room
nouns) come from animals/<id>/animal.json. No absolute repo paths, no hard-coded
Mikki plate. Promoted from build/anchor3d.py, build/rematte.py, build/matte_fal.mjs
and build/matte_color.py (originals kept untouched).

Commands:
  matte       check a cached BiRefNet alpha; optionally call paid matte_fal.mjs (needs --cap)
  clean       clamp alpha, drop low-alpha haze, decontaminate edge colours -> RGBA fg
  scale       premultiplied Lanczos rescale around the passport contact point
  seat        shift the RGBA fg so its bottom contact sits on the passport contact point
  composite   out = plate*(1-a) + fg*a on the passport plate, outside = exact plate
  check       numeric checks: outside max, area/bbox, frame edge, light fringe, haze
  size-sheet  same-window 1:1 sheet anchor vs place canon, labels drawn with PIL+Arial
  edges-sheet 3x Lanczos crops centred on the outline (top/left/right/bottom contact)

Usage examples:
  python scripts/anchors/anchor_tools.py clean --animal mikki --src gen.png --matte alpha.png --out-dir build/x --tag MK-S-61
  python scripts/anchors/anchor_tools.py scale --animal mikki --fg build/x/MK-S-61_fg.png --factor 0.95 --place cushion --out-dir build/x --tag MK-S-61
  python scripts/anchors/anchor_tools.py seat --animal mikki --fg build/x/MK-S-61_scaled_fg.png --place cushion --out-dir build/x --tag MK-S-61
  python scripts/anchors/anchor_tools.py composite --animal mikki --fg build/x/MK-S-61_seated_fg.png --phase day --out-dir build/x --tag MK-S-61
  python scripts/anchors/anchor_tools.py check --animal mikki --image build/x/MK-S-61_anchor.png --phase day --mask build/x/MK-S-61_fg.png
  python scripts/anchors/anchor_tools.py size-sheet --animal mikki --items items.json --out build/x/size_sheet.jpg
  python scripts/anchors/anchor_tools.py edges-sheet --animal mikki --items items.json --out build/x/edges_sheet.jpg
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import rematte as R  # noqa: E402


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required. Install it with: python -m pip install opencv-python-headless") from exc


def abs_path(value):
    return value if os.path.isabs(value) else os.path.join(ROOT, value)


def rel_path(value):
    try:
        return os.path.relpath(value, ROOT).replace("\\", "/")
    except ValueError:
        return value


def passport(animal):
    with open(os.path.join(ROOT, "animals", animal, "animal.json"), encoding="utf-8") as fh:
        return json.load(fh)


def frame_size(pp):
    fr = pp.get("frame") or {}
    return int(fr.get("width", 720)), int(fr.get("height", 1280))


def plate_for(pp, phase, override=None):
    if override:
        return np.asarray(Image.open(abs_path(override)).convert("RGB"), dtype=np.float32)
    rel = (pp.get("plates") or {}).get(phase)
    if not rel:
        raise RuntimeError(f"no plate for phase {phase!r} in passport {pp.get('id')}")
    return np.asarray(Image.open(abs_path(rel)).convert("RGB"), dtype=np.float32)


def contact_for(pp, place, override=None):
    if override:
        parts = [float(x) for x in override.split(",")]
        return [parts[0], parts[1]]
    place_rec = (pp.get("places") or {}).get(place)
    if not place_rec or not place_rec.get("contactPoint"):
        raise RuntimeError(f"place {place!r} has no contactPoint in passport {pp.get('id')}")
    return place_rec["contactPoint"]


def load_rgba(path):
    return np.asarray(Image.open(abs_path(path)).convert("RGBA"), dtype=np.float32)


def save_rgba(arr, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8), "RGBA").save(path)


def save_rgb(arr, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8), "RGB").save(path)


def write_meta(out_dir, tag, meta, suffix):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}{suffix}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return path


def dilate(mask, n):
    m = mask.astype(bool)
    for _ in range(n):
        p = np.pad(m, 1, constant_values=False)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def bbox_of(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return {"minx": int(xs.min()), "miny": int(ys.min()), "maxx": int(xs.max()), "maxy": int(ys.max()),
            "w": int(xs.max() - xs.min() + 1), "h": int(ys.max() - ys.min() + 1), "area": int(mask.sum())}


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


# ---------------- matte ----------------
def cmd_matte(a):
    pp = passport(a.animal)
    out_dir = abs_path(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"animal": a.animal, "src": a.src, "matte": a.matte, "paid_call": False}
    if not a.matte and a.call_fal:
        if a.cap is None or a.cap <= 0:
            raise RuntimeError("paid matting requires --cap <usd>")
        cmd = [
            "node", os.path.join(HERE, "matte_fal.mjs"), "--animal", a.animal,
            "--tag", a.tag, "--src", a.src, "--out-dir", a.out_dir,
            "--cap", str(a.cap),
        ]
        if a.costs:
            cmd += ["--costs", a.costs]
        subprocess.run(cmd, check=True, cwd=ROOT)
        meta["paid_call"] = True
        meta["matte"] = os.path.join(a.out_dir, f"{a.tag}_alpha_raw.png")
    if not a.matte:
        raise RuntimeError("no cached matte given (--matte <alpha.png>); paid matte needs --call-fal --cap")
    m = Image.open(abs_path(a.matte)).convert("L")
    meta["size"] = list(m.size)
    meta["alpha_gt0"] = int((np.asarray(m) > 0).sum())
    meta["alpha_gt128"] = int((np.asarray(m) > 128).sum())
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- clean ----------------
def cmd_clean(a):
    pp = passport(a.animal)
    src = np.asarray(Image.open(abs_path(a.src)).convert("RGB"), dtype=np.float32)
    matte = np.asarray(Image.open(abs_path(a.matte)).convert("L"), dtype=np.float32) / 255.0
    if matte.shape != src.shape[:2]:
        matte = np.asarray(Image.fromarray((matte * 255).astype(np.uint8)).resize((src.shape[1], src.shape[0])), dtype=np.float32) / 255.0
    alpha = matte.copy()
    if a.silhouette:
        sil = np.asarray(Image.open(abs_path(a.silhouette)).convert("L")) > 0
        alpha = np.where(dilate(sil, a.clamp_dilate), alpha, 0.0)
    core = alpha > 0.9
    far = ~dilate(core, a.haze_dist)
    alpha[(alpha < a.haze_cut) & far] = 0.0
    # decontaminate edge colours from the solid interior
    interior = alpha > 0.85
    region = alpha > 0.02
    filled, _ = R.fill_nearest(src, interior, region, 5)
    rgb = src.copy()
    edge = region & ~interior
    rgb[edge] = filled[edge]
    rgba = np.dstack([rgb, alpha * 255.0]).astype(np.float32)
    tag = a.tag
    out_dir = abs_path(a.out_dir)
    out_file = os.path.join(out_dir, f"{tag}_fg.png")
    save_rgba(rgba, out_file)
    meta = {
        "animal": a.animal, "tag": tag, "src": a.src, "matte": a.matte,
        "alpha_area": int((alpha > 0.5).sum()), "alpha_soft_area": int((alpha > 0).sum()),
        "haze_removed_px": int(((matte > 0.02) & (matte < a.haze_cut) & far).sum()),
        "bbox": bbox_of(alpha > 0.5), "out": rel_path(out_file),
        "params": {"clamp_dilate": a.clamp_dilate, "haze_cut": a.haze_cut, "haze_dist": a.haze_dist},
    }
    write_meta(out_dir, tag, meta, "_clean")
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- scale ----------------
def cmd_scale(a):
    pp = passport(a.animal)
    W, H = frame_size(pp)
    rgba = load_rgba(a.fg)
    contact = contact_for(pp, a.place, a.contact)
    if a.factor is not None:
        factor = float(a.factor)
    else:
        if a.source_head is None or a.target_head is None or a.source_head <= 0:
            raise RuntimeError("give --factor or --source-head and --target-head")
        factor = float(a.target_head) / float(a.source_head)
        tol = None
        place_canon = (pp.get("headWidthCanon") or {}).get(a.place) or {}
        if place_canon.get("px"):
            tol = float(place_canon.get("tolerancePct", 5)) / 100.0
            if tol and abs(factor - 1.0) > tol * 3:
                pass
    alpha = rgba[..., 3] / 255.0
    mask = alpha > 0.0
    box = bbox_of(mask)
    if not box:
        raise RuntimeError("empty foreground")
    pad = 6
    left = max(0, box["minx"] - pad); top = max(0, box["miny"] - pad)
    right = min(W, box["maxx"] + pad + 1); bottom = min(H, box["maxy"] + pad + 1)
    cw, ch = right - left, bottom - top
    premul = np.zeros((ch, cw, 4), np.float32)
    premul[..., :3] = rgba[top:bottom, left:right, :3] * alpha[top:bottom, left:right, None]
    premul[..., 3] = rgba[top:bottom, left:right, 3]
    nw = max(1, int(round(cw * factor))); nh = max(1, int(round(ch * factor)))
    cv2 = _cv2()
    scaled = cv2.resize(premul, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    scaled[..., 3] = np.clip(scaled[..., 3], 0, 255)
    a_scaled = scaled[..., 3] / 255.0
    rgb_scaled = np.zeros_like(scaled[..., :3])
    nz = a_scaled > 1e-6
    rgb_scaled[nz] = np.clip(scaled[..., :3][nz] / a_scaled[nz][:, None], 0, 255)
    cx, cy = contact
    px = int(round(cx - (cx - left) * factor))
    py = int(round(cy - (cy - top) * factor))
    canvas = np.zeros((H, W, 4), np.float32)
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(W, px + nw), min(H, py + nh)
    sx0, sy0 = x0 - px, y0 - py
    w, h = x1 - x0, y1 - y0
    if w > 0 and h > 0:
        canvas[y0:y1, x0:x1, :3] = rgb_scaled[sy0:sy0 + h, sx0:sx0 + w]
        canvas[y0:y1, x0:x1, 3] = a_scaled[sy0:sy0 + h, sx0:sx0 + w] * 255.0
    tag = a.tag
    out_dir = abs_path(a.out_dir)
    out_file = os.path.join(out_dir, f"{tag}_scaled_fg.png")
    save_rgba(canvas, out_file)
    meta = {
        "animal": a.animal, "tag": tag, "fg": a.fg, "factor": round(factor, 6),
        "place": a.place, "contact": [cx, cy], "placed": {"px": px, "py": py, "nw": nw, "nh": nh},
        "bbox_before": box, "bbox_after": bbox_of(canvas[..., 3] > 127),
        "out": rel_path(out_file), "method": "premultiplied Lanczos around the passport contact point",
    }
    write_meta(out_dir, tag, meta, "_scale")
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- seat ----------------
def cmd_seat(a):
    pp = passport(a.animal)
    W, H = frame_size(pp)
    rgba = load_rgba(a.fg)
    mask = (rgba[..., 3] / 255.0) > 0.5
    box = bbox_of(mask)
    if not box:
        raise RuntimeError("empty foreground")
    cur = [(box["minx"] + box["maxx"]) / 2.0, box["maxy"]]
    target = contact_for(pp, a.place, a.to)
    dx = int(round(target[0] - cur[0])); dy = int(round(target[1] - cur[1]))
    out = np.zeros_like(rgba)
    sx0, sy0 = max(0, -dx), max(0, -dy)
    sx1, sy1 = min(W, W - dx), min(H, H - dy)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = rgba[sy0:sy1, sx0:sx1]
    tag = a.tag
    out_dir = abs_path(a.out_dir)
    out_file = os.path.join(out_dir, f"{tag}_seated_fg.png")
    save_rgba(out, out_file)
    meta = {
        "animal": a.animal, "tag": tag, "fg": a.fg, "place": a.place,
        "current_contact": [round(cur[0], 1), round(cur[1], 1)], "target_contact": target,
        "shift": [dx, dy], "bbox_after": bbox_of(out[..., 3] > 127), "out": rel_path(out_file),
    }
    write_meta(out_dir, tag, meta, "_seat")
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- composite ----------------
def cmd_composite(a):
    pp = passport(a.animal)
    plate = plate_for(pp, a.phase, a.plate)
    rgba = load_rgba(a.fg)
    if rgba.shape[:2] != plate.shape[:2]:
        raise RuntimeError(f"fg {rgba.shape[:2]} != plate {plate.shape[:2]}")
    alpha = rgba[..., 3:4] / 255.0
    out = plate * (1 - alpha) + rgba[..., :3] * alpha
    outside = rgba[..., 3] <= 0
    out[outside] = plate[outside]
    tag = a.tag
    out_dir = abs_path(a.out_dir)
    out_file = os.path.join(out_dir, f"{tag}_anchor.png")
    save_rgb(out, out_file)
    outside_max = float(np.abs(out[outside] - plate[outside]).max()) if outside.any() else 0.0
    meta = {
        "animal": a.animal, "tag": tag, "phase": a.phase, "fg": a.fg,
        "plate": rel_path(abs_path((pp.get("plates") or {}).get(a.phase))) if not a.plate else a.plate,
        "out": rel_path(out_file), "outside_max": outside_max,
        "area": int((rgba[..., 3] > 127).sum()), "bbox": bbox_of(rgba[..., 3] > 127),
        "method": "out = plate*(1-a) + fg*a; outside the alpha is exact plate",
    }
    write_meta(out_dir, tag, meta, "_composite")
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- check ----------------
def cmd_check(a):
    pp = passport(a.animal)
    plate = plate_for(pp, a.phase, a.plate)
    img = np.asarray(Image.open(abs_path(a.image)).convert("RGB"), dtype=np.float32)
    if img.shape != plate.shape:
        raise RuntimeError(f"image {img.shape} != plate {plate.shape}")
    if a.mask:
        m = np.asarray(Image.open(abs_path(a.mask)).convert("RGBA"))
        if m.shape[2] == 4:
            mask = m[..., 3] > 0
            alpha = m[..., 3].astype(np.float32) / 255.0
        else:
            mask = m[..., 0] > 0 if m.ndim == 3 else m > 0
            alpha = mask.astype(np.float32)
    else:
        diff = np.abs(img - plate).mean(axis=2)
        mask = diff > 1.0
        alpha = mask.astype(np.float32)
    outside = ~mask
    ring = dilate(mask, 1) & ~mask
    out_l = lum(img); pl_l = lum(plate)
    light_fringe = int((out_l[ring] > np.maximum(pl_l[ring] + 10, 0)).sum()) if ring.any() else 0
    first_col = int(mask[:, 0].sum()); last_col = int(mask[:, -1].sum())
    first_row = int(mask[0, :].sum()); last_row = int(mask[-1, :].sum())
    meta = {
        "animal": a.animal, "image": a.image, "phase": a.phase,
        "outside_max": float(np.abs(img[outside] - plate[outside]).max()) if outside.any() else 0.0,
        "mask_area": int(mask.sum()), "bbox": bbox_of(mask),
        "frame_edge_px": {"left": first_col, "right": last_col, "top": first_row, "bottom": last_row},
        "light_fringe_px": light_fringe,
        "ring_mean_luma": round(float(out_l[ring].mean()), 2) if ring.any() else None,
        "ring_plate_luma": round(float(pl_l[ring].mean()), 2) if ring.any() else None,
        "alpha_haze_px": int(((alpha > 0.02) & (alpha < 0.6)).sum()),
        "note": "size is always measured in pack-plate coordinates; head-width canon comes from the passport",
    }
    if a.out:
        p = abs_path(a.out)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# ---------------- sheets ----------------
def _font(size=18):
    win = os.environ.get("WINDIR", r"C:\Windows")
    path = os.path.join(win, "Fonts", "arial.ttf")
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _text_width(draw, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0])


def _wrap_lines(draw, text, max_width, font):
    words = str(text).split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if not cur or _text_width(draw, cand, font) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _fit_label(draw, text, max_width, size=16, min_size=8):
    """Return (lines, font) that fit max_width without overlapping neighbours."""
    fsize = int(size)
    while True:
        font = _font(fsize)
        lines = _wrap_lines(draw, text, max_width, font)
        if all(_text_width(draw, l, font) <= max_width for l in lines):
            return lines, font
        if fsize <= min_size:
            # last resort: hard trim each line to the width
            out = []
            for l in lines:
                while l and _text_width(draw, l, font) > max_width:
                    l = l[:-1]
                out.append(l)
            return out, font
        fsize -= 1


def _draw_fitted(draw, x, y, text, max_width, size=16, fill=(10, 10, 10),
                 min_size=8, line_gap=2):
    lines, font = _fit_label(draw, text, max_width, size, min_size)
    lh = max(1, font.size if hasattr(font, "size") else size) + line_gap
    for i, line in enumerate(lines):
        draw.text((x, y + i * lh), line, fill=fill, font=font)
    return y + len(lines) * lh


def _load_rgb(path):
    return Image.open(abs_path(path)).convert("RGB")


def _load_mask(path):
    im = Image.open(abs_path(path))
    if im.mode == "RGBA":
        return np.asarray(im)[..., 3] > 127
    arr = np.asarray(im.convert("L"))
    return arr > 127


def _diff_mask(img_path, pp, phase):
    """Animal mask in pack-plate coordinates (strong threshold + clean-up).

    Small room differences between an anchor and the current plate (window
    view, plant, floor shading) must not count as the animal: require a strong
    per-channel difference, remove thin noise, keep the component at the place's
    contact point, and refuse a mask whose box covers more than 40 % of the
    frame or that does not touch its place.
    """
    img = np.asarray(_load_rgb(img_path), dtype=np.float32)
    plate = plate_for(pp, phase)
    if img.shape != plate.shape:
        raise RuntimeError(f"anchor {img_path} size {img.shape[:2]} != plate {plate.shape[:2]}")
    diff = np.abs(img - plate)
    dmax = diff.max(axis=2)
    dsum = diff.sum(axis=2)
    # Stronger than the old sum>60 test: a real animal differs strongly in at
    # least one channel, while room/plate jitter stays low.
    strong = (dmax >= 42.0) & (dsum >= 95.0)
    # 3x3 opening removes thin lines and single-pixel noise, then a closing
    # fills small dark holes inside the animal.
    cv2 = _cv2()
    k3 = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    return m.astype(bool)


def _clean_animal_mask(mask, label, min_area=300, place=None, contact=None):
    """Keep the component at the place contact point, fill small holes."""
    cv2 = _cv2()
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        raise RuntimeError(f"{label}: no animal pixels after clean-up")
    cands = [i for i in range(1, n)
             if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]
    if not cands:
        cands = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    if contact is not None:
        cxy = (float(contact[0]), float(contact[1]))
        best = min(cands, key=lambda i: _point_distance_to_mask(lab == i, cxy))
        d = _point_distance_to_mask(lab == best, cxy)
        if d > 12.0:
            raise RuntimeError(
                f"{label}: animal mask does not touch its place {place!r} "
                f"(contact {contact}, nearest animal pixel {d:.1f} px)")
        keep = (lab == best).astype(np.uint8)
    else:
        best = max(cands, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
        keep = (lab == best).astype(np.uint8)
    # fill holes smaller than 400 px inside the selected component
    inv = (keep == 0).astype(np.uint8)
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(inv, 4)
    for i in range(1, n2):
        x, y, w, h, area = [int(v) for v in stats2[i]]
        touches = x == 0 or y == 0 or x + w >= keep.shape[1] or y + h >= keep.shape[0]
        if not touches and area < 400:
            keep[lab2 == i] = 1
    return keep.astype(bool)


def _point_distance_to_mask(mask, point):
    ys, xs = np.where(mask)
    if not len(xs):
        return 1e9
    return float(np.sqrt((xs - point[0]) ** 2 + (ys - point[1]) ** 2).min())


def _animal_box_guard(mask, label, max_fraction=0.40):
    box = bbox_of(mask)
    if not box:
        raise RuntimeError(f"{label}: empty animal mask")
    H, W = mask.shape[:2]
    frac = (box["w"] * box["h"]) / float(W * H)
    if frac > max_fraction:
        raise RuntimeError(
            f"{label}: animal box covers {frac * 100:.1f}% of the frame "
            f"(> {max_fraction * 100:.0f}% limit); mask is not the animal")
    return box


def _mask_for_image(pp, path, phase, mask_path, role, place=None, contact=None):
    if mask_path:
        m = _load_mask(mask_path)
    else:
        m = _diff_mask(path, pp, phase)
    if int(m.sum()) < 500:
        raise RuntimeError(f"{role} crop has no animal compared with the plate: {path} (phase {phase}, mask px {int(m.sum())})")
    cnt = contact
    if cnt is None and place:
        rec = (pp.get("places") or {}).get(place) or {}
        cnt = rec.get("contactPoint")
    m = _clean_animal_mask(m, f"{role} {path}", place=place, contact=cnt)
    _animal_box_guard(m, f"{role} {path}")
    return m


def _guard_uniform(arr, label, min_std=3.0, min_range=12.0):
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.size == 0:
        raise RuntimeError(f"{label}: empty crop (not usable)")
    std = float(a.std())
    rng = float(a.max() - a.min())
    if std < min_std or rng < min_range:
        raise RuntimeError(f"{label}: crop is nearly uniform (std={std:.2f}, range={rng:.1f})")
    return {"std": round(std, 2), "range": round(rng, 1)}


def _anchor_record(pp, file):
    target = str(file or "").replace("\\", "/")
    for key, rec in (pp.get("anchors") or {}).items():
        if str(rec.get("file", "")).replace("\\", "/") == target:
            return key, rec
    return None, None


def _phase_for(pp, file, explicit=None):
    if explicit:
        return explicit
    _, rec = _anchor_record(pp, file)
    if rec and rec.get("phase"):
        return rec["phase"]
    low = str(file or "").lower()
    for phase in ("morning", "evening", "night"):
        if phase in low:
            return phase
    return "day"


def _centered_crop(img, mask, cw, ch):
    box = bbox_of(mask)
    if not box:
        raise RuntimeError("empty mask for crop")
    cx = (box["minx"] + box["maxx"]) / 2.0
    cy = (box["miny"] + box["maxy"]) / 2.0
    W, H = img.size
    cw = min(cw, W); ch = min(ch, H)
    x0 = int(round(cx - cw / 2.0)); y0 = int(round(cy - ch / 2.0))
    x0 = max(0, min(W - cw, x0)); y0 = max(0, min(H - ch, y0))
    return img.crop((x0, y0, x0 + cw, y0 + ch)), box


def cmd_size_sheet(a):
    pp = passport(a.animal)
    with open(abs_path(a.items), encoding="utf-8-sig") as fh:
        items = json.load(fh)
    if isinstance(items, dict):
        items = items.get("items") or items.get("rows")
    rows = []
    for item in items:
        anchor_path = item["anchor"]
        anchor_key, anchor_rec = _anchor_record(pp, anchor_path)
        place = item.get("place")
        if anchor_rec:
            if place and place != anchor_rec.get("place"):
                raise RuntimeError(f"{item.get('id')}: place {place!r} disagrees with the passport anchor place {anchor_rec.get('place')!r} for {anchor_path}")
            place = anchor_rec.get("place")
        if not place:
            raise RuntimeError(f"{item.get('id')}: cannot determine the real place for {anchor_path}; set item.place or register the anchor in the passport")
        phase = _phase_for(pp, anchor_path, item.get("phase"))
        canon_path = item.get("canon") or (pp.get("sizeCanon") or {}).get("file")
        if not canon_path:
            raise RuntimeError(f"{item.get('id')}: no size canon (item.canon or passport.sizeCanon.file)")
        canon_phase = item.get("canon_phase") or _phase_for(pp, canon_path)
        canon_key, canon_rec = _anchor_record(pp, canon_path)
        canon_place = item.get("canon_place") or (canon_rec.get("place") if canon_rec else "preset")
        anchor_img = _load_rgb(anchor_path)
        canon_img = _load_rgb(canon_path)
        m_a = _mask_for_image(pp, anchor_path, phase, item.get("mask"), "anchor", place=place)
        m_c = _mask_for_image(pp, canon_path, canon_phase, item.get("canon_mask"), "canon",
                              place=canon_place)
        box_a = bbox_of(m_a); box_c = bbox_of(m_c)
        if not box_a or not box_c:
            raise RuntimeError(f"{item.get('id')}: empty mask (anchor={bool(box_a)}, canon={bool(box_c)})")
        pad = 40
        cw = min(anchor_img.width, max(box_a["w"], box_c["w"]) + 2 * pad)
        ch = min(anchor_img.height, max(box_a["h"], box_c["h"]) + 2 * pad)
        crop_a, _ = _centered_crop(anchor_img, m_a, cw, ch)
        crop_c, _ = _centered_crop(canon_img, m_c, cw, ch)
        _guard_uniform(np.asarray(crop_a), f"size-sheet {item.get('id')} anchor crop")
        _guard_uniform(np.asarray(crop_c), f"size-sheet {item.get('id')} canon crop")
        head = (pp.get("headWidthCanon") or {}).get(place) or {}
        if head.get("px") is None:
            head_txt = "head canon n/a"
            if head.get("method"):
                head_txt += f" ({head['method']})"
        else:
            head_txt = f"head canon {head.get('px')} px +/- {head.get('tolerancePct', 5)}%"
        width = crop_a.width * 2 + 12
        label = (f"{item.get('id', '')} | real place: {place} | phase: {phase} | "
                 f"{head_txt} | factor {item.get('factor', '-')}")
        sub = (f"ANCHOR: {os.path.basename(anchor_path)} (place {place})  |  "
               f"CANON: {os.path.basename(canon_path)} (place {canon_place}, phase {canon_phase})")
        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        l1, f1 = _fit_label(tmp_draw, label, width - 16, 16)
        l2, f2 = _fit_label(tmp_draw, sub, width - 16, 14)
        line_h1 = max(1, getattr(f1, "size", 16)) + 2
        line_h2 = max(1, getattr(f2, "size", 14)) + 2
        header_h = 6 + len(l1) * line_h1 + len(l2) * line_h2 + 4
        footer_h = 26
        canvas = Image.new("RGB", (width, header_h + crop_a.height + footer_h), (245, 245, 245))
        canvas.paste(crop_a, (0, header_h)); canvas.paste(crop_c, (crop_a.width + 12, header_h))
        d = ImageDraw.Draw(canvas)
        y = 6
        for line in l1:
            d.text((8, y), line, fill=(10, 10, 10), font=f1); y += line_h1
        for line in l2:
            d.text((8, y), line, fill=(10, 10, 10), font=f2); y += line_h2
        fy = header_h + crop_a.height + 6
        _draw_fitted(d, 8, fy, "ANCHOR (1:1)", max(40, crop_a.width - 16), 16)
        _draw_fitted(d, crop_a.width + 12 + 8, fy, "SIZE CANON (1:1)",
                     max(40, crop_c.width - 16), 16)
        rows.append(canvas)
    if not rows:
        raise RuntimeError("size-sheet: no rows")
    width = max(r.width for r in rows)
    total_h = sum(r.height + 10 for r in rows)
    sheet = Image.new("RGB", (width, total_h), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 10
    _guard_uniform(np.asarray(sheet), "size-sheet final page")
    out = abs_path(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=92)
    print(json.dumps({"out": rel_path(out), "rows": len(rows), "animal": a.animal, "size": list(sheet.size)}))
    return {"out": out}


def _crop3_guard(img, cx, cy, size, label, mask=None):
    W, H = img.size
    half = size // 2
    x0 = max(0, min(W - size, int(round(cx - half))))
    y0 = max(0, min(H - size, int(round(cy - half))))
    tile = img.crop((x0, y0, x0 + size, y0 + size))
    _guard_uniform(np.asarray(tile), label)
    if mask is not None:
        tm = mask[y0:y0 + size, x0:x0 + size]
        animal_px = int(tm.sum())
        bg_px = int(tm.size - animal_px)
        if animal_px < 16 or bg_px < 16:
            raise RuntimeError(
                f"{label}: crop must contain both animal and background pixels "
                f"(animal {animal_px}, background {bg_px})")
    return tile.resize((size * 3, size * 3), Image.Resampling.LANCZOS)


def _outline_points(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        raise RuntimeError("empty mask for edges-sheet")
    ymin = int(ys.min()); ymax = int(ys.max()); xmin = int(xs.min()); xmax = int(xs.max())
    ears = (float(xs[ys == ymin].mean()), float(ymin))
    head = (float(xmin), float(ys[xs == xmin].mean()))
    back = (float(xmax), float(ys[xs == xmax].mean()))
    contact = (float(xs[ys == ymax].mean()), float(ymax))
    return [("ears", ears), ("head", head), ("back", back), ("contact", contact)]


def cmd_edges_sheet(a):
    pp = passport(a.animal)
    with open(abs_path(a.items), encoding="utf-8-sig") as fh:
        items = json.load(fh)
    if isinstance(items, dict):
        items = items.get("items") or items.get("rows")
    crop = int(a.crop)
    cell = crop * 3
    blocks = []
    for item in items:
        image_path = item.get("image") or item.get("anchor")
        img = _load_rgb(image_path)
        _, rec = _anchor_record(pp, image_path)
        place = item.get("place") or (rec.get("place") if rec else "unknown")
        phase = _phase_for(pp, image_path, item.get("phase"))
        m = _mask_for_image(pp, image_path, phase, item.get("mask"), "anchor", place=place)
        sources = []
        if item.get("previous"):
            prev_img = _load_rgb(item["previous"])
            prev_mask = _mask_for_image(pp, item["previous"], phase, None, "previous",
                                        place=place)
            sources.append(("previous", prev_img, prev_mask))
        sources.append(("new", img, m))
        block_w = 6 + 4 * (cell + 6)
        header = (f"{item.get('id', '')} | place: {place} | phase: {phase} | "
                  "3x Lanczos crops on the outline (ears, head, back, contact)")
        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        hl, hf = _fit_label(tmp_draw, header, block_w - 12, 16)
        line_h = max(1, getattr(hf, "size", 16)) + 2
        header_h = 6 + len(hl) * line_h + 2
        block_h = header_h + len(sources) * (cell + 4) + 4
        block = Image.new("RGB", (block_w, block_h), (250, 250, 250))
        d = ImageDraw.Draw(block)
        yh = 5
        for line in hl:
            d.text((6, yh), line, fill=(10, 10, 10), font=hf); yh += line_h
        font = _font(16)
        seen_tiles = 0
        for ri, (tag_name, source, src_mask) in enumerate(sources):
            src_pts = _outline_points(src_mask)
            for ci, (name, pt) in enumerate(src_pts):
                tile = _crop3_guard(source, pt[0], pt[1], crop,
                                    f"edges-sheet {item.get('id')} {tag_name}:{name}",
                                    mask=src_mask)
                x = 6 + ci * (cell + 6)
                y = header_h + ri * (cell + 4)
                block.paste(tile, (x, y))
                _draw_fitted(d, x + 4, y + 4, f"{tag_name}: {name}", cell - 8,
                             14, fill=(200, 30, 30), min_size=9)
                seen_tiles += 1
        if not seen_tiles:
            raise RuntimeError(f"edges-sheet {item.get('id')}: no crops")
        blocks.append(block)
    if not blocks:
        raise RuntimeError("edges-sheet: no items")
    width = max(b.width for b in blocks)
    height = sum(b.height + 10 for b in blocks)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    y = 0
    for b in blocks:
        sheet.paste(b, (0, y)); y += b.height + 10
    _guard_uniform(np.asarray(sheet), "edges-sheet final page")
    out = abs_path(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=92)
    print(json.dumps({"out": rel_path(out), "rows": len(blocks), "animal": a.animal, "size": list(sheet.size)}))
    return {"out": out}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("matte"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--src", default=None); p.add_argument("--matte", default=None); p.add_argument("--tag", default="anchor")
    p.add_argument("--out-dir", default="build/anchor_tools"); p.add_argument("--call-fal", action="store_true")
    p.add_argument("--cap", type=float, default=None); p.add_argument("--costs", default=None)
    p.set_defaults(func=cmd_matte)

    p = sub.add_parser("clean"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--src", required=True); p.add_argument("--matte", required=True); p.add_argument("--silhouette", default=None)
    p.add_argument("--clamp-dilate", type=int, default=3); p.add_argument("--haze-cut", type=float, default=0.6)
    p.add_argument("--haze-dist", type=int, default=3); p.add_argument("--out-dir", default="build/anchor_tools")
    p.add_argument("--tag", default="anchor"); p.set_defaults(func=cmd_clean)

    p = sub.add_parser("scale"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--fg", required=True); p.add_argument("--factor", type=float, default=None)
    p.add_argument("--source-head", type=float, default=None); p.add_argument("--target-head", type=float, default=None)
    p.add_argument("--place", default="cushion"); p.add_argument("--contact", default=None)
    p.add_argument("--out-dir", default="build/anchor_tools"); p.add_argument("--tag", default="anchor")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("seat"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--fg", required=True); p.add_argument("--place", default="cushion"); p.add_argument("--to", default=None)
    p.add_argument("--out-dir", default="build/anchor_tools"); p.add_argument("--tag", default="anchor")
    p.set_defaults(func=cmd_seat)

    p = sub.add_parser("composite"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--fg", required=True); p.add_argument("--phase", default="day"); p.add_argument("--plate", default=None)
    p.add_argument("--out-dir", default="build/anchor_tools"); p.add_argument("--tag", default="anchor")
    p.set_defaults(func=cmd_composite)

    p = sub.add_parser("check"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--image", required=True); p.add_argument("--phase", default="day"); p.add_argument("--plate", default=None)
    p.add_argument("--mask", default=None); p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("size-sheet"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--items", required=True); p.add_argument("--out", required=True); p.set_defaults(func=cmd_size_sheet)

    p = sub.add_parser("edges-sheet"); p.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    p.add_argument("--items", required=True); p.add_argument("--out", required=True); p.add_argument("--crop", type=int, default=64)
    p.set_defaults(func=cmd_edges_sheet)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
