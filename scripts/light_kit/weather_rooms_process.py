#!/usr/bin/env python
"""Register, measure, composite and review-sheet the weather_rooms outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "out" / "exp" / "e4b_raw_v2" / "mikki_room_v2_2_4" / "bg_day.png"
OUT = REPO / "out" / "light_kit" / "weather_rooms"
RAW = OUT / "raw"
BUILD = REPO / "build" / "light_kit" / "weather_rooms"
ALIGNED = BUILD / "aligned"
GLASS_MASK = REPO / "scripts" / "light_kit" / "data" / "glass_mask_v2.png"
ZONES_DIR = REPO / "scripts" / "pack_v2" / "data" / "zones"
FONT = r"C:\Windows\Fonts\arial.ttf"

W, H = 720, 1280
WEATHERS = ["overcast", "rain", "thunder", "snow", "fog"]
VARIANTS = ["A", "B"]
FURNITURE_ZONES = ["armchair_plaid", "cushion_ring", "rug", "floor", "door"]
WINDOW_RECT = (0, 210, 360, 920)
PLATE_CROP = (0, 370, 430, 1190)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cover_resize(im: Image.Image, w: int = W, h: int = H) -> Image.Image:
    scale = max(w / im.width, h / im.height)
    nw, nh = int(round(im.width * scale)), int(round(im.height * scale))
    im2 = im.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - w) // 2, (nh - h) // 2
    return im2.crop((left, top, left + w, top + h))


def static_mask() -> np.ndarray:
    x0, x1, y0, y1 = WINDOW_RECT
    m = np.ones((H, W), dtype=bool)
    m[y0:y1, x0:x1] = False
    m[:4, :] = False
    m[-4:, :] = False
    m[:, :4] = False
    m[:, -4:] = False
    return m


def warp_params(gray: np.ndarray, s: float, tx: float, ty: float) -> np.ndarray:
    Wm = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
    return cv2.warpAffine(gray, Wm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def register(bg_gray: np.ndarray, res_gray: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
    mask_u8 = (mask.astype(np.uint8) * 255)
    W0 = np.eye(2, 3, dtype=np.float32)
    cc, W0 = cv2.findTransformECC(
        bg_gray, res_gray, W0, cv2.MOTION_AFFINE,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), mask_u8, 5)
    s = float((W0[0, 0] + W0[1, 1]) / 2.0)
    tx = float(W0[0, 2])
    ty = float(W0[1, 2])
    bgv = bg_gray[mask]

    def cost(s_, tx_, ty_):
        w = warp_params(res_gray, s_, tx_, ty_)
        a = w[mask]
        a0 = a - a.mean()
        b0 = bgv - bgv.mean()
        denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
        return -float((a0 * b0).sum() / denom) if denom > 0 else 0.0

    best = cost(s, tx, ty)
    for ds, dt in ((0.0008, 1.0), (0.0003, 0.4), (0.0001, 0.15), (0.00003, 0.05)):
        for _ in range(40):
            cands = [
                (s + ds, tx, ty), (s - ds, tx, ty),
                (s, tx + dt, ty), (s, tx - dt, ty),
                (s, tx, ty + dt), (s, tx, ty - dt),
            ]
            vals = [cost(*c) for c in cands]
            k = int(np.argmin(vals))
            if vals[k] < best - 1e-9:
                best = vals[k]
                s, tx, ty = cands[k]
            else:
                break
    return s, tx, ty, float(cc)


def mean_abs_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return float(d[mask].mean())


def bg_bar_mask(rgb: np.ndarray, glass_bin: np.ndarray, near_glass: np.ndarray) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    lum = rgb.astype(np.float32).mean(axis=2)
    frame = (((r > g + 8) & (r > b + 24) & (lum < 215)) | (lum < 95))
    return (frame & (near_glass > 0) & (glass_bin == 0)).astype(np.uint8)


def bar_profile_points(bg_lum: np.ndarray, barmask: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    vpts = []
    for y in range(400, 880):
        xs = np.where(barmask[y, 85:113] > 0)[0] + 85
        if len(xs) >= 4 and xs.max() - xs.min() <= 12:
            cx = int(round(float(xs.mean())))
            if 85 <= cx <= 112:
                prof = bg_lum[y, cx - 8:cx + 9]
                edge = (prof[0] + prof[-1]) / 2.0
                core = prof[5:12].min()
                if edge - core > 15:
                    vpts.append((y, cx))
    hpts = []
    for y0, y1 in ((555, 590), (670, 700), (778, 806)):
        for x in list(range(35, 88)) + list(range(112, 152)):
            ys = np.where(barmask[y0:y1, x] > 0)[0] + y0
            if len(ys) >= 3 and ys.max() - ys.min() <= 14:
                cy = int(round(float(ys.mean())))
                if cy - 8 >= 0 and cy + 8 < H:
                    prof = bg_lum[cy - 8:cy + 9, x]
                    edge = (prof[0] + prof[-1]) / 2.0
                    core = prof[5:12].min()
                    if edge - core > 15:
                        hpts.append((x, cy))
    return vpts, hpts


def ncc_shift(p_ref: np.ndarray, p_res: np.ndarray, rad: int = 5) -> tuple[float, float]:
    n = len(p_ref)
    t = p_ref - p_ref.mean()
    tn = float(np.sqrt((t * t).sum()))
    if tn < 1e-6:
        return -1.0, 0.0
    cs = []
    for k in range(2 * rad + 1):
        seg = p_res[k:k + n]
        s = seg - seg.mean()
        sn = float(np.sqrt((s * s).sum()))
        cs.append(float((t * s).sum() / (tn * sn)) if sn > 1e-6 else -1.0)
    cs = np.asarray(cs)
    j = int(np.argmax(cs))
    c = float(cs[j])
    if 0 < j < len(cs) - 1:
        den = cs[j - 1] - 2.0 * cs[j] + cs[j + 1]
        d = 0.5 * (cs[j - 1] - cs[j + 1]) / den if abs(den) > 1e-9 else 0.0
        d = float(np.clip(d, -0.5, 0.5))
    else:
        d = 0.0
    return c, (j - rad) + d


def measure_bar_offset(bg_lum: np.ndarray, res_lum: np.ndarray,
                       vpts: list[tuple[int, int]], hpts: list[tuple[int, int]],
                       half: int = 4, rad: int = 5, min_ncc: float = 0.95) -> dict:
    vs, hs, total = [], [], len(vpts) + len(hpts)
    for y, cx in vpts:
        c, sh = ncc_shift(bg_lum[y, cx - half:cx + half + 1],
                          res_lum[y, cx - half - rad:cx + half + rad + 1], rad)
        if c >= min_ncc:
            vs.append(sh)
    for x, cy in hpts:
        c, sh = ncc_shift(bg_lum[cy - half:cy + half + 1, x],
                          res_lum[cy - half - rad:cy + half + rad + 1, x], rad)
        if c >= min_ncc:
            hs.append(sh)
    allv = np.asarray(vs + hs, dtype=np.float64)
    return {
        "max_offset_px": round(float(np.abs(allv).max()) if allv.size else 0.0, 3),
        "max_vertical_bar_px": round(float(np.abs(vs).max()) if vs else 0.0, 3),
        "max_horizontal_bars_px": round(float(np.abs(hs).max()) if hs else 0.0, 3),
        "mean_abs_offset_px": round(float(np.abs(allv).mean()) if allv.size else 0.0, 3),
        "p95_abs_offset_px": round(float(np.percentile(np.abs(allv), 95)) if allv.size else 0.0, 3),
        "profiles_used": int(allv.size),
        "profiles_total": int(total),
        "profile_half_px": half,
        "search_radius_px": rad,
        "min_ncc": min_ncc,
    }


def make_sheet(images: list[np.ndarray], labels: list[str], cols: int, panel_w: int, out_path: Path,
               label_h: int = 32, gap: int = 8, quality: int = 92) -> None:
    font = ImageFont.truetype(FONT, 20)
    panels = []
    for arr, label in zip(images, labels):
        im = Image.fromarray(arr, "RGB")
        ph = int(round(im.height * panel_w / im.width))
        im = im.resize((panel_w, ph), Image.LANCZOS)
        panel = Image.new("RGB", (panel_w, ph + label_h), (255, 255, 255))
        panel.paste(im, (0, label_h))
        d = ImageDraw.Draw(panel)
        d.text((6, 5), label, fill=(20, 20, 20), font=font)
        panels.append(panel)
    rows = (len(panels) + cols - 1) // cols
    pw, phh = panels[0].size
    sheet = Image.new("RGB", (cols * pw + (cols + 1) * gap, rows * phh + (rows + 1) * gap), (235, 235, 235))
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        sheet.paste(p, (gap + c * (pw + gap), gap + r * (phh + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=quality)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    ALIGNED.mkdir(parents=True, exist_ok=True)

    glass_path_sha_before = sha256(GLASS_MASK)
    glass = np.asarray(Image.open(GLASS_MASK).convert("L"), dtype=np.uint8)
    glass_bin = (glass > 127).astype(np.uint8)
    near_glass = cv2.dilate(glass_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    bg_rgb = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.uint8)
    bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    smask = static_mask()

    bg_barmask = bg_bar_mask(bg_rgb, glass_bin, near_glass)
    bg_lum = bg_rgb.astype(np.float32).mean(axis=2)
    vpts, hpts = bar_profile_points(bg_lum, bg_barmask)

    zones = {}
    for z in FURNITURE_ZONES:
        zones[z] = np.asarray(Image.open(ZONES_DIR / f"zone_{z}.png").convert("L")) > 127

    alpha = glass.astype(np.float32) / 255.0

    metrics = {
        "source": str(SRC.relative_to(REPO)).replace("\\", "/"),
        "source_sha256": sha256(SRC),
        "glass_mask_sha256": glass_path_sha_before,
        "registration": {},
        "outside_window_A": {},
        "window_bars": {},
        "composites": [],
    }
    composites = {}
    for variant in VARIANTS:
        for weather in WEATHERS:
            view = f"{weather}_{variant}"
            raw_path = RAW / f"{view}.png"
            raw_im = Image.open(raw_path).convert("RGB")
            raw_size = raw_im.size
            cover = cover_resize(raw_im)
            cover_rgb = np.asarray(cover, dtype=np.uint8)
            cover_gray = cv2.cvtColor(cover_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            s, tx, ty, cc = register(bg_gray, cover_gray, smask)
            bg_to_res = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
            res_to_bg = np.array([[1.0 / s, 0.0, -tx / s], [0.0, 1.0 / s, -ty / s]], dtype=np.float32)
            aligned = cv2.warpAffine(cover_rgb, res_to_bg, (W, H),
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            Image.fromarray(aligned, "RGB").save(ALIGNED / f"{view}.png")
            resid_mad = mean_abs_diff(aligned, bg_rgb, smask)
            diff = aligned.astype(np.float32) - bg_rgb.astype(np.float32)
            resid_rmse = float(np.sqrt((diff[smask] ** 2).mean()))
            metrics["registration"][view] = {
                "raw_size": list(raw_size),
                "cover_size": [W, H],
                "result_to_bg_scale": round(1.0 / s, 6),
                "result_to_bg_dx_px": round(-tx / s, 3),
                "result_to_bg_dy_px": round(-ty / s, 3),
                "bg_to_result_matrix": [[round(float(v), 6) for v in row] for row in bg_to_res],
                "ecc_cc_affine_init": round(cc, 5),
                "residual_mad_rgb": round(resid_mad, 3),
                "residual_rmse_rgb": round(resid_rmse, 3),
            }

            res_lum = aligned.astype(np.float32).mean(axis=2)
            bar_metrics = measure_bar_offset(bg_lum, res_lum, vpts, hpts)
            metrics["window_bars"][view] = bar_metrics
            bar_max = bar_metrics["max_offset_px"]

            if variant == "A":
                zone_vals = {z: round(mean_abs_diff(aligned, bg_rgb, zm), 3) for z, zm in zones.items()}
                worst = max(zone_vals, key=zone_vals.get)
                metrics["outside_window_A"][view] = {
                    "mean_abs_diff_rgb": round(mean_abs_diff(aligned, bg_rgb, smask), 3),
                    "furniture_zones": zone_vals,
                    "max_furniture_zone": worst,
                    "max_furniture_zone_mean_abs_diff_rgb": zone_vals[worst],
                }

            comp = np.clip(np.rint(
                bg_rgb.astype(np.float32) * (1.0 - alpha[..., None]) +
                aligned.astype(np.float32) * alpha[..., None]), 0, 255).astype(np.uint8)
            comp_path = OUT / f"{weather}_{variant}_composite.png"
            Image.fromarray(comp, "RGB").save(comp_path)
            outside = glass == 0
            outside_max_diff = int(np.abs(comp.astype(np.int16) - bg_rgb.astype(np.int16))[outside].max())
            metrics["composites"].append({
                "file": str(comp_path.relative_to(REPO)).replace("\\", "/"),
                "outside_mask_max_diff": outside_max_diff,
            })
            composites[(weather, variant)] = comp
            print(f"[process] {view}: scale={1.0/s:.5f} shift=({-tx/s:+.3f},{-ty/s:+.3f}) "
                  f"mad={resid_mad:.3f} bar_max={bar_max:.2f}px")

    glass_path_sha_after = sha256(GLASS_MASK)
    metrics["glass_mask_sha256_after"] = glass_path_sha_after
    metrics["glass_mask_unchanged"] = glass_path_sha_before == glass_path_sha_after

    full_sheets = {}
    for variant in VARIANTS:
        imgs = [bg_rgb] + [composites[(w, variant)] for w in WEATHERS]
        labels = ["bg_day (source)"] + [f"{w} {variant}" for w in WEATHERS]
        p = BUILD / f"full_{variant}.jpg"
        make_sheet(imgs, labels, cols=6, panel_w=300, out_path=p)
        full_sheets[f"full_{variant}.jpg"] = str(p.relative_to(REPO)).replace("\\", "/")
    window_sheets = {}
    x0, y0, x1, y1 = PLATE_CROP
    for variant in VARIANTS:
        imgs = [composites[(w, variant)][y0:y1, x0:x1] for w in WEATHERS]
        labels = [f"{w} {variant}  (x{x0}-{x1}, y{y0}-{y1})" for w in WEATHERS]
        p = BUILD / f"window_{variant}.jpg"
        make_sheet(imgs, labels, cols=3, panel_w=430, out_path=p, quality=93)
        window_sheets[f"window_{variant}.jpg"] = str(p.relative_to(REPO)).replace("\\", "/")
    metrics["review_sheets"] = {**full_sheets, **window_sheets}

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("[process] wrote metrics.json")


if __name__ == "__main__":
    main()
