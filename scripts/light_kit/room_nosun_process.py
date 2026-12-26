#!/usr/bin/env python
"""Resize, register and measure the room_nosun outputs against bg_day.png."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.light_kit import weather_loop as WL
from scripts.light_kit import weather_rooms_process as WR

SRC = ROOT / "out" / "exp" / "e4b_raw_v2" / "mikki_room_v2_2_4" / "bg_day.png"
OUT = ROOT / "out" / "light_kit" / "room_nosun"
RAW = OUT / "raw"
BUILD = ROOT / "build" / "light_kit" / "room_nosun"
ZONES_DIR = ROOT / "scripts" / "pack_v2" / "data" / "zones"
W, H = 720, 1280
TAKES = [1, 2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_regions() -> dict[str, np.ndarray]:
    def zone(name):
        return np.asarray(Image.open(ZONES_DIR / f"zone_{name}.png").convert("L"), dtype=np.uint8) > 127

    yy, xx = np.indices((H, W))
    rug = zone("rug")
    ceiling = (xx >= 4) & (xx < W - 4) & (yy >= 4) & (yy < 40)
    return {
        "rug_patch": rug & (yy >= 1060) & (yy < 1130),
        "rug_front_edge": rug & (yy >= 1160),
        "wall": zone("wall_left") | zone("wall_right"),
        "ceiling": ceiling,
        "door": zone("door"),
        "armchair": zone("armchair_plaid"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    bg_rgb = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.uint8)
    bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    smask = WL.static_mask()
    mask_u8 = smask.astype(np.uint8) * 255
    regions = build_regions()
    bg_mean_rgb = {name: bg_rgb[m].mean(axis=0).astype(np.float64) for name, m in regions.items()}

    glass_bin = (np.asarray(Image.open(WL.SRC_MASK).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
    near_glass = cv2.dilate(glass_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    bg_barmask = WR.bg_bar_mask(bg_rgb, glass_bin, near_glass)
    bg_lum = bg_rgb.astype(np.float32).mean(axis=2)
    vpts, hpts = WR.bar_profile_points(bg_lum, bg_barmask)

    metrics = {
        "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256(SRC),
        "registration_method": "ECC-affine init projected to similarity, refined by MAD on static room outside window (weather_loop.py)",
        "regions": {
            "rug_patch": "zone_rug and 1060 <= y < 1130",
            "rug_front_edge": "zone_rug and y >= 1160",
            "wall": "zone_wall_left or zone_wall_right",
            "ceiling": "4 <= x < 716 and 4 <= y < 40",
            "door": "zone_door",
            "armchair": "zone_armchair_plaid",
        },
        "takes": {},
    }
    aligned_imgs = []
    for take in TAKES:
        raw_path = RAW / f"nosun_{take}.png"
        im = Image.open(raw_path).convert("RGB")
        raw_size = list(im.size)
        cover = WR.cover_resize(im, W, H)
        cover_rgb = np.asarray(cover, dtype=np.uint8)
        cover_gray = cv2.cvtColor(cover_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        s, tx, ty, cc, _ = WL.register_frame(bg_gray, cover_gray, smask, mask_u8, None)
        res_to_bg = np.array([[1.0 / s, 0.0, -tx / s], [0.0, 1.0 / s, -ty / s]], dtype=np.float32)
        aligned = cv2.warpAffine(cover_rgb, res_to_bg, (W, H), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REFLECT_101)
        aligned_path = OUT / f"nosun_{take}_aligned.png"
        Image.fromarray(aligned, "RGB").save(aligned_path)
        aligned_imgs.append(aligned)

        diff = aligned.astype(np.float32) - bg_rgb.astype(np.float32)
        resid_mad = float(np.abs(diff)[smask].mean())
        resid_rmse = float(np.sqrt((diff[smask] ** 2).mean()))
        res_lum = aligned.astype(np.float32).mean(axis=2)
        edge_offset = WR.measure_bar_offset(bg_lum, res_lum, vpts, hpts)

        ratios = {}
        for name, m in regions.items():
            day_mean = bg_mean_rgb[name]
            nosun_mean = aligned[m].mean(axis=0).astype(np.float64)
            ratio = nosun_mean / np.maximum(day_mean, 1e-9)
            ratios[name] = {
                "pixels": int(m.sum()),
                "day_mean_rgb": [round(float(v), 3) for v in day_mean],
                "nosun_mean_rgb": [round(float(v), 3) for v in nosun_mean],
                "mean_ratio_rgb": [round(float(v), 4) for v in ratio],
                "mean_ratio": round(float(ratio.mean()), 4),
            }

        metrics["takes"][f"nosun_{take}"] = {
            "raw": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
            "raw_sha256": sha256(raw_path),
            "raw_size": raw_size,
            "cover_size": [W, H],
            "aligned": str(aligned_path.relative_to(ROOT)).replace("\\", "/"),
            "aligned_sha256": sha256(aligned_path),
            "result_to_bg_scale": round(1.0 / s, 6),
            "result_to_bg_dx_px": round(-tx / s, 3),
            "result_to_bg_dy_px": round(-ty / s, 3),
            "bg_to_result_matrix": [[round(float(v), 6) for v in row] for row in np.array([[s, 0.0, tx], [0.0, s, ty]])],
            "ecc_cc_affine_init": round(float(cc), 5),
            "residual_mad_rgb": round(resid_mad, 3),
            "residual_rmse_rgb": round(resid_rmse, 3),
            "residual_edge_offset": edge_offset,
            "mean_rgb_ratio_nosun_over_day": ratios,
        }
        print(f"[nosun] nosun_{take}: size={raw_size} scale={1.0/s:.5f} shift=({-tx/s:+.3f},{-ty/s:+.3f}) "
              f"cc={cc:.4f} mad={resid_mad:.3f} edge_max={edge_offset['max_offset_px']}px")
        for name, r in ratios.items():
            print(f"[nosun]   {name}: ratio={r['mean_ratio_rgb']} mean={r['mean_ratio']}")

    sheet_path = BUILD / "sheet.jpg"
    WR.make_sheet([bg_rgb] + aligned_imgs, ["day (bg_day.png)", "take 1 (nosun_1)", "take 2 (nosun_2)"],
                  cols=3, panel_w=720, out_path=sheet_path, label_h=36, gap=8, quality=92)
    metrics["sheet"] = str(sheet_path.relative_to(ROOT)).replace("\\", "/")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[nosun] wrote {OUT / 'metrics.json'} and {sheet_path}")


if __name__ == "__main__":
    main()
