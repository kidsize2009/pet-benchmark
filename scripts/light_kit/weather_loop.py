#!/usr/bin/env python
"""Process a generated weather window loop (registration, loop checks, atlases, review videos)."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.light_kit.common import iter_frames, W, H, FPS
from scripts.light_kit.render import Kit

SRC_BG = ROOT / "out" / "exp" / "e4b_raw_v2" / "mikki_room_v2_2_4" / "bg_day.png"
SRC_MASK = ROOT / "scripts" / "light_kit" / "data" / "glass_mask_v2.png"
SRC_KIT = ROOT / "out" / "light_kit" / "mikki_v1"
OUT_DEFAULT = ROOT / "out" / "light_kit" / "weather_loops"
BUILD_DEFAULT = ROOT / "build" / "light_kit" / "weather_loops"
FONT = r"C:\Windows\Fonts\arial.ttf"
GLASS_BOX = (25, 385, 182, 897)
WINDOW_RECT = (0, 210, 360, 920)
PLATE_CROP = (0, 370, 230, 930)
DRIFT_LIMIT_PX = 0.3
CROSS_BLEND_FRAMES = 6
MOTION_WINDOW_FRAMES = 12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_video(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,duration",
           "-of", "json", str(path)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-400:])
    st = json.loads(p.stdout)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    st["fps"] = float(num) / float(den)
    st["frames"] = int(st.get("nb_read_frames") or 0)
    st["duration"] = float(st["duration"]) if st.get("duration") is not None else (st["frames"] / st["fps"] if st["fps"] else 0.0)
    return st


def static_mask() -> np.ndarray:
    x0, x1, y0, y1 = WINDOW_RECT
    m = np.ones((H, W), dtype=bool)
    m[y0:y1, x0:x1] = False
    m[:4, :] = False
    m[-4:, :] = False
    m[:, :4] = False
    m[:, -4:] = False
    return m


def region_masks(glass: np.ndarray, ref_rgb: np.ndarray, weather: str) -> tuple[np.ndarray, np.ndarray, dict]:
    core = glass > 127
    yy, _ = np.indices((H, W))
    if weather == "snow":
        sky = core & (yy < 610)
        ground = core & (yy >= 640)
        definition = {
            "sky": "glass_mask_v2 > 127 and y < 610",
            "ground": "glass_mask_v2 > 127 and y >= 640",
            "grass": "same as ground for snow (no green test)",
        }
    else:
        rf = ref_rgb.astype(np.int16)
        sky = core & (yy < 630)
        ground = core & (yy >= 630) & (rf[:, :, 1] > rf[:, :, 2] + 15) & (rf[:, :, 1] >= rf[:, :, 0])
        definition = {
            "sky": "glass_mask_v2 > 127 and y < 630",
            "grass": "glass_mask_v2 > 127, y >= 630, G > B + 15, G >= R",
        }
    return sky, ground, definition


def warp_bg_to_frame(gray: np.ndarray, s: float, tx: float, ty: float) -> np.ndarray:
    wm = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
    return cv2.warpAffine(gray, wm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def register_frame(bg_gray: np.ndarray, frame_gray: np.ndarray, mask: np.ndarray,
                   mask_u8: np.ndarray, init_w: np.ndarray | None) -> tuple[float, float, float, float, np.ndarray]:
    w0 = np.eye(2, 3, dtype=np.float32) if init_w is None else init_w.copy()
    try:
        cc, w0 = cv2.findTransformECC(
            bg_gray, frame_gray, w0, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), mask_u8, 5)
    except cv2.error:
        w0 = np.eye(2, 3, dtype=np.float32) if init_w is None else init_w.copy()
        cc = 0.0
    s = float((w0[0, 0] + w0[1, 1]) / 2.0)
    tx = float(w0[0, 2])
    ty = float(w0[1, 2])
    bgv = bg_gray[mask]

    def cost(s_, tx_, ty_):
        w = warp_bg_to_frame(frame_gray, s_, tx_, ty_)
        return float(np.abs(w[mask] - bgv).mean())

    best = cost(s, tx, ty)
    for ds, dt in ((0.0003, 0.30), (0.0001, 0.10), (0.00003, 0.04)):
        for _ in range(20):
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
    w_final = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
    return s, tx, ty, float(cc), w_final


def drift_summary(transforms: list[dict], pts: list[tuple[float, float]]) -> dict:
    s_med = float(np.median([t["s"] for t in transforms]))
    tx_med = float(np.median([t["tx"] for t in transforms]))
    ty_med = float(np.median([t["ty"] for t in transforms]))
    center_pts = [(W / 2.0, H / 2.0)]
    drifts_center = []
    drifts_all = []
    for t in transforms:
        s, tx, ty = t["s"], t["tx"], t["ty"]
        dc = np.hypot((s - s_med) * center_pts[0][0] + (tx - tx_med),
                      (s - s_med) * center_pts[0][1] + (ty - ty_med))
        drifts_center.append(float(dc))
        da = max(float(np.hypot((s - s_med) * x + (tx - tx_med), (s - s_med) * y + (ty - ty_med)))
                 for x, y in pts)
        drifts_all.append(da)
    return {
        "median_bg_to_frame": {"s": s_med, "tx": tx_med, "ty": ty_med},
        "median_frame_to_bg": {"scale": 1.0 / s_med, "dx": -tx_med / s_med, "dy": -ty_med / s_med},
        "scale_min": float(min(t["s"] for t in transforms)),
        "scale_max": float(max(t["s"] for t in transforms)),
        "tx_min": float(min(t["tx"] for t in transforms)),
        "tx_max": float(max(t["tx"] for t in transforms)),
        "ty_min": float(min(t["ty"] for t in transforms)),
        "ty_max": float(max(t["ty"] for t in transforms)),
        "max_drift_center_px": round(float(max(drifts_center)), 4),
        "max_drift_corners_px": round(float(max(drifts_all)), 4),
    }


def composite_glass(room_rgb: np.ndarray, view_rgb: np.ndarray, alpha: np.ndarray,
                    occ: np.ndarray | None = None) -> np.ndarray:
    a = alpha.astype(np.float32)
    if occ is not None:
        a = a * (~occ).astype(np.float32)
    a3 = a[..., None]
    out = room_rgb.astype(np.float32) + a3 * (view_rgb.astype(np.float32) - room_rgb.astype(np.float32))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def encode_h264(frames_iter, out_path: Path, w: int, h: int, fps: int = FPS, crf: int = 16) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames_iter:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed: {out_path}")


def series_stats(arr: np.ndarray) -> dict:
    return {
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def loop_metrics(frames: np.ndarray, core: np.ndarray, sky: np.ndarray, grass: np.ndarray,
                 sky_grass_base: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    n = frames.shape[0]
    glass_px = np.stack([frames[i][core] for i in range(n)]).astype(np.int16)
    sky_px = np.stack([frames[i][sky] for i in range(n)]).astype(np.int16)
    grass_px = np.stack([frames[i][grass] for i in range(n)]).astype(np.int16)
    lum = glass_px.astype(np.float32).mean(axis=2).mean(axis=1)
    d_glass = np.array([np.abs(glass_px[(i + 1) % n] - glass_px[i]).mean() for i in range(n)])
    d_sky = np.array([np.abs(sky_px[(i + 1) % n] - sky_px[i]).mean() for i in range(n)])
    d_grass = np.array([np.abs(grass_px[(i + 1) % n] - grass_px[i]).mean() for i in range(n)])
    normal = d_glass[:n - 1]
    seam = float(d_glass[n - 1])
    med = float(np.median(normal))
    mean_normal = float(normal.mean())
    std_normal = float(normal.std())
    max_normal = float(normal.max())
    p95_normal = float(np.percentile(normal, 95))
    ratio = seam / med if med > 1e-9 else 0.0
    bright_seam = abs(float(lum[0]) - float(lum[n - 1]))
    bright_steps = np.abs(np.diff(lum))
    bright_med_step = float(np.median(bright_steps)) if bright_steps.size else 0.0
    bright_max_step = float(bright_steps.max()) if bright_steps.size else 0.0
    jump = bool((seam > 1.25 * max_normal) or
                (seam > 1.5 * p95_normal) or
                (bright_seam > 1.0 and bright_seam > 1.25 * max(bright_max_step, 1e-9)))

    def near_stop(d):
        wlen = min(MOTION_WINDOW_FRAMES, n)
        vals = []
        for start in range(n):
            idx = [(start + k) % n for k in range(wlen)]
            vals.append(float(d[idx].mean()))
        vals = np.asarray(vals)
        med_d = float(np.median(d))
        thr = 0.20 * med_d
        bad = np.where(vals < max(thr, 0.10))[0]
        mn = int(np.argmin(vals))
        return {
            "window_frames": int(wlen),
            "window_seconds": round(wlen / FPS, 3),
            "min_window_mean_mad": round(float(vals[mn]), 4),
            "min_window_start_frame": mn,
            "min_window_start_s": round(mn / FPS, 3),
            "median_transition_mad": round(med_d, 4),
            "min_over_median": round(float(vals[mn] / med_d), 4) if med_d > 1e-9 else 0.0,
            "near_stop_threshold_mad": round(float(max(thr, 0.10)), 4),
            "near_stop_windows": [
                {"start_frame": int(b), "start_s": round(int(b) / FPS, 3),
                 "mean_mad": round(float(vals[b]), 4)} for b in bad
            ],
        }

    return {
        "frames": int(n),
        "duration_s": round(n / FPS, 4),
        "brightness_glass": {
            "mean": round(float(lum.mean()), 4), "min": round(float(lum.min()), 4),
            "max": round(float(lum.max()), 4),
            "first": round(float(lum[0]), 4), "last": round(float(lum[n - 1]), 4),
            "last_minus_first": round(float(lum[n - 1] - lum[0]), 4),
            "max_step": round(float(bright_steps.max()), 4) if bright_steps.size else 0.0,
            "per_frame": [round(float(v), 4) for v in lum],
        },
        "loop_check_glass": {
            "seam_last_to_first_mad": round(seam, 4),
            "neighbor_mad": series_stats(normal),
            "seam_over_median": round(ratio, 4),
            "seam_over_max_neighbor": round(seam / max_normal, 4) if max_normal > 1e-9 else 0.0,
            "seam_minus_mean_neighbors": round(seam - mean_normal, 4),
            "seam_brightness_delta": round(bright_seam, 4),
            "neighbor_brightness_step": {
                "median": round(bright_med_step, 4), "max": round(bright_max_step, 4),
            },
            "brightness_seam_over_max_step": round(bright_seam / bright_max_step, 4) if bright_max_step > 1e-9 else 0.0,
            "jump_rule": "seam_mad > 1.25*max_neighbor or >1.5*p95_neighbor or brightness_seam > 1.0 and >1.25*max_neighbor_brightness_step",
            "jump_detected": jump,
        },
        "motion": {
            "sky_pixels": int(sky.sum()),
            "grass_pixels": int(grass.sum()),
            "sky_mad": {"mean": round(float(d_sky.mean()), 4), "median": round(float(np.median(d_sky)), 4),
                        "min": round(float(d_sky.min()), 4), "max": round(float(d_sky.max()), 4)},
            "grass_mad": {"mean": round(float(d_grass.mean()), 4), "median": round(float(np.median(d_grass)), 4),
                          "min": round(float(d_grass.min()), 4), "max": round(float(d_grass.max()), 4)},
            "glass_mad": {"mean": round(float(d_glass.mean()), 4), "median": round(float(np.median(d_glass)), 4),
                          "min": round(float(d_glass.min()), 4), "max": round(float(d_glass.max()), 4)},
            "near_stop_glass": near_stop(d_glass),
            "near_stop_sky": near_stop(d_sky),
            "near_stop_grass": near_stop(d_grass),
        },
    }


def crossblend_full(frames: np.ndarray, out_path: Path, k: int = CROSS_BLEND_FRAMES) -> np.ndarray:
    n = frames.shape[0]
    m = n - k
    h, w = frames.shape[1], frames.shape[2]
    out = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=(m, h, w, 3))
    for i in range(k):
        wgt = i / float(k - 1) if k > 1 else 1.0
        a = frames[n - k + i].astype(np.float32)
        b = frames[i].astype(np.float32)
        out[i] = np.clip(np.rint((1.0 - wgt) * a + wgt * b), 0, 255).astype(np.uint8)
    for j, i in enumerate(range(k, n - k)):
        out[k + j] = frames[i]
    out.flush()
    return np.memmap(out_path, dtype=np.uint8, mode="r", shape=(m, h, w, 3))


def make_atlas(views: np.ndarray, cols: int = 10) -> tuple[np.ndarray, int, int]:
    n, fh, fw, _ = views.shape
    rows = (n + cols - 1) // cols
    atlas = np.zeros((rows * fh, cols * fw, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        atlas[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = views[i]
    return atlas, cols, rows


def save_atlases(views: np.ndarray, out_dir: Path, stem: str, fps: int) -> dict:
    atlas, cols, rows = make_atlas(views)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.webp"
    Image.fromarray(atlas, "RGB").save(path, "WEBP", quality=80, method=4)
    h, w = atlas.shape[:2]
    pw = (w + 3) // 4 * 4
    ph = (h + 3) // 4 * 4
    etc2_bytes = pw * ph // 2
    webp_bytes = path.stat().st_size
    return {
        "fps": fps,
        "frames": int(views.shape[0]),
        "frame_size": [int(views.shape[2]), int(views.shape[1])],
        "atlas_cols": cols, "atlas_rows": rows,
        "atlas_size": [int(w), int(h)],
        "file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "webp_bytes": int(webp_bytes),
        "webp_mb": round(webp_bytes / 1e6, 4),
        "etc2_rgb_padded_size": [int(pw), int(ph)],
        "etc2_rgb_bytes": int(etc2_bytes),
        "etc2_rgb_mb": round(etc2_bytes / 1e6, 4),
    }


def make_frames_sheet(loop_comp, core_mask_alpha, out_path: Path) -> None:
    n = loop_comp.shape[0]
    idxs = [int(round(i * (n - 1) / 9.0)) for i in range(10)]
    x0, y0, x1, y1 = PLATE_CROP
    pw, ph = x1 - x0, y1 - y0
    font = ImageFont.truetype(FONT, 20)
    gap, label_h = 8, 30
    cols = 5
    top_rows = 2
    bottom = [("last f%d" % (n - 1), loop_comp[n - 1]),
              ("first f0", loop_comp[0]),
              ("second f1", loop_comp[1 % n])]
    sheet_w = cols * pw + (cols + 1) * gap
    sheet_h = top_rows * (ph + label_h + gap) + (ph + label_h + 2 * gap)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (235, 235, 235))
    d = ImageDraw.Draw(sheet)

    def panel(arr, label):
        p = Image.new("RGB", (pw, ph + label_h), (255, 255, 255))
        p.paste(Image.fromarray(arr[y0:y1, x0:x1], "RGB"), (0, label_h))
        ImageDraw.Draw(p).text((6, 5), label, fill=(20, 20, 20), font=font)
        return p

    for k, fi in enumerate(idxs):
        r, c = divmod(k, cols)
        p = panel(loop_comp[fi], f"f{fi}")
        sheet.paste(p, (gap + c * (pw + gap), gap + r * (ph + label_h + gap)))
    by = top_rows * (ph + label_h + gap) + gap
    for k, (lab, arr) in enumerate(bottom):
        p = panel(arr, lab)
        sheet.paste(p, (gap + k * (pw + gap), by))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=92)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Process weather window loop")
    ap.add_argument("--weather", default="rain")
    ap.add_argument("--variant", default="B")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--build", default=str(BUILD_DEFAULT))
    args = ap.parse_args(argv)
    weather = args.weather
    variant = args.variant
    out_dir = Path(args.out)
    build_dir = Path(args.build)
    work_dir = build_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw) if args.raw else out_dir / "raw" / f"{weather}.mp4"
    ref_path = Path(args.reference) if args.reference else ROOT / "out" / "light_kit" / "weather_rooms" / f"{weather}_{variant}_composite.png"

    probe = probe_video(raw_path)
    raw_n = int(probe["frames"])
    if (int(probe["width"]), int(probe["height"])) != (W, H):
        raise RuntimeError(f"unexpected raw size {probe['width']}x{probe['height']}")
    print(f"[loop] raw {raw_path.name}: {raw_n} frames, {probe['fps']} fps, {probe['duration']} s")

    mask_sha_before = sha256(SRC_MASK)
    glass = np.asarray(Image.open(SRC_MASK).convert("L"), dtype=np.uint8)
    alpha = glass.astype(np.float32) / 255.0
    core = glass > 127
    bg_rgb = np.asarray(Image.open(SRC_BG).convert("RGB"), dtype=np.uint8)
    bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.uint8)
    sky, grass, region_definition = region_masks(glass, ref_rgb, weather)
    mask = static_mask()
    mask_u8 = (mask.astype(np.uint8) * 255)

    transforms = []
    init_w = None
    for i, frame in enumerate(iter_frames(raw_path, W, H)):
        fg = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        s, tx, ty, cc, init_w = register_frame(bg_gray, fg, mask, mask_u8, init_w)
        transforms.append({"frame": i, "s": s, "tx": tx, "ty": ty, "ecc_cc": cc})
        if i % 20 == 0:
            print(f"[loop] register {i}/{raw_n} s={s:.6f} tx={tx:.3f} ty={ty:.3f} cc={cc:.4f}")
    if len(transforms) != raw_n:
        raise RuntimeError(f"decoded {len(transforms)} frames but ffprobe reports {raw_n}")

    pts = [(0.0, 0.0), (W - 1.0, 0.0), (0.0, H - 1.0), (W - 1.0, H - 1.0), (W / 2.0, H / 2.0)]
    drift = drift_summary(transforms, pts)
    drift["limit_px"] = DRIFT_LIMIT_PX
    drift["corrected_per_frame"] = bool(drift["max_drift_corners_px"] > DRIFT_LIMIT_PX)
    apply_per_frame = drift["corrected_per_frame"]
    med = drift["median_bg_to_frame"]
    used_transforms = []
    for t in transforms:
        if apply_per_frame:
            used_transforms.append((t["s"], t["tx"], t["ty"]))
        else:
            used_transforms.append((med["s"], med["tx"], med["ty"]))
    print(f"[loop] drift center={drift['max_drift_center_px']} px corners={drift['max_drift_corners_px']} px; "
          f"per-frame correction={apply_per_frame}")

    aligned_path = work_dir / "aligned_raw.npy"
    aligned = np.memmap(aligned_path, dtype=np.uint8, mode="w+", shape=(raw_n, H, W, 3))
    for i, frame in enumerate(iter_frames(raw_path, W, H)):
        s, tx, ty = used_transforms[i]
        wm = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
        aligned[i] = cv2.warpAffine(frame, wm, (W, H),
                                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REFLECT_101)
        if i % 20 == 0:
            print(f"[loop] align {i}/{raw_n}")
    aligned.flush()
    aligned = np.memmap(aligned_path, dtype=np.uint8, mode="r", shape=(raw_n, H, W, 3))

    dup_diff = float(np.abs(aligned[raw_n - 1][core].astype(np.int16) - aligned[0][core].astype(np.int16)).mean())
    n = raw_n - 1
    loop_frames = aligned[:n]
    print(f"[loop] duplicate drop: raw last vs first MAD inside glass = {dup_diff:.4f}; loop frames={n} ({n / FPS:.3f} s)")

    main_metrics = loop_metrics(loop_frames, core, sky, grass)
    print(f"[loop] seam={main_metrics['loop_check_glass']['seam_last_to_first_mad']} "
          f"median_nb={main_metrics['loop_check_glass']['neighbor_mad']['median']} "
          f"jump={main_metrics['loop_check_glass']['jump_detected']}")

    versions = {"main": {"frames": n, "metrics": main_metrics}}
    crossblend = None
    if main_metrics["loop_check_glass"]["jump_detected"]:
        crossblend = crossblend_full(loop_frames, work_dir / "crossblend.npy")
        versions["crossblend6"] = {"frames": int(crossblend.shape[0])}
        print(f"[loop] jump detected -> cross-blend6 version with {crossblend.shape[0]} frames")
    else:
        print("[loop] no seam jump -> cross-blend version not created")

    glass3 = alpha[..., None]
    bg_term = bg_rgb.astype(np.float32) * (1.0 - glass3)

    def comp_frame(i: int) -> np.ndarray:
        return np.clip(np.rint(bg_term + loop_frames[i].astype(np.float32) * glass3), 0, 255).astype(np.uint8)

    outside_max = 0
    for i in range(n):
        cfr = comp_frame(i)
        outside_max = max(outside_max, int(np.abs(cfr.astype(np.int16) - bg_rgb.astype(np.int16))[alpha == 0].max()))
    print(f"[loop] composite outside-mask max diff = {outside_max}")

    loop_comp = np.stack([comp_frame(i) for i in range(n)])

    room_mp4 = build_dir / f"{weather}_room.mp4"
    encode_h264((loop_comp[i] for _ in range(4) for i in range(n)), room_mp4, W, H, FPS, crf=16)
    print(f"[loop] wrote {room_mp4}")

    x0, y0, x1, y1 = PLATE_CROP
    zoom_mp4 = build_dir / f"{weather}_window_zoom.mp4"
    zw, zh = (x1 - x0) * 3, (y1 - y0) * 3

    def zoom_frames():
        for _ in range(4):
            for i in range(n):
                crop = loop_comp[i][y0:y1, x0:x1]
                yield cv2.resize(crop, (zw, zh), interpolation=cv2.INTER_LANCZOS4)

    encode_h264(zoom_frames(), zoom_mp4, zw, zh, FPS, crf=16)
    print(f"[loop] wrote {zoom_mp4}")

    frames_jpg = build_dir / f"{weather}_frames.jpg"
    make_frames_sheet(loop_comp, alpha, frames_jpg)
    print(f"[loop] wrote {frames_jpg}")

    kit = Kit(SRC_KIT)
    bx0, by0, bx1, by1 = GLASS_BOX

    def mikki_frames():
        total = 0
        for clip_id in ("MK-S-45", "MK-H-03"):
            for idx, day in kit.decode_frames(clip_id):
                rain_i = total % n
                view = loop_frames[rain_i][by0:by1, bx0:bx1]
                out = kit._composite_glass(day, view, kit.dog_matte(clip_id, idx, day), kit.day_plate.astype(np.float32))
                out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
                total += 1
                yield out

    mikki_mp4 = build_dir / f"{weather}_mikki.mp4"
    encode_h264(mikki_frames(), mikki_mp4, W, H, FPS, crf=16)
    print(f"[loop] wrote {mikki_mp4}")

    atlas_dir = out_dir / "atlas"
    version_views = {}
    version_views["main"] = np.stack([aligned[i][by0:by1, bx0:bx1] for i in range(n)])
    if crossblend is not None:
        version_views["crossblend6"] = np.stack([crossblend[i][by0:by1, bx0:bx1] for i in range(crossblend.shape[0])])
    atlases = {}
    for vname, views in version_views.items():
        stem = f"{weather}" if vname == "main" else f"{weather}_{vname}"
        atlases[vname] = {
            "24fps": save_atlases(views, atlas_dir, f"{stem}_24fps", 24),
            "12fps": save_atlases(views[::2], atlas_dir, f"{stem}_12fps", 12),
        }
        print(f"[loop] atlas {vname}: {atlases[vname]['24fps']['webp_mb']} / {atlases[vname]['24fps']['etc2_rgb_mb']} MB (24), "
              f"{atlases[vname]['12fps']['webp_mb']} / {atlases[vname]['12fps']['etc2_rgb_mb']} MB (12)")

    if crossblend is not None:
        cb_metrics = loop_metrics(crossblend, core, sky, grass)
        versions["crossblend6"]["metrics"] = cb_metrics

    out_dir.mkdir(parents=True, exist_ok=True)
    test_vids = {}
    for name, p in (("room", room_mp4), ("window_zoom", zoom_mp4), ("mikki", mikki_mp4)):
        pr = probe_video(p)
        test_vids[name] = {"file": str(p.relative_to(ROOT)).replace("\\", "/"),
                           "frames": pr["frames"], "fps": pr["fps"], "duration_s": round(pr["duration"], 4),
                           "width": pr["width"], "height": pr["height"], "codec": pr["codec_name"], "pix_fmt": pr["pix_fmt"]}
    metrics = {
        "weather": weather,
        "variant": variant,
        "raw": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
        "raw_sha256": sha256(raw_path),
        "raw_probe": {"frames": raw_n, "fps": round(probe["fps"], 3), "duration_s": round(probe["duration"], 4),
                      "width": probe["width"], "height": probe["height"], "codec": probe["codec_name"], "pix_fmt": probe["pix_fmt"]},
        "glass_mask_sha256_before": mask_sha_before,
        "glass_mask_sha256_after": sha256(SRC_MASK),
        "glass_mask_unchanged": mask_sha_before == sha256(SRC_MASK),
        "glass_box": list(GLASS_BOX),
        "registration": {
            "method": "ECC-affine init projected to similarity, refined by MAD on static room outside window",
            "per_frame": transforms,
            "drift": drift,
        },
        "duplicate_last_frame": {
            "raw_last_vs_first_mad_inside_glass": round(dup_diff, 4),
            "raw_frames": raw_n,
            "dropped_last": True,
            "loop_frames": n,
            "loop_duration_s": round(n / FPS, 4),
        },
        "sky_grass_definition": {
            **region_definition,
            "weather": weather,
            "reference": str(ref_path.relative_to(ROOT)).replace("\\", "/"),
            "sky_pixels": int(sky.sum()), "grass_pixels": int(grass.sum()),
            **({"ground_pixels": int(grass.sum())} if weather == "snow" else {}),
        },
        "versions": versions,
        "composite": {
            "mask": "scripts/light_kit/data/glass_mask_v2.png",
            "outside_mask_max_diff_all_loop_frames": int(outside_max),
            "alpha_zero_pixels": int((alpha == 0).sum()),
        },
        "videos": test_vids,
        "atlases": atlases,
    }
    metrics_path = out_dir / f"metrics_{weather}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[loop] wrote {metrics_path}")


if __name__ == "__main__":
    main()
