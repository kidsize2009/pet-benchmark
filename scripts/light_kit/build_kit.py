"""Build out/light_kit/mikki_v1: textures + light_kit.json."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import common as C
from . import fit_looks as F
from . import model as M
from . import glass_matte as GM
from . import room_light as RL
from . import weather_views as WV
from . import window_edge as WE
from . import scan_occlusion as S
from . import sunmap as SUN

GLOW_CENTER = (700.0, 760.0)
GLOW_RADII = (430.0, 520.0)

WEATHERS = ["clear", "overcast", "rain", "thunder", "snow", "fog"]

WEATHER_PARAMS = {
    "clear": {
        "room": {"gain": [1.00, 1.00, 1.00], "sun_attenuation": 0.00},
        "motion": {"drops": 0, "flakes": 0, "flash": None},
    },
    "overcast": {
        "room": {"gain": [0.94, 0.96, 0.99], "sun_attenuation": 0.55},
        "motion": {"drops": 0, "flakes": 0, "flash": None},
    },
    "rain": {
        "room": {"gain": [0.90, 0.92, 0.97], "sun_attenuation": 0.85},
        "motion": {
            "drops": {"count": 140, "speed_px_s": [820, 1040], "length_px": [12, 22],
                      "width_px": [1.2, 2.2], "opacity": 0.52, "angle_deg": 8,
                      "colour_rgb": [0.78, 0.86, 0.95]},
            "flakes": 0, "flash": None,
        },
    },
    "thunder": {
        "room": {"gain": [0.86, 0.89, 0.95], "sun_attenuation": 0.95},
        "motion": {
            "drops": {"count": 110, "speed_px_s": [780, 980], "length_px": [12, 22],
                      "width_px": [1.2, 2.2], "opacity": 0.50, "angle_deg": 8,
                      "colour_rgb": [0.78, 0.86, 0.95]},
            "flakes": 0,
            "flash": {
                "max_per_20s": 1, "min_interval_s": 20.0,
                "envelope_s": {"attack": 0.14, "hold": 0.04, "decay": 0.32},
                "peak_alpha": 0.16, "colour_rgb": [0.86, 0.90, 1.0],
                "strobe": False,
                "note": "one soft envelope per >=20 s; no flicker frames, no painted bolt",
            },
        },
    },
    "snow": {
        "room": {"gain": [0.97, 0.98, 1.01], "sun_attenuation": 0.35},
        "motion": {
            "drops": 0,
            "flakes": {"count": 120, "speed_px_s": [38, 88], "size_px": [1.5, 4.0],
                       "opacity": 0.72, "sway_px": 18, "sway_hz": [0.12, 0.30],
                       "colour_rgb": [0.96, 0.98, 1.0]},
            "flash": None,
        },
    },
    "fog": {
        "room": {"gain": [0.94, 0.95, 0.98], "sun_attenuation": 0.60},
        "motion": {"drops": 0, "flakes": 0, "flash": None},
    },
}


def glow_field(w: int = C.W, h: int = C.H) -> np.ndarray:
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    d = ((xs - GLOW_CENTER[0]) / GLOW_RADII[0]) ** 2 + ((ys - GLOW_CENTER[1]) / GLOW_RADII[1]) ** 2
    t = np.clip(1.0 - d, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def encode_lightmap(arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float32)
    mn = arr.reshape(-1, 3).min(axis=0)
    mx = arr.reshape(-1, 3).max(axis=0)
    mn = np.floor(mn * 1000.0) / 1000.0
    mx = np.ceil(mx * 1000.0) / 1000.0
    span = np.maximum(mx - mn, 1e-3)
    code = np.clip(np.rint((arr - mn) / span * 255.0), 0, 255).astype(np.uint8)
    return code, [float(round(v, 4)) for v in mn], [float(round(v, 4)) for v in span]


def decode_lightmap(code: np.ndarray, offset, scale) -> np.ndarray:
    return (np.asarray(offset, np.float32) +
            code.astype(np.float32) / 255.0 * np.asarray(scale, np.float32)).astype(np.float32)


def save_gray16_for_glass(path: Path, alpha: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alpha.astype(np.uint8), "L").save(path, optimize=True)


def main(use_cache: bool = True) -> dict:
    t0 = time.time()
    if C.KIT_DIR.exists():
        # never delete: move old output to _to_delete timestamped
        pass
    for d in (C.TEX_DIR, C.OCC_DIR, C.KIT_DIR / "textures" / "views",
              C.KIT_DIR / "textures" / "weather"):
        d.mkdir(parents=True, exist_ok=True)

    manifest = C.load_manifest()
    plates = {p: C.load_rgb(C.PACK / f"bg_{p}.png") for p in ("day", "morning", "evening", "night")}
    alpha = C.glass_mask_v2()
    binary = alpha > 127
    save_gray16_for_glass(C.TEX_DIR / "glass_mask.png", alpha)
    Image.fromarray(plates["day"], "RGB").save(C.TEX_DIR / "day_plate.png", optimize=True)
    Image.fromarray(plates["night"], "RGB").save(C.TEX_DIR / "night_plate.png", optimize=True)

    x0, y0, x1, y1 = C.GLASS_BOX
    crop = lambda im: im[y0:y1, x0:x1]
    clear_views = {
        "clear_day": crop(plates["day"]),
        "clear_morning": crop(plates["morning"]),
        "clear_evening": crop(plates["evening"]),
        "clear_night": crop(plates["night"]),
    }
    night_f = clear_views["clear_night"].astype(np.float32)
    eve_f = clear_views["clear_evening"].astype(np.float32)
    dusk_view = np.clip(0.72 * night_f + np.array([0.16, 0.25, 0.42], np.float32) * eve_f, 0, 255)
    lamp_view = np.clip(0.9 * night_f, 0, 255)
    clear_views["clear_dusk"] = np.rint(dusk_view).astype(np.uint8)
    clear_views["clear_lamp"] = np.rint(lamp_view).astype(np.uint8)
    for name, im in clear_views.items():
        Image.fromarray(im, "RGB").save(C.KIT_DIR / "textures" / "views" / f"{name}.png", optimize=True)

    # sun map
    sun = SUN.build_sun_map(plates["day"], alpha)
    sun_code, sun_off, sun_scale = encode_lightmap(sun["map"])
    Image.fromarray(sun_code, "RGB").save(C.TEX_DIR / "sunmap.png", optimize=True)
    C.save_gray(C.BUILD / "sun_mask_preview.png", (sun["mask"] * 255).astype(np.uint8))

    # look parameters (fit cache in build/ or refit)
    params = {}
    occ_summary = json.loads((C.BUILD / "occlusion_summary.json").read_text(encoding="utf-8"))
    fit_results = {}
    fit_cache = {}
    for phase in ("morning", "evening"):
        p = C.BUILD / f"params_{phase}.npz"
        if use_cache and p.exists():
            z = np.load(p)
            fit_cache[phase] = dict(tone_curves=z["luts"], matrix=z["matrix"], offset=z["offset"],
                                    lightmap=z["lm"])
        else:
            print(f"  fitting {phase} ...")
            fit_cache[phase] = F.fit_phase(phase, F.FIT_CLIPS, plates, alpha)
            np.savez(p, luts=fit_cache[phase]["tone_curves"], matrix=fit_cache[phase]["matrix"],
                     offset=fit_cache[phase]["offset"], lm=fit_cache[phase]["lightmap"])
        ev = C.BUILD / f"eval_{phase}.json"
        if ev.exists():
            fit_results[phase] = json.loads(ev.read_text(encoding="utf-8"))

    glow = glow_field(M.LIGHTMAP_W, M.LIGHTMAP_H)
    lm_evening = fit_cache["evening"]["lightmap"]
    gain_dusk = np.array([0.44, 0.49, 0.58], np.float32)
    add_dusk = np.array([0.52, 0.30, 0.02], np.float32)
    gain_lamp = np.array([0.50, 0.38, 0.28], np.float32)
    add_lamp = np.array([0.60, 0.44, 0.24], np.float32)
    lm_dusk = lm_evening * (gain_dusk + add_dusk * glow[..., None])
    lm_lamp = lm_evening * (gain_lamp + add_lamp * glow[..., None])

    look_maps = {
        "morning": fit_cache["morning"]["lightmap"],
        "evening": lm_evening,
        "dusk": lm_dusk,
        "lamp": lm_lamp,
    }
    lightmap_meta = {}
    for name, arr in look_maps.items():
        code, off, scale = encode_lightmap(arr)
        fn = f"lightmap_{name}.png"
        Image.fromarray(code, "RGB").save(C.KIT_DIR / "textures" / fn, optimize=True)
        lightmap_meta[name] = {"file": f"textures/{fn}", "width": M.LIGHTMAP_W, "height": M.LIGHTMAP_H,
                               "encoding": {"type": "uint8 RGB", "offset": off, "scale": scale,
                                            "value": "offset[c] + (code/255)*scale[c]"}}

    luts_m = [[round(float(v), 6) for v in row] for row in fit_cache["morning"]["tone_curves"]]
    luts_e = [[round(float(v), 6) for v in row] for row in fit_cache["evening"]["tone_curves"]]
    # Dusk/lamp shadow lift: keeps black fur readable without touching highlights.
    _ix = np.arange(256, dtype=np.float32)
    _taper = (1.0 - _ix / 255.0) ** 3
    _luts_e_arr = np.asarray(luts_e, dtype=np.float32)
    _luts_night = np.clip(_luts_e_arr + 10.0 * _taper[None, :], 0.0, 255.0)
    luts_dl = [[round(float(v), 6) for v in row] for row in _luts_night]
    mat_m = [[round(float(v), 6) for v in row] for row in fit_cache["morning"]["matrix"]]
    mat_e = [[round(float(v), 6) for v in row] for row in fit_cache["evening"]["matrix"]]
    off_m = [round(float(v), 6) for v in fit_cache["morning"]["offset"]]
    off_e = [round(float(v), 6) for v in fit_cache["evening"]["offset"]]

    looks = {
        "day": {
            "type": "identity", "glass_view": None, "sun_weight": 0.0, "dither": False,
            "note": "pure day source frame (patch clips composited on day_plate)",
        },
        "morning": {
            "type": "look", "tone_curves": luts_m, "matrix": mat_m, "offset": off_m,
            "light_map": "morning", "glass_view": "clear_morning", "sun_weight": 0.0, "dither": True,
        },
        "evening": {
            "type": "look", "tone_curves": luts_e, "matrix": mat_e, "offset": off_e,
            "light_map": "evening", "glass_view": "clear_evening", "sun_weight": 0.0, "dither": True,
        },
        "dusk": {
            "type": "look", "tone_curves": luts_dl, "matrix": mat_e, "offset": off_e,
            "light_map": "dusk", "glass_view": "clear_dusk", "sun_weight": 1.0, "dither": True,
            "derivation": {
                "from": "evening", "gain_rgb": gain_dusk.tolist(), "add_rgb": add_dusk.tolist(),
                "glow": {"centre": list(GLOW_CENTER), "radii": list(GLOW_RADII), "falloff": "smoothstep(1-d2)"},
                "light_map": "evening_light_map * (gain + add * glow)",
                "glas": "0.72*night_view + [0.16,0.25,0.42]*evening_view",
                "tone_curve_lift": "+10 * (1 - v/255)^3 on evening LUT to keep black fur readable",
            },
        },
        "lamp": {
            "type": "look", "tone_curves": luts_dl, "matrix": mat_e, "offset": off_e,
            "light_map": "lamp", "glass_view": "clear_lamp", "sun_weight": 1.0, "dither": True,
            "derivation": {
                "from": "evening", "gain_rgb": gain_lamp.tolist(), "add_rgb": add_lamp.tolist(),
                "glow": {"centre": list(GLOW_CENTER), "radii": list(GLOW_RADII), "falloff": "smoothstep(1-d2)"},
                "light_map": "evening_light_map * (gain + add * glow)",
                "glas": "0.9*night_view",
                "tone_curve_lift": "+10 * (1 - v/255)^3 on evening LUT to keep black fur readable",
            },
        },
        "night": {
            "type": "plate", "texture": "textures/night_plate.png", "glass_view": "clear_night",
            "sun_weight": 0.0, "dither": False,
            "note": "night sleep clips stay as files; night plate is the blend endpoint",
        },
    }

    # clips index (day clips only)
    day_frames = {r["id"]: r["frames"] for r in occ_summary["scan"]}
    tracks = occ_summary["tracks"]
    clip_index = {}
    for c in manifest["clips"]:
        if c["phase"] != "day":
            continue
        base = c["id"].split("__")[0]
        if base in C.FORBIDDEN_CLIPS:
            continue
        entry = {
            "file": c["file"].split("/")[-1],
            "mode": c.get("mode", "fullframe"),
            "frames": int(day_frames.get(c["id"], 0)),
            "disabled": bool(c.get("disabled", False)),
            "occlusion": None,
        }
        if c.get("mode") == "patch":
            entry["patch"] = {"rect": c["patch"]["rect"], "feather": int(c["patch"].get("feather", 0))}
        if c["id"] in tracks:
            entry["occlusion"] = tracks[c["id"]]["file"]
        clip_index[base] = entry

    # missing day sources
    bases = {}
    for c in manifest["clips"]:
        bases.setdefault(c["id"].split("__")[0], {})[c["phase"]] = c
    missing = []
    night_only = []
    for b, v in sorted(bases.items()):
        if "day" in v:
            continue
        ph = sorted(v.keys())
        if set(ph) <= {"night"}:
            night_only.append(b)
        else:
            missing.append({"id": b, "phases": ph})

    # size table
    pack_clip_dir = C.PACK / "clips"
    all_files = sorted(pack_clip_dir.glob("*.mp4"))
    total_clips = sum(p.stat().st_size for p in all_files)
    phase_files = {}
    for c in manifest["clips"]:
        phase_files.setdefault(c["phase"], set()).add(c["file"].split("/")[-1])
    keep_day = phase_files.get("day", set())
    keep_night = phase_files.get("night", set())
    morning_files = phase_files.get("morning", set())
    evening_bedtime_files = phase_files.get("evening", set()) | phase_files.get("bedtime", set())
    # files unique to removed phases
    removed = (morning_files | evening_bedtime_files) - keep_day - keep_night
    removed_bytes = sum((pack_clip_dir / f).stat().st_size for f in removed if (pack_clip_dir / f).exists())
    kept_bytes = total_clips - removed_bytes
    def mb(x):
        return round(x / 1_000_000.0, 2)
    size_table = {
        "pack_total_mb": mb(total_clips),
        "pack_file_count": len(all_files),
        "keep_day_mb": mb(sum((pack_clip_dir / f).stat().st_size for f in keep_day if (pack_clip_dir / f).exists())),
        "keep_night_mb": mb(sum((pack_clip_dir / f).stat().st_size for f in keep_night if (pack_clip_dir / f).exists())),
        "morning_unique_mb": mb(sum((pack_clip_dir / f).stat().st_size for f in morning_files - keep_day - keep_night if (pack_clip_dir / f).exists())),
        "evening_bedtime_unique_mb": mb(sum((pack_clip_dir / f).stat().st_size for f in (evening_bedtime_files - keep_day - keep_night) if (pack_clip_dir / f).exists())),
        "removed_copies_mb": mb(removed_bytes),
        "saved_mb": mb(removed_bytes),
        "kept_mb": mb(kept_bytes),
        "saved_percent": round(100.0 * removed_bytes / total_clips, 1) if total_clips else 0,
        "note": "bedtime entries share the evening mp4 files; saving removes morning + evening/bedtime files",
    }

    clip_bytes = {p.name: p.stat().st_size for p in all_files}
    # double-check the phase file sets really are file names
    # (manifest file fields are 'clips/NAME.mp4')

    kit = {
        "format": "pawscreen-light-kit",
        "version": 1,
        "pack": "mikki_room_v2_2_4",
        "canvas": {"width": C.W, "height": C.H, "fps": C.FPS},
        "range": "bt709 limited range video decoded to sRGB uint8 RGB; textures are sRGB uint8",
        "glass": {
            "mask": {"file": "textures/glass_mask.png", "width": C.W, "height": C.H,
                     "encoding": "uint8 grayscale, alpha = code/255; panes only, static anti-aliased",
                     "box": list(C.GLASS_BOX), "binary_area_px": int(binary.sum())},
            "views": {name: {"file": f"textures/views/{name}.png",
                             "width": C.GLASS_BOX[2] - C.GLASS_BOX[0],
                             "height": C.GLASS_BOX[3] - C.GLASS_BOX[1]}
                      for name in clear_views},
            "composite": GM.COMPOSITE,
            "dog_mask": {
                "reference": "textures/day_plate.png",
                "rule": "max_channel(|day - day_plate|) > 16, then 3x3 max close",
                "threshold": 16, "close_radius": 1,
                "use": "exclude dog from window composite when no occlusion track; exclude dog from sun map",
            },
            "occlusion_box": list(C.GLASS_BOX),
            "occlusion_format": GM.FORMAT,
            "occlusion_tracks": {
                k: {kk: vv for kk, vv in v.items() if kk != "scan"}
                for k, v in {t["id"]: t for t in [dict(id=k, **v) for k, v in tracks.items()]}.items()
            },
        },
        "looks": looks,
        "light_maps": lightmap_meta,
        "sun_map": {
            "file": "textures/sunmap.png", "width": M.LIGHTMAP_W, "height": M.LIGHTMAP_H,
            "encoding": {"type": "uint8 RGB", "offset": sun_off, "scale": sun_scale,
                         "value": "offset[c] + (code/255)*scale[c]"},
            "formula": "ratio = sun_free_estimate / day from plates, inpaint + smooth; applied to non-dog pixels for dusk/lamp and weather sun_attenuation",
            "detect": {"ratio_threshold": SUN.SUN_RATIO_THRESHOLD, "min_y": SUN.SUN_MIN_Y,
                       "min_area_px": SUN.SUN_MIN_AREA, "smooth_sigma": SUN.SUN_SMOOTH_SIGMA},
        },
        "weathers": {
            w: {
                **WEATHER_PARAMS[w],
                "views": {
                    "day": "textures/views/clear_day.png" if w == "clear" else f"textures/weather/{w}_day.png",
                    "night": "textures/views/clear_night.png" if w == "clear" else f"textures/weather/{w}_night.png",
                },
                "view_rule": "morning/evening/dusk/lamp are computed from weather day/night views + clear views (no generated files)",
            } for w in WEATHERS
        },
        "view_composition": {
            "day": "weather_day",
            "night": "weather_night",
            "morning": "weather_day * (clear_morning / clear_day)",
            "evening": "weather_day * (clear_evening / clear_day)",
            "dusk": "0.72*weather_night + [0.16,0.25,0.42]*(weather_day * (clear_evening / clear_day))",
            "lamp": "0.9*weather_night",
            "clear": "uses clear_* views directly (exactly the pack plates)",
            "space": "normalized RGB 0..1, clipped",
        },
        "blend": {
            "space": "linear light: decode sRGB, lerp look A and look B, encode sRGB",
            "endpoints": "t=0 equals pure look A, t=1 equals pure look B",
            "night_plate": "textures/night_plate.png",
        },
        "clips": clip_index,
        "clips_root": "clips",
        "missing_day_sources": missing,
        "night_only_ids": night_only,
        "size_table": size_table,
        "fit": {
            "fit_clips": F.FIT_CLIPS,
            "lightmap_size": [M.LIGHTMAP_W, M.LIGHTMAP_H],
            "lightmap_sigma": F.LIGHTMAP_SIGMA,
            "dog_threshold": F.DOG_THRESHOLD,
            "metrics": {ph: {"tested": r["tested"], "mean": r["mean"],
                             "worst": r["worst"]} for ph, r in fit_results.items()},
        },
        "costs_csv": "costs.csv",
    }
    # sanitize occlusion_tracks: only keep metadata fields, keyed by base clip id
    kit["glass"]["occlusion_tracks"] = {
        k.split("__")[0]: {"file": v["file"], "width": v["width"], "height": v["height"],
                           "frames": v["frames"], "bytes": v["bytes"], "area_max": v["area_max"],
                           "flicker_px": v["flicker_px"]}
        for k, v in tracks.items()
    }
    dt_summary = C.BUILD / "dog_tracks_summary.json"
    if dt_summary.exists():
        kit["glass"]["dog_tracks"] = {d["id"]: d for d in json.loads(dt_summary.read_text(encoding="utf-8"))}
    old = C.KIT_DIR / "light_kit.json"
    if old.exists():        # built on their own, with the silhouette network: python -m light_kit.sun_tracks
        kit["sun_tracks"] = json.loads(old.read_text(encoding="utf-8")).get("sun_tracks", {})
    (C.KIT_DIR / "light_kit.json").write_text(json.dumps(kit, ensure_ascii=False, indent=1), encoding="utf-8")
    # the scan only says which clips cross the glass; the soft mattes replace its tracks
    GM.main([cid for cid in kit["glass"]["occlusion_tracks"]])
    # sun removal, dusk, lamp and weather rooms: final values live in room_light.py
    RL.main()
    # window atlases of every weather, day and night
    WV.main()
    # clean window frame; must stay last: it edits the finished light maps and pictures
    WE.run(C.KIT_DIR)
    print(f"kit built in {time.time()-t0:.1f}s; size_table saved={size_table['saved_mb']} MB")
    return kit


if __name__ == "__main__":
    main()
