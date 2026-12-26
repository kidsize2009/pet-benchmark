"""Generate review sheets (build/light_kit/sheets) and 5 mp4s (video)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import common as C
from . import render as R

FONT_PATH = "C:/Windows/Fonts/arial.ttf"


def font(size: int):
    for p in (FONT_PATH, "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def make_sheet(title: str, row_labels: list[str], col_labels: list[str], panels: list[list[np.ndarray]],
               out_path: Path, panel_w: int, quality: int = 86, label_h: int = 26):
    """panels[row][col] RGB uint8 same aspect; draw labels."""
    nrows = len(panels)
    ncols = len(panels[0])
    h0, w0 = panels[0][0].shape[:2]
    panel_h = int(round(panel_w * h0 / w0))
    left_w = 150 if row_labels else 0
    header_h = 34
    col_h = 24
    sheet_w = left_w + ncols * panel_w
    sheet_h = header_h + col_h + nrows * (panel_h + label_h)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    f_title = font(20)
    f_lab = font(15)
    draw.text((8, 7), title, fill=(240, 240, 240), font=f_title)
    for c, cl in enumerate(col_labels):
        draw.text((left_w + c * panel_w + 5, header_h), cl, fill=(230, 220, 170), font=f_lab)
    for r in range(nrows):
        y = header_h + col_h + r * (panel_h + label_h)
        if row_labels:
            draw.text((6, y + panel_h // 2 - 10), row_labels[r], fill=(235, 235, 235), font=f_lab)
        for c in range(ncols):
            im = Image.fromarray(panels[r][c], "RGB").resize((panel_w, panel_h), Image.LANCZOS)
            sheet.paste(im, (left_w + c * panel_w, y + label_h))
            draw.text((left_w + c * panel_w + 4, y + 4), col_labels[c] if not row_labels else
                      f"{row_labels[r]} / {col_labels[c]}", fill=(200, 210, 220), font=font(12))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=quality)
    print(f"sheet {out_path.name} {sheet.size}")
    return sheet


def load_pack_phase_frame(meta: dict, idx: int, plates: dict) -> np.ndarray:
    """Decode a pack phase clip frame (target truth), patch-composited."""
    if meta.get("mode") == "patch":
        nn = meta["patch"]["plate"].split("/")[-1].replace(".png", "")
        plate = plates[nn.replace("bg_", "")]
    else:
        plate = None
    return C.decode_clip_frames_at(meta, [idx], plate)[0]


def sheet_truth(kit: R.Kit, phase: str, clips: list[str], out_dir: Path):
    manifest = C.load_manifest()
    bases = {}
    for c in manifest["clips"]:
        bases.setdefault(c["id"].split("__")[0], {})[c["phase"]] = c
    plates = {p: C.load_rgb(C.PACK / f"bg_{p}.png") for p in ("day", "morning", "evening", "night")}
    rows = []
    for base in clips:
        tm = bases[base][phase]
        dm = bases[base]["day"]
        n = min(C.probe_nframes(C.PACK / dm["file"]), C.probe_nframes(C.PACK / tm["file"]))
        idx = n // 2
        day = C.decode_clip_frames_at(dm, [idx], plates["day"])[0]
        real = load_pack_phase_frame(tm, idx, plates)
        comp = kit.render_frame(base, idx, look=phase, weather="clear")
        diff = np.clip(np.abs(comp.astype(np.int16) - real.astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        rows.append([day, real, comp, diff])
        print(f"  truth {phase} {base} f{idx} mae={np.abs(comp.astype(float)-real.astype(float)).mean():.2f}")
    make_sheet(f"truth {phase}: day | real {phase} | computed {phase} | |diff| x8",
               clips, ["day", f"real {phase}", f"computed {phase}", "diff x8"],
               rows, out_dir / f"a_truth_{phase}.jpg", panel_w=320, quality=85)


def sheet_dusk_lamp(kit: R.Kit, clips: list[str], out_dir: Path):
    manifest = C.load_manifest()
    bases = {}
    for c in manifest["clips"]:
        bases.setdefault(c["id"].split("__")[0], {})[c["phase"]] = c
    rows = []
    for base in clips:
        dm = bases[base]["day"]
        n = C.probe_nframes(C.PACK / dm["file"])
        idx = n // 2
        day = C.decode_clip_frames_at(dm, [idx], kit.day_plate)[0]
        eve = kit.render_frame(base, idx, look="evening", weather="clear")
        dusk = kit.render_frame(base, idx, look="dusk", weather="clear")
        lamp = kit.render_frame(base, idx, look="lamp", weather="clear")
        rows.append([day, eve, dusk, lamp])
        print(f"  dusk/lamp {base} f{idx}")
    make_sheet("dusk and lamp looks (clear weather): day | evening | dusk | lamp",
               clips, ["day", "evening", "dusk", "lamp"], rows,
               out_dir / "b_dusk_lamp.jpg", panel_w=320, quality=85)


def sheet_blends(kit: R.Kit, out_dir: Path):
    clip = "MK-S-45"
    idx = 60
    day = list(kit.decode_frames(clip, [idx]))[0][1]
    blends = [("day", "evening"), ("evening", "dusk"), ("dusk", "lamp"), ("lamp", "night")]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for a, b in blends:
        row = [kit.render_blend(clip, idx, day, a, b, t, "clear") for t in ts]
        rows.append(row)
    make_sheet(f"blends (linear light) on {clip} f{idx}: t = 0, .25, .5, .75, 1",
               [f"{a}>{b}" for a, b in blends], ["0", "0.25", "0.5", "0.75", "1"],
               rows, out_dir / "c_blends.jpg", panel_w=220, quality=88)
    return rows


def sheet_weather(kit: R.Kit, out_dir: Path):
    clip = "MK-S-01"
    idx = 30
    day = list(kit.decode_frames(clip, [idx]))[0][1]
    weathers = ["clear", "overcast", "rain", "thunder", "snow", "fog"]
    looks = ["day", "evening", "dusk", "lamp", "night"]
    rows = []
    rows_zoom = []
    x0, y0, x1, y1 = kit.box
    for w in weathers:
        row = []
        rowz = []
        for look in looks:
            fr = kit.render_look(clip, idx, day, look, w)
            row.append(fr)
            crop = fr[y0:y1, x0:x1]
            crop = np.asarray(Image.fromarray(crop, "RGB").resize((157 * 2, 512 * 2), Image.LANCZOS))
            rowz.append(crop)
        rows.append(row)
        rows_zoom.append(rowz)
        print(f"  weather row {w}")
    make_sheet(f"window weather x look on {clip} f{idx}: day | evening | dusk | lamp | night",
               weathers, looks, rows, out_dir / "d_weather_window.jpg", panel_w=220, quality=86)
    make_sheet(f"window crop x2 (same frame) weather x look",
               weathers, looks, rows_zoom, out_dir / "d_weather_window_zoom.jpg", panel_w=160, quality=88)


def sheet_raw_weather(out_dir: Path):
    weathers = ["overcast", "rain", "thunder", "snow", "fog"]
    raw = C.BUILD / "weather_raw"
    rows = []
    for phase in ("day", "night"):
        row = []
        for w in weathers:
            p = raw / f"{w}_{phase}.png"
            im = Image.open(p).convert("RGB")
            im.save(out_dir / f"e_raw_weather_{w}_{phase}.jpg", quality=92)
            row.append(np.asarray(im))
        rows.append(row)
    make_sheet("raw weather candidates (fal-ai/nano-banana/edit, take 1, full frame 768x1344)",
               ["day", "night"], weathers, rows, out_dir / "e_raw_weather_candidates.jpg",
               panel_w=450, quality=88)


def make_videos(kit: R.Kit, out_dir: Path, only: list[str] | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)

    def wanted(name):
        return only is None or name in only

    # 1. evening > dusk > lamp
    if wanted("1"):
        t0 = time.time()
        clip = "MK-S-45"
        base, meta = kit.clip_meta(clip)
        n = meta["frames"]
        frames = []
        for idx, day in kit.decode_frames(base):
            if idx < 18:
                fr = kit.render_look(base, idx, day, "evening", "clear")
            elif idx < 58:
                fr = kit.render_blend(base, idx, day, "evening", "dusk", (idx - 18) / 40.0, "clear")
            elif idx < 72:
                fr = kit.render_look(base, idx, day, "dusk", "clear")
            elif idx < 112:
                fr = kit.render_blend(base, idx, day, "dusk", "lamp", (idx - 72) / 40.0, "clear")
            else:
                fr = kit.render_look(base, idx, day, "lamp", "clear")
            frames.append(fr)
        R.encode_mp4(frames, out_dir / "v1_evening_dusk_lamp.mp4")
        print(f"video 1 {len(frames)} frames {time.time()-t0:.1f}s")

    # 2. dog crossing the sun patch in lamp
    if wanted("2"):
        t0 = time.time()
        clip = "MK-E-04_t2"
        base, meta = kit.clip_meta(clip)
        frames = []
        for idx, day in kit.decode_frames(base):
            if 60 <= idx <= 155:
                frames.append(kit.render_look(base, idx, day, "lamp", "clear"))
            if idx > 155:
                break
        R.encode_mp4(frames, out_dir / "v2_sun_patch_lamp.mp4")
        print(f"video 2 {len(frames)} frames {time.time()-t0:.1f}s")

    # 3. dog in front of the window in rain
    if wanted("3"):
        t0 = time.time()
        clip = "MK-S-54"
        base, meta = kit.clip_meta(clip)
        frames = [kit.render_look(base, idx, day, "evening", "rain")
                  for idx, day in kit.decode_frames(base)]
        R.encode_mp4(frames, out_dir / "v3_window_rain.mp4")
        print(f"video 3 {len(frames)} frames {time.time()-t0:.1f}s")

    # 4. one patch clip in dusk
    if wanted("4"):
        t0 = time.time()
        clip = "MK-S-01"
        base, meta = kit.clip_meta(clip)
        frames = [kit.render_look(base, idx, day, "dusk", "clear")
                  for idx, day in kit.decode_frames(base)]
        R.encode_mp4(frames, out_dir / "v4_patch_dusk.mp4")
        print(f"video 4 {len(frames)} frames {time.time()-t0:.1f}s")

    # 5. one fullframe clip in dusk
    if wanted("5"):
        t0 = time.time()
        clip = "MK-S-45"
        base, meta = kit.clip_meta(clip)
        frames = [kit.render_look(base, idx, day, "dusk", "clear")
                  for idx, day in kit.decode_frames(base)]
        R.encode_mp4(frames, out_dir / "v5_fullframe_dusk.mp4")
        print(f"video 5 {len(frames)} frames {time.time()-t0:.1f}s")


def main():
    C.SHEETS.mkdir(parents=True, exist_ok=True)
    C.VIDEOS.mkdir(parents=True, exist_ok=True)
    kit = R.Kit()
    truth_clips = ["MK-S-01", "MK-S-03", "MK-S-20", "MK-S-45",
                   "MK-S-54", "MK-G-03", "MK-H-03", "MK-E-04_t2"]
    sheet_truth(kit, "evening", truth_clips, C.SHEETS)
    sheet_truth(kit, "morning", truth_clips, C.SHEETS)
    sheet_dusk_lamp(kit, ["MK-S-01", "MK-S-45", "MK-S-29", "MK-V-10",
                          "MK-S-57_t1", "MK-E-04_t2", "MK-H-03", "MK-S-54"], C.SHEETS)
    sheet_blends(kit, C.SHEETS)
    sheet_weather(kit, C.SHEETS)
    sheet_raw_weather(C.SHEETS)
    make_videos(kit, C.VIDEOS)


if __name__ == "__main__":
    main()
