#!/usr/bin/env python3
"""Review videos, pass 2: the light and the weather the phone draws, for the clips
where Mikki touches the sun on the rug or the window.

Four windows from the day file: day overcast, day rain, dusk, lamp. The pictures come
from light_kit/render.py, which is the reference of the app; only work that is the same
for all windows of a frame is done once (see Fast).

  python3 render_pass2.py <base pack> <plus pack> <out dir> [--shard i/n] [--budget seconds] [--only id,id] [--check]
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from light_kit import render as RR  # noqa: E402

W, H, FPS = 720, 1280, 24
VIEWS = [("day", "overcast"), ("day", "rain"), ("dusk", "clear"), ("lamp", "clear")]


def old_ffmpeg():
    """ffmpeg before 5.1 has no -fps_mode; the same switch is called -vsync there."""
    if "fps_mode" in subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout:
        return
    real = subprocess.Popen

    class Popen(real):
        def __init__(self, cmd, *a, **k):
            if isinstance(cmd, list) and "-fps_mode" in cmd:
                i = cmd.index("-fps_mode")
                cmd = cmd[:i] + ["-vsync", "0"] + cmd[i + 2:]
            super().__init__(cmd, *a, **k)
    RR.subprocess.Popen = Popen


class Fast(RR.Kit):
    """Same pictures as Kit; the choice dog / room and the light maps are kept between windows."""

    def __init__(self, kit_dir, folders):
        super().__init__(kit_dir)
        self.folders = [Path(f) for f in folders]
        self._sel = self._frame = None
        up = RR.M.upsample_lightmap
        maps = {}

        def once(small):
            key = small.tobytes()
            if key not in maps:
                maps[key] = up(small)
            return maps[key]
        RR.M.upsample_lightmap = once

    def clip_path(self, base):
        for f in self.folders:
            p = f / "clips" / self.meta["clips"][base]["file"]
            if p.exists():
                return p
        raise FileNotFoundError(base)

    def remove_sun(self, day, strength, moon=False, levels=128):
        if moon:
            return super().remove_sun(day, strength, moon, levels)
        p = self.meta["sun_map"]["dog_weight"]
        lo, hi = p["smoothstep"]
        if self._sel is None:
            sel = self.sun_map.min(axis=2) < float(p["area_max_ratio"])
            ys, xs = np.nonzero(sel)
            self._sel = (sel, ys, xs, self.sun_map[sel])
        sel, ys, xs, ratio = self._sel
        key = (id(day), id(levels) if isinstance(levels, np.ndarray) else levels)
        if self._frame is None or self._frame[0] != key:
            d = day[sel].astype(np.float32)
            plate = self.day_plate[sel].astype(np.float32)
            lw = np.array([0.299, 0.587, 0.114], np.float32)
            ly, lp, ln = d @ lw + 1.0, plate @ lw + 1.0, (plate * ratio) @ lw + 1.0
            t = np.clip(np.log(ly / lp) / np.minimum(np.log(ln / lp), -0.02), 0.0, 1.0)[:, None]
            unlike = np.abs(d - plate * np.power(ratio, t)).max(1)
            resid = np.zeros(day.shape[:2], np.float32); resid[sel] = unlike
            change = np.zeros(day.shape[:2], np.float32); change[sel] = np.abs(d - plate).max(1)
            near = RR.mean3(resid)[sel]
            w = p["dog_keep"] * RR.smooth(lo, hi, near)
            w = np.where((xs < RR.OFF_RUG_X) | (ys < RR.OFF_RUG_Y),
                         np.maximum(w, self.dog_beside_rug(day, sel, RR.mean3(change)[sel])),
                         self.dog_on_rug(d, plate, sel, unlike, levels))
            self._frame = (key, day, levels, d, t, w)
        _, _, _, d, t, w = self._frame
        out = day.copy()
        res = d * np.power(ratio, strength * (1.0 - t) * (1.0 - w[:, None]))
        out[sel] = np.clip(np.rint(res), 0, 255).astype(np.uint8)
        return out

    def sun_levels(self, clip_id, frame_index):
        if getattr(self, "_lv", (None,))[0] != (clip_id, frame_index):
            self._lv = ((clip_id, frame_index), super().sun_levels(clip_id, frame_index))
        return self._lv[1]


def wanted(kit):
    ids = set(kit.meta["sun_tracks"]["tracks"])
    for base, m in kit.meta["clips"].items():
        if m.get("occlusion"):
            ids.add(base)
    have = []
    for b in sorted(ids):
        try:
            kit.clip_path(b); have.append(b)
        except (FileNotFoundError, KeyError):
            pass
    return have


def render(kit, clip, out, crf=19):
    tmp = out.with_suffix(".tmp.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * len(VIEWS)}x{H}", "-r", str(FPS),
                            "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", "12", "-bf", "0", "-threads", "1", "-colorspace", "bt709",
                            "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    n, thumb = 0, None
    for i, day in kit.decode_frames(clip):
        row = np.hstack([kit.render_look(clip, i, day, look, weather, i / FPS) for look, weather in VIEWS])[..., ::-1]
        if i == 60:
            thumb = row
        enc.stdin.write(row.tobytes()); n += 1
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    os.replace(tmp, out)
    cv2.imwrite(str(out.with_suffix(".jpg")), cv2.resize(thumb, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), [1, 88])
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("plus"); ap.add_argument("out")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--only", default=""); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    old_ffmpeg()
    kit = Fast(Path(a.base) / "light", [a.base, a.plus])
    clips = [c for c in wanted(kit) if not a.only or c in a.only.split(",")]
    if a.check:                                                                     # Fast must equal Kit
        ref = RR.Kit(Path(a.base) / "light"); ref.clip_path = kit.clip_path
        for c in clips:
            for i, day in kit.decode_frames(c, [0, 50, 100]):
                for look, weather in VIEWS:
                    d = np.abs(kit.render_look(c, i, day, look, weather, 1).astype(int) - ref.render_look(c, i, day, look, weather, 1)).max()
                    assert d == 0, (c, i, look, weather, d)
        print("same pictures:", len(clips), "clips"); sys.exit()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    k, m = map(int, a.shard.split("/"))
    t0, rate = time.time(), 0.0
    todo = clips[k::m]
    for c in todo:
        mp4, meta = out / f"{c}.mp4", out / f"{c}.json"
        if mp4.exists() and meta.exists():
            continue
        frames = kit.meta["clips"][c].get("frames") or 289
        if rate and time.time() - t0 + frames * rate * 1.1 > a.budget:
            continue                                                                # a shorter one may still fit
        s = time.time(); n = render(kit, c, mp4); rate = max(rate, (time.time() - s) / n)
        meta.write_text(json.dumps({"id": c, "frames": n, "views": VIEWS}))
        print(c, n, f"{time.time() - s:.0f}s", mp4.stat().st_size // 1024, "KB", flush=True)
    print("left", sum(not (out / f"{c}.json").exists() for c in todo))
