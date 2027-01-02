"""Reference renderer for the PawScreen light kit (app-equivalent one-pass math).

Reads ONLY the kit files (light_kit.json + textures) and the requested day clip
file.  Never reads the pack manifest, phase plates or any other pack asset.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import model as M
from .common import W, H, FPS, REPO_ROOT, KIT_DIR, PACK, sRGB_to_linear, linear_to_sRGB

CLIPS_DIR = PACK / "clips"
LIGHTMAP_W, LIGHTMAP_H = M.LIGHTMAP_W, M.LIGHTMAP_H
BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                  dtype=np.float32)


def _bayer(h: int, w: int) -> np.ndarray:
    tile = (BAYER4 + 0.5) / 16.0 - 0.5
    return np.tile(tile, (h // 4 + 1, w // 4 + 1))[:h, :w, None].astype(np.float32)


OFF_RUG_X, OFF_RUG_Y = 332, 1000        # left of or above this: floor and armchair, not the rug
# 32 points around a pixel, radius 8, 16, 26 and 40, where black fur is looked for
FUR_RING = ((8, 0), (6, 6), (0, 8), (-6, 6), (-8, 0), (-6, -6), (0, -8), (6, -6),
            (15, 6), (6, 15), (-6, 15), (-15, 6), (-15, -6), (-6, -15), (6, -15), (15, -6),
            (18, 18), (0, 26), (-18, 18), (-26, 0), (-18, -18), (0, -26), (18, -18), (26, 0),
            (37, 15), (15, 37), (-15, 37), (-37, 15), (-37, -15), (-15, -37), (15, -37), (37, -15))


def smooth(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mean3(a: np.ndarray) -> np.ndarray:
    return cv2.blur(a, (3, 3), borderType=cv2.BORDER_REPLICATE)


class Kit:
    def __init__(self, kit_dir: Path | str = KIT_DIR):
        self.dir = Path(kit_dir)
        self.clip_dirs = [CLIPS_DIR]           # --clips: the clips of the app instead of the lab's pack
        with open(self.dir / "light_kit.json", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.w, self.h, self.fps = self.meta["canvas"]["width"], self.meta["canvas"]["height"], self.meta["canvas"]["fps"]
        self._rgba = {}
        self._lightmaps = {}
        self._tracks = {}
        self._views = {}
        box = self.meta["glass"]["mask"]["box"]
        self.box = tuple(int(v) for v in box)
        self._glass = None
        self._day_plate = None
        self._night_plate = None
        self._sun = None
        self._lit_plates = {}
        self._edge = None
        self._edge_delta = {}

    # ---------- texture loading (all under kit dir) ----------
    def _read_image(self, rel: str) -> np.ndarray:
        path = self.dir / rel
        if not path.resolve().is_relative_to(self.dir.resolve()):
            raise ValueError(f"texture escapes kit: {rel}")
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

    @property
    def glass(self) -> np.ndarray:
        if self._glass is None:
            rel = self.meta["glass"]["mask"]["file"]
            self._glass = np.asarray(Image.open(self.dir / rel).convert("L"), dtype=np.uint8)
        return self._glass

    @property
    def day_plate(self) -> np.ndarray:
        if self._day_plate is None:
            self._day_plate = self._read_image("textures/day_plate.png")
        return self._day_plate

    @property
    def night_plate(self) -> np.ndarray:
        if self._night_plate is None:
            self._night_plate = self._read_image(self.meta["looks"]["night"]["texture"])
        return self._night_plate

    def lightmap(self, name: str) -> np.ndarray:
        if name not in self._lightmaps:
            meta = self.meta["light_maps"][name]
            code = self._read_image(meta["file"])
            enc = meta["encoding"]
            arr = np.asarray(enc["offset"], np.float32) + code.astype(np.float32) / 255.0 * np.asarray(enc["scale"], np.float32)
            self._lightmaps[name] = arr.astype(np.float32)
        return self._lightmaps[name]

    @property
    def sun_map(self) -> np.ndarray:
        if self._sun is None:
            meta = self.meta["sun_map"]
            code = self._read_image(meta["file"])
            enc = meta["encoding"]
            self._sun = (np.asarray(enc["offset"], np.float32) + code.astype(np.float32) / 255.0 * np.asarray(enc["scale"], np.float32)).astype(np.float32)
        return self._sun

    @property
    def moon_map(self) -> np.ndarray:
        if "moon" not in self._views:
            self._views["moon"] = self._read_image(self.meta["moon_map"]["file"]).astype(np.float32) / 255.0
        return self._views["moon"]

    def view(self, name: str) -> np.ndarray:
        if name not in self._views:
            meta = self.meta["glass"]["views"][name]
            self._views[name] = self._read_image(meta["file"])
        return self._views[name]

    def _track_frame(self, rel: str, frame_index: int) -> np.ndarray:
        if rel not in self._tracks:
            data = (self.dir / rel).read_bytes()
            if data[:4] != b"POCC":
                raise ValueError("bad track")
            ver, w, h, n, flags, _ = struct.unpack("<BBHHHH", data[4:14])
            if ver not in (2, 3):
                raise ValueError(f"track version {ver}, expected 2 or 3")
            w = flags if ver == 3 else w           # a sun track is wider than one byte can say
            raw = np.frombuffer(zlib.decompress(data[14:]), dtype=np.uint8).reshape(n, -1)
            self._tracks[rel] = np.bitwise_xor.accumulate(raw, axis=0).reshape(n, h, w)
        tr = self._tracks[rel]
        return tr[min(max(0, int(frame_index)), tr.shape[0] - 1)]

    def occlusion(self, clip_id: str, frame_index: int) -> np.ndarray | None:
        """Dog matte 0..1 for the glass box, or None when the clip has no track."""
        meta = self.meta["clips"][clip_id].get("occlusion")
        if not meta:
            return None
        rel = meta if isinstance(meta, str) else meta["file"]
        return self._track_frame(rel, frame_index).astype(np.float32) / 255.0

    def sun_levels(self, clip_id: str | None, frame_index: int) -> np.ndarray | int:
        """Dog in front of the sun spots: 0 room, 128 look at the pixel, 255 dog (sun_tracks.py)."""
        if clip_id is None or clip_id not in self.meta["clips"]:
            return 128
        spec = self.meta["sun_tracks"]
        meta = spec["tracks"].get(clip_id)
        if not meta:
            return 0
        x0, y0, x1, y1 = spec["box"]
        out = np.zeros((H, W), np.uint8)
        s = int(spec["scale"])
        out[y0:y1, x0:x1] = self._track_frame(meta["file"], frame_index).repeat(s, 0).repeat(s, 1)
        return out

    # ---------- day clip I/O ----------
    def clip_meta(self, clip: str) -> tuple[str, dict]:
        if clip in self.meta["clips"]:
            return clip, self.meta["clips"][clip]
        base = Path(clip).stem
        if base in self.meta["clips"]:
            return base, self.meta["clips"][base]
        raise KeyError(f"unknown day clip {clip}")

    def clip_path(self, base: str) -> Path:
        name = self.meta["clips"][base]["file"]
        found = [d / name for d in self.clip_dirs if (d / name).is_file()]
        if not found:
            raise FileNotFoundError(f"{name} is in none of {[str(d) for d in self.clip_dirs]}")
        return found[0]

    def decode_frames(self, base: str, indices: list[int] | None = None):
        """Yield (frame_index, composited RGB uint8 720x1280)."""
        meta = self.meta["clips"][base]
        path = self.clip_path(base)
        ispatch = meta["mode"] == "patch"
        if ispatch:
            x0, y0, x1, y1 = meta["patch"]["rect"]
            w, h = x1 - x0, y1 - y0
        else:
            w, h = W, H
        vf = "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24"
        if indices is not None:
            sel = "+".join(f"eq(n\\,{int(i)})" for i in sorted(set(int(i) for i in indices)))
            vf = f"select='{sel}'," + vf
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        nbytes = w * h * 3
        want = sorted(set(int(i) for i in indices)) if indices is not None else None
        k = 0
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                fr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                idx = want[k] if want is not None else k
                k += 1
                if ispatch:
                    yield idx, self._composite_patch(fr, meta)
                else:
                    yield idx, fr
        finally:
            proc.stdout.close()
            proc.wait()

    def _composite_patch(self, frame: np.ndarray, meta: dict) -> np.ndarray:
        x0, y0, x1, y1 = meta["patch"]["rect"]
        feather = int(meta["patch"].get("feather", 0))
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        inf = 1e9
        dx0 = xs - x0 if x0 > 0 else inf
        dx1 = (x1 - 1) - xs if x1 < W else inf
        dy0 = ys - y0 if y0 > 0 else inf
        dy1 = (y1 - 1) - ys if y1 < H else inf
        d = np.minimum(np.minimum(dx0, dx1), np.minimum(dy0, dy1))
        t = np.clip(d / max(1, feather), 0.0, 1.0)
        a = (t * t * (3.0 - 2.0 * t))[..., None]
        out = self.day_plate.copy()
        base = self.day_plate[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(np.rint(base * (1.0 - a) + frame.astype(np.float32) * a), 0, 255).astype(np.uint8)
        return out

    # ---------- weather views ----------
    def atlas(self, weather: str, part: str) -> np.ndarray:
        meta = self.meta["weathers"][weather]["atlases"][part]
        if meta["file"] not in self._views:
            a, w, h, c = self._read_image(meta["file"]), meta["width"], meta["height"], meta["columns"]
            self._views[meta["file"]] = np.stack([a[(i // c) * h:(i // c + 1) * h, (i % c) * w:(i % c + 1) * w]
                                                  for i in range(meta["frames"])])
        return self._views[meta["file"]]

    def weather_view(self, weather: str, look_name: str, seconds: float = 0.0, flash: float = 0.0) -> np.ndarray:
        if weather == "clear":
            return self.view(self.meta["looks"][look_name]["glass_view"])
        rule = self.meta["weather_view_rule"][look_name]
        frames = self.atlas(weather, rule["atlas"])
        pos = (seconds * self.meta["weathers"][weather]["atlases"][rule["atlas"]]["fps"]) % len(frames)
        i = int(pos)
        t = pos - i
        v = frames[i].astype(np.float32)
        if t > 1e-4 and self.meta["weathers"][weather]["atlases"][rule["atlas"]]["fps"] < self.fps:
            v = v * (1 - t) + frames[(i + 1) % len(frames)] * t
        v = v * np.asarray(rule["gain"], np.float32)
        if flash > 0:
            f = self.meta["weathers"][weather]["flash"]
            v = v * (1 + flash * f["view_gain"]) + flash * np.asarray(f["view_add"], np.float32)
        return np.clip(np.rint(v), 0, 255).astype(np.uint8)

    def room(self, weather: str, look_name: str) -> dict:
        w = self.meta["weathers"][weather]
        key = {"evening": "room_evening", "night": "room_night", "dusk": "room_lamp", "lamp": "room_lamp"}.get(look_name)
        return (w.get(key) if key else None) or w["room"]

    # ---------- shader math ----------
    @property
    def edge(self) -> dict | None:
        """Clean window frame (SHADER.md 4a): colour fix and sky-lit surfaces, or None."""
        if self._edge is None and "window_edge" in self.meta:
            e = self.meta["window_edge"]
            fix = self._read_image(e["fix"]).astype(np.int16) - int(e["fix_zero"])
            light = np.asarray(Image.open(self.dir / e["light"]).convert("L"), np.float32) / 255.0
            x0, y0, x1, y1 = e["box"]
            plate = self.day_plate.copy()
            plate[y0:y1, x0:x1] = np.clip(plate[y0:y1, x0:x1].astype(np.int16) + fix, 0, 255).astype(np.uint8)
            self._edge = {"box": e["box"], "plate": plate, "light": light}
        return self._edge

    def edge_delta(self, look_name: str, weather: str) -> np.ndarray:
        """What the clean frame adds to the lit room inside the window_edge box."""
        key = (look_name, weather)
        if key not in self._edge_delta:
            e = self.meta["window_edge"]
            look, room = self.meta["looks"][look_name], self.room(weather, look_name)
            x0, y0, x1, y1 = e["box"]
            k = float(e["light_gain"][weather]) if look_name in e["light_looks"] else 1.0
            clean = self._light(self.edge["plate"], look, room, 0)[y0:y1, x0:x1]
            clean = clean * (1.0 + self.edge["light"][..., None] * (k - 1.0))
            self._edge_delta[key] = clean - self.lit_plate(look_name, weather)[y0:y1, x0:x1]
        return self._edge_delta[key]

    def dog_mask(self, day: np.ndarray, threshold: int | None = None, close: int | None = None) -> np.ndarray:
        dm = self.meta["glass"]["dog_mask"]
        thr = int(dm["threshold"] if threshold is None else threshold)
        rad = int(dm["close_radius"] if close is None else close)
        diff = np.max(np.abs(day.astype(np.int16) - self.day_plate.astype(np.int16)), axis=2)
        m = diff > thr
        if rad > 0:
            m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=rad) > 0
        return m

    def dog_matte(self, clip_id: str, frame_index: int, day: np.ndarray) -> np.ndarray:
        """Dog matte 0..1 inside the glass box.  No track = the scan found no dog there;
        the difference from the plate would only be video noise at the pane edges."""
        x0, y0, x1, y1 = self.box
        track = self.occlusion(clip_id, frame_index)
        if track is not None:
            return track
        return np.zeros((y1 - y0, x1 - x0), np.float32)

    def _composite_glass(self, rgb: np.ndarray, view: np.ndarray, matte: np.ndarray | None = None,
                         plate: np.ndarray | None = None, raw: np.ndarray | None = None) -> np.ndarray:
        """Exchange the view.  With a matte, the share of the old view in a soft
        edge pixel is taken out first (plate = day plate in the same light)."""
        x0, y0, x1, y1 = self.box
        g = self.glass[y0:y1, x0:x1, None].astype(np.float32) / 255.0
        raw = rgb if raw is None else raw
        old = raw[y0:y1, x0:x1].astype(np.float32)
        room = rgb[y0:y1, x0:x1].astype(np.float32)
        new = view.astype(np.float32)
        if matte is not None:
            m = matte[..., None]
            dog = np.clip(old - (1.0 - m) * plate[y0:y1, x0:x1], 0.0, 255.0 * m)
            new = dog + (1.0 - m) * new
        out = rgb.astype(np.float32).copy()
        out[y0:y1, x0:x1] = room + g * (new - room)
        return out

    def remove_sun(self, day: np.ndarray, strength: float, moon: bool = False,
                   levels: np.ndarray | int = 128) -> np.ndarray:
        """Take the direct sun off the room, not off the dog.

        A room pixel in the patch is the plate, or the plate partly in his shadow:
        plate * ratio^t with t = 0 (sun) .. 1 (shade).  Such a pixel gets only the
        missing part, day * ratio^(1-t), so his shadow leaves no edge.  Where the
        dog is on the rug, where he runs through the large patch, comes from the
        sun track of the clip (levels, see sun_levels); in the small spots beside
        it, and by night, where he only sleeps, from the colours."""
        p = self.meta["sun_map"]["dog_weight"]
        lo, hi = p["smoothstep"]
        out = day.copy()
        sun = self.moon_map if moon else self.sun_map
        sel = sun.min(axis=2) < float(p["area_max_ratio"])
        base = self.night_plate if moon else self.day_plate
        d = day[sel].astype(np.float32)
        ratio, plate = sun[sel], base[sel].astype(np.float32)
        lw = np.array([0.299, 0.587, 0.114], np.float32)
        ly, lp, ln = d @ lw + 1.0, plate @ lw + 1.0, (plate * ratio) @ lw + 1.0
        t = np.clip(np.log(ly / lp) / np.minimum(np.log(ln / lp), -0.02), 0.0, 1.0)[:, None]
        unlike = np.abs(d - plate * np.power(ratio, t)).max(1)
        resid = np.zeros(day.shape[:2], np.float32)
        resid[sel] = unlike
        change = np.zeros(day.shape[:2], np.float32)
        change[sel] = np.abs(d - plate).max(1)
        near = mean3(resid)[sel]
        w = p["dog_keep"] * smooth(lo, hi, near)
        if moon:
            w = np.maximum(w, self.night_dog(day, sel, near, mean3(change)[sel]))
        else:
            ys, xs = np.nonzero(sel)
            w = np.where((xs < OFF_RUG_X) | (ys < OFF_RUG_Y),
                         np.maximum(w, self.dog_beside_rug(day, sel, mean3(change)[sel])),
                         self.dog_on_rug(d, plate, sel, unlike, levels))
        res = d * np.power(ratio, strength * (1.0 - t) * (1.0 - w[:, None]))
        out[sel] = np.clip(np.rint(res), 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def dog_beside_rug(day: np.ndarray, sel: np.ndarray, change: np.ndarray) -> np.ndarray:
        """0..1: tan or neutral (tag, eyes) with black fur near it.  The spots on floor and
        armchair are small and he stands in front of them; his tan fur has the colour
        of half-shaded wood, so the shade alone would take him for the floor."""
        ys, xs = np.nonzero(sel)
        m = mean3(day.astype(np.float32))[sel]
        r, g, b = m[:, 0], m[:, 1], m[:, 2]
        lum = m @ np.array([0.299, 0.587, 0.114], np.float32)
        gr, br = g / np.maximum(r, 1.0), b / np.maximum(r, 1.0)
        tan = (1.0 - smooth(0.72, 0.80, gr)) * (1.0 - smooth(0.48, 0.58, br)) * smooth(55.0, 65.0, r)
        colour = np.maximum(tan * smooth(6.0, 16.0, change), smooth(0.80, 0.86, br) * smooth(55.0, 65.0, lum))
        black = day.max(2) < 62
        near = np.zeros(len(xs), np.float32)
        for dx, dy in FUR_RING:
            near += black[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)]
        return colour * smooth(0.0, 0.0625, near / len(FUR_RING))

    @staticmethod
    def dog_on_rug(d: np.ndarray, plate: np.ndarray, sel: np.ndarray, unlike: np.ndarray,
                   levels: np.ndarray | int) -> np.ndarray:
        """1 = dog, 0 = room.  The track answers for nearly all pixels; at his edge,
        where a frame number can be off by one, the pixel itself decides.  Black fur
        needs no decision: it is darker than any shade and stays as it is."""
        lw = np.array([0.299, 0.587, 0.114], np.float32)
        lum = d @ lw
        # his soft shadow is grey, not only the colour of the shade
        scale = np.clip((lum + 1.0) / (plate @ lw + 1.0), 0.5, 1.06)[:, None]
        unlike = np.minimum(unlike, np.abs(d - plate * scale).max(1))
        br = d[:, 2] / np.maximum(d[:, 0], 1.0)
        fur = 1.0 - smooth(0.50, 0.60, br)
        pale = smooth(0.90, 0.97, br) * smooth(90.0, 120.0, lum)
        w = smooth(18.0, 34.0, unlike) * np.maximum(fur, pale)        # what is cream is the sun on the rug
        level = levels[sel] if isinstance(levels, np.ndarray) else np.full(len(w), levels, np.uint8)
        return np.where(level > 191, 1.0, np.where(level < 64, 0.0, w)).astype(np.float32)

    @staticmethod
    def night_dog(day: np.ndarray, sel: np.ndarray, resid: np.ndarray, change: np.ndarray) -> np.ndarray:
        """0..1: a pixel of the moonlight has a colour of the dog: anything that is not blue."""
        ys, xs = np.nonzero(sel)
        m = mean3(day.astype(np.float32))[sel]
        r, b = m[:, 0], m[:, 2]
        lum = m @ np.array([0.299, 0.587, 0.114], np.float32)
        blue = (b + 1.0) / (r + 1.0)
        moonlit = smooth(1.22, 1.34, blue) * smooth(80.0, 110.0, lum)
        floor = np.maximum(smooth(5.0, 14.0, change) * (1.0 - moonlit), 1.0 - smooth(1.10, 1.22, blue))
        warm = smooth(1.05, 1.30, r / np.maximum(b, 1.0)) * smooth(35.0, 45.0, r) * smooth(3.0, 10.0, resid)
        # the armchair is not blue; he sleeps on the cushion
        return np.where(ys < OFF_RUG_Y, 0.0, np.where(xs < OFF_RUG_X, floor, warm))

    def _light(self, day: np.ndarray, look: dict, room: dict, levels: np.ndarray | int) -> np.ndarray:
        """sun removal -> LUT -> matrix+offset -> lightmap -> weather saturation and gain."""
        plate_look = look["type"] == "plate"
        sun_k = max(float(look.get("sun_weight", 0.0)), float(room.get("sun_attenuation", 0.0)))
        src = self.remove_sun(day, sun_k, moon=plate_look, levels=levels) if sun_k > 0 else day
        if look["type"] != "look":
            rgb = src.astype(np.float32)
        else:
            luts = np.asarray(look["tone_curves"], dtype=np.float32)
            cur = np.empty((H, W, 3), dtype=np.float32)
            for c in range(3):
                cur[..., c] = luts[c][src[..., c]]
            rgb = cur @ np.asarray(look["matrix"], dtype=np.float32).T + np.asarray(look["offset"], dtype=np.float32)
            rgb = rgb * M.upsample_lightmap(self.lightmap(look["light_map"]))
        sat = float(room.get("saturation", 1.0))
        if sat != 1.0:
            y = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
            rgb = y + (rgb - y) * sat
        return np.clip(rgb * np.asarray(room["gain"], np.float32), 0.0, 255.0)

    def lit_plate(self, look_name: str, weather: str) -> np.ndarray:
        """The empty day room in this light: what a half-covered edge pixel holds."""
        key = (look_name, weather)
        if key not in self._lit_plates:
            look = self.meta["looks"][look_name]
            self._lit_plates[key] = self._light(self.night_plate if look["type"] == "plate" else self.day_plate, look,
                                                self.room(weather, look_name), 0)
        return self._lit_plates[key]

    def _look_float(self, clip_id: str, frame_index: int, day: np.ndarray, look_name: str,
                    weather: str, seconds: float = 0.0, flash: float = 0.0) -> tuple[np.ndarray, bool]:
        look = self.meta["looks"][look_name]
        ltype = look["type"]
        if weather == "clear" and ltype != "look":
            return (day if ltype == "identity" else self.night_plate).astype(np.float32).copy(), False
        rgb = self._light(day, look, self.room(weather, look_name), self.sun_levels(clip_id, frame_index))
        if ltype == "plate":
            x0, y0, x1, y1 = self.box
            matte = (np.max(cv2.absdiff(day, self.night_plate), axis=2)[y0:y1, x0:x1] > 40).astype(np.float32)
        else:
            matte = self.dog_matte(clip_id, frame_index, day)
        raw = rgb
        if ltype != "plate" and self.edge is not None:
            ex0, ey0, ex1, ey1 = self.edge["box"]
            lo, hi = self.meta["window_edge"]["matte_outside"]
            diff = np.max(cv2.absdiff(day, self.day_plate), axis=2).astype(np.float32)
            full = np.clip((diff - lo) / (hi - lo), 0.0, 1.0)      # beside the glass box: no track there
            bx0, by0, bx1, by1 = self.box
            full[by0:by1, bx0:bx1] = matte
            rgb = raw.copy()
            rgb[ey0:ey1, ex0:ex1] += (1.0 - full[ey0:ey1, ex0:ex1, None]) * self.edge_delta(look_name, weather)
        rgb = self._composite_glass(rgb, self.weather_view(weather, look_name, seconds, flash), matte,
                                    self.lit_plate(look_name, weather), raw)
        if flash > 0:
            rgb = rgb * (1 + flash * self.meta["weathers"][weather]["flash"]["room_gain"])
        return np.clip(rgb, 0.0, 255.0), bool(look.get("dither", False)) or weather != "clear"

    def render_look(self, clip_id: str, frame_index: int, day: np.ndarray, look_name: str,
                    weather: str, seconds: float = 0.0, flash: float = 0.0) -> np.ndarray:
        """For look `night` with a weather, `day` is the frame of a night clip (or night_plate)."""
        rgb, dither = self._look_float(clip_id, frame_index, day, look_name, weather, seconds, flash)
        if dither:
            rgb = rgb + _bayer(H, W)
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    def render_blend(self, clip_id: str, frame_index: int, day: np.ndarray, look_a: str,
                     look_b: str, t: float, weather: str) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        if t <= 0.0:
            return self.render_look(clip_id, frame_index, day, look_a, weather)
        if t >= 1.0:
            return self.render_look(clip_id, frame_index, day, look_b, weather)
        a = self.render_look(clip_id, frame_index, day, look_a, weather).astype(np.float32) / 255.0
        b = self.render_look(clip_id, frame_index, day, look_b, weather).astype(np.float32) / 255.0
        lin = sRGB_to_linear(a) * (1.0 - t) + sRGB_to_linear(b) * t
        out = linear_to_sRGB(lin)
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

    def render_frame(self, clip: str, frame_index: int, look: str | None = None,
                     blend: tuple[str, str] | None = None, t: float = 0.0,
                     weather: str = "clear") -> np.ndarray:
        base, meta = self.clip_meta(clip)
        if base in ("MK-V-14",):
            raise ValueError("forbidden clip")
        if not (0 <= frame_index < meta.get("frames", 0) or meta.get("frames", 0) == 0):
            raise ValueError(f"frame {frame_index} out of range for {base}")
        frames = list(self.decode_frames(base, [frame_index]))
        if not frames:
            raise RuntimeError(f"could not decode frame {frame_index} of {base}")
        day = frames[0][1]
        if blend is not None:
            return self.render_blend(base, frame_index, day, blend[0], blend[1], t, weather)
        return self.render_look(base, frame_index, day, look or "day", weather)

    def iter_rendered(self, clip: str, look: str | None = None, blend: tuple[str, str] | None = None,
                      t_fn=None, weather: str = "clear"):
        base, meta = self.clip_meta(clip)
        if base in ("MK-V-14",):
            raise ValueError("forbidden clip")
        for idx, day in self.decode_frames(base):
            if blend is not None:
                t = float(t_fn(idx)) if t_fn is not None else 0.0
                yield idx, self.render_blend(base, idx, day, blend[0], blend[1], t, weather)
            else:
                yield idx, self.render_look(base, idx, day, look or "day", weather)


def encode_mp4(frames, out_path: Path | str, w: int = W, h: int = H, fps: int = FPS):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"encode failed: {out_path}")


def format_blend(spec: str) -> tuple[str, str]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("blend must be A,B")
    return parts[0], parts[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="PawScreen light kit reference renderer")
    ap.add_argument("--clip", required=True, help="day clip id (e.g. MK-S-01) or file name")
    ap.add_argument("--time", type=float, default=None, help="time in seconds for a single frame")
    ap.add_argument("--look", default=None, help="day|morning|evening|dusk|lamp|night")
    ap.add_argument("--blend", type=format_blend, default=None, help="A,B look names")
    ap.add_argument("--t", type=float, default=0.0, help="blend value 0..1")
    ap.add_argument("--weather", default="clear", choices=list(WEATHER_NAMES))
    ap.add_argument("--frame", default=None, help="720x1280 PNG to light instead of a decoded clip frame (day frame, or a night frame for --look night)")
    ap.add_argument("--frame-index", type=int, default=0, help="with --frame: clip frame number for the dog matte")
    ap.add_argument("--seconds", type=float, default=0.0, help="weather clock")
    ap.add_argument("--flash", type=float, default=0.0, help="thunder flash 0..1")
    ap.add_argument("--out", required=True, help="output .png (frame) or .mp4 (whole clip)")
    ap.add_argument("--kit", default=str(KIT_DIR))
    ap.add_argument("--clips", action="append", default=None, help="folder with the day clips (repeatable); default: the lab's pack")
    args = ap.parse_args(argv)
    if args.look is None and args.blend is None:
        ap.error("give --look or --blend")
    if args.look is not None and args.blend is not None:
        ap.error("give either --look or --blend")
    kit = Kit(args.kit)
    if args.clips:
        kit.clip_dirs = [Path(d) for d in args.clips]
    out = Path(args.out)
    if args.frame:
        if args.look is None:
            ap.error("--frame needs --look")
        frame = np.asarray(Image.open(args.frame).convert("RGB"), dtype=np.uint8)
        fr = kit.render_look(Path(args.clip).stem, args.frame_index, frame, args.look, args.weather, args.seconds, args.flash)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr, "RGB").save(out)
        print(f"wrote {out}")
        return
    base, meta = kit.clip_meta(args.clip)
    if out.suffix.lower() == ".mp4":
        def t_fn(idx):
            return args.t
        frames = (fr for _, fr in kit.iter_rendered(base, look=args.look, blend=args.blend,
                                                    t_fn=t_fn if args.blend else None, weather=args.weather))
        encode_mp4(frames, out)
        print(f"wrote {out}")
    else:
        if args.time is None:
            ap.error("--time is required for a single frame output")
        idx = int(round(args.time * kit.fps))
        idx = max(0, min(idx, max(0, meta.get("frames", 1) - 1)))
        fr = kit.render_frame(base, idx, look=args.look, blend=args.blend, t=args.t, weather=args.weather)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr, "RGB").save(out)
        print(f"wrote {out} (frame {idx})")


WEATHER_NAMES = ["clear", "overcast", "rain", "thunder", "snow", "fog"]

if __name__ == "__main__":
    main()
