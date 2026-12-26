"""Unit tests for the PawScreen light kit (out/light_kit/mikki_v1).

Run from the repo root:
  python -m unittest discover -s scripts/light_kit/tests -v
"""
import builtins
import csv
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
ROOT = SCRIPTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.light_kit import common as C
from scripts.light_kit import model as M
from scripts.light_kit import render as R
from scripts.light_kit import glass_matte as GM
from scripts.light_kit import scan_occlusion as S


class LightKitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = R.Kit(C.KIT_DIR)
        cls.manifest = C.load_manifest()
        cls.bases = {}
        for c in cls.manifest["clips"]:
            cls.bases.setdefault(c["id"].split("__")[0], {})[c["phase"]] = c
        cls._frame_cache = {}

    def day_frame(self, clip, idx):
        key = (clip, idx)
        if key not in self._frame_cache:
            self._frame_cache[key] = list(self.kit.decode_frames(clip, [idx]))[0][1]
        return self._frame_cache[key]

    # ---- Part 1 / kit mask ----
    def test_mask_bounds_and_panes_only(self):
        m = self.kit.glass
        self.assertEqual(m.shape, (1280, 720))
        self.assertEqual(m.dtype, np.uint8)
        ys, xs = np.where(m > 0)
        self.assertGreater(int((m > 0).sum()), 40000)
        self.assertLess(int((m > 0).sum()), 65000)
        # within the documented window box (about x30-188 y388-894)
        self.assertGreaterEqual(xs.min(), 20)
        self.assertLessEqual(xs.max(), 195)
        self.assertGreaterEqual(ys.min(), 380)
        self.assertLessEqual(ys.max(), 900)
        # anti-aliased: intermediate alpha values exist
        vals = np.unique(m)
        self.assertTrue(any(0 < v < 255 for v in vals))
        self.assertEqual(int(vals[0]), 0)
        self.assertEqual(int(vals[-1]), 255)
        # frame / mullion / transom samples are exactly zero, pane samples full
        for x, y in [(2, 2), (98, 600), (100, 600), (187, 600), (100, 388), (60, 575), (60, 885)]:
            self.assertEqual(int(m[y, x]), 0, f"frame pixel ({x},{y}) not zero")
        for x, y in [(60, 600), (140, 600), (60, 720), (140, 720)]:
            self.assertGreater(int(m[y, x]), 220, f"pane pixel ({x},{y}) too low")
        # all four plates: mask sits on view content, not dark frame
        for phase in ("day", "morning", "evening", "night"):
            plate = C.load_rgb(C.PACK / f"bg_{phase}.png").astype(np.float32)
            lum = plate.mean(axis=2)
            core = m > 128
            if phase != "night":
                self.assertGreater(float(lum[core].mean()), 120.0)
            else:
                self.assertLess(float(lum[core].mean()), 120.0)

    def test_occlusion_tracks_size_and_stability(self):
        tracks = self.kit.meta["glass"]["occlusion_tracks"]
        self.assertGreaterEqual(len(tracks), 5)
        total = 0
        for cid, meta in tracks.items():
            data = (C.KIT_DIR / meta["file"]).read_bytes()
            total += len(data)
            self.assertEqual(data[:4], b"POCC")
            masks = GM.decode(data)
            self.assertEqual(masks.shape, (meta["frames"], meta["height"], meta["width"]))
            clip_frames = self.kit.meta["clips"][cid]["frames"]
            self.assertEqual(meta["frames"], clip_frames)
            self.assertTrue(bool((masks % 17 == 0).all()), f"{cid} matte steps")
            # no pixel is solid dog for one single frame
            on, off = masks > 230, masks < 26
            for i in range(1, masks.shape[0] - 1):
                flips = int(np.count_nonzero(off[i - 1] & on[i] & off[i + 1]))
                self.assertLessEqual(flips, 40, f"{cid} frame {i} track flicker")
        self.assertLess(total, 800_000)

    # ---- Part 2 / look math ----
    def test_no_nan_or_clipping(self):
        day = self.day_frame("MK-S-01", 30)
        for weather in ("clear", "rain", "fog", "snow", "thunder", "overcast"):
            for look in ("day", "morning", "evening", "dusk", "lamp", "night"):
                rgb, _ = self.kit._look_float("MK-S-01", 30, day, look, weather)
                self.assertTrue(np.isfinite(rgb).all(), f"NaN in {look}/{weather}")
                self.assertGreaterEqual(float(rgb.min()), 0.0)
                self.assertLessEqual(float(rgb.max()), 255.0)
                out = self.kit.render_look("MK-S-01", 30, day, look, weather)
                self.assertEqual(out.shape, (1280, 720, 3))
                self.assertEqual(out.dtype, np.uint8)
                # not fully crushed to black or blown to white
                if look == "lamp":
                    self.assertLess(float((out == 0).mean()), 0.02, "crushed black in lamp")
                self.assertLess(float((out == 255).mean()), 0.70)
        # every stored LUT is monotonic, finite, 0..255
        for name in ("morning", "evening", "dusk", "lamp"):
            for curve in self.kit.meta["looks"][name]["tone_curves"]:
                arr = np.asarray(curve, dtype=np.float64)
                self.assertEqual(arr.shape, (256,))
                self.assertTrue(np.isfinite(arr).all())
                self.assertGreaterEqual(arr.min(), 0.0)
                self.assertLessEqual(arr.max(), 255.0)
                self.assertTrue((np.diff(arr) >= -1e-6).all(), "LUT not monotonic")
        # light maps within the contract resolution
        for name, meta in self.kit.meta["light_maps"].items():
            self.assertLessEqual(meta["width"], 180)
            self.assertLessEqual(meta["height"], 320)
            lm = self.kit.lightmap(name)
            self.assertTrue(np.isfinite(lm).all())
            self.assertTrue((lm > 0).all())

    def test_blend_ends_equal_pure_looks(self):
        clip, idx = "MK-S-01", 30
        day = self.day_frame(clip, idx)
        pairs = [("day", "evening"), ("evening", "dusk"), ("dusk", "lamp"), ("lamp", "night")]
        for a, b in pairs:
            pure_a = self.kit.render_look(clip, idx, day, a, "clear")
            pure_b = self.kit.render_look(clip, idx, day, b, "clear")
            self.assertTrue(np.array_equal(self.kit.render_blend(clip, idx, day, a, b, 0.0, "clear"), pure_a))
            self.assertTrue(np.array_equal(self.kit.render_blend(clip, idx, day, a, b, 1.0, "clear"), pure_b))
            for t in (0.25, 0.5, 0.75):
                mid = self.kit.render_blend(clip, idx, day, a, b, t, "clear")
                self.assertEqual(mid.dtype, np.uint8)
                self.assertEqual(mid.shape, pure_a.shape)

    def test_patch_vs_fullframe_match(self):
        # Same look, same static room pixel; compare where the two decoded day
        # frames agree within 1 level (the plate-aligned static room).
        idx = 60
        day_p = self.day_frame("MK-S-01", idx)
        day_f = self.day_frame("MK-S-45", idx)
        glass = self.kit.glass > 0
        dog_p = self.kit.dog_mask(day_p)
        dog_f = self.kit.dog_mask(day_f)
        d_in = np.abs(day_p.astype(np.int16) - day_f.astype(np.int16)).max(axis=2)
        static = (~glass) & (~dog_p) & (~dog_f) & (d_in <= 1)
        self.assertGreater(int(static.sum()), 100000)
        for look in ("evening", "dusk"):
            out_p = self.kit.render_look("MK-S-01", idx, day_p, look, "clear")
            out_f = self.kit.render_look("MK-S-45", idx, day_f, look, "clear")
            diff = np.abs(out_p.astype(np.int16) - out_f.astype(np.int16)).max(axis=2)[static]
            self.assertLessEqual(float(diff.mean()), 1.0, f"{look} mean diff")
            self.assertLessEqual(float(np.percentile(diff, 95)), 1.0, f"{look} p95 diff")
        # no visible patch border: inside/outside the patch rectangle differ by
        # pixelwise look math on near-plate pixels only
        meta = self.kit.meta["clips"]["MK-S-01"]
        rx0, ry0, rx1, ry1 = meta["patch"]["rect"]
        out_p = self.kit.render_look("MK-S-01", idx, day_p, "dusk", "clear")
        out_plate = self.kit.render_look("MK-S-01", idx, self.kit.day_plate, "dusk", "clear")
        band = 8
        m = np.zeros_like(glass)
        m[ry0:ry0 + band, :] = True
        m[ry1 - band:ry1, :] = True
        m[:, rx0:rx0 + band] = True
        m[:, rx1 - band:rx1] = True
        m &= ~(glass | dog_p)
        bd = np.abs(out_p.astype(np.int16) - out_plate.astype(np.int16)).max(axis=2)[m]
        self.assertLessEqual(float(bd.mean()), 1.0)
        self.assertLessEqual(float(np.percentile(bd, 95)), 2.0)

    def test_sun_removal(self):
        kit, sun = self.kit, self.kit.sun_map
        self.assertEqual(sun.shape, (1280, 720, 3))
        self.assertLessEqual(float(sun.max()), 1.0)
        self.assertGreaterEqual(float(sun.min()), 0.05)
        self.assertGreater(int((sun.min(axis=2) < 0.8).sum()), 10000)
        self.assertTrue(bool((sun[:700] == 1.0).all()), "only the floor and furniture are touched")
        # the empty room loses the patch: lit and shaded cream yarn match
        plate = kit.remove_sun(kit.day_plate, 1.0).astype(np.float32)
        lit, shade = plate[1078:1084, 600:680].mean((0, 1)), plate[1140:1146, 600:680].mean((0, 1))
        self.assertLess(float(np.abs(lit - shade).max()), 16.0)
        # strength 0 changes nothing, codec noise leaves no sparkles
        self.assertTrue(np.array_equal(kit.remove_sun(kit.day_plate, 0.0), kit.day_plate))
        noise = np.random.default_rng(1).integers(-9, 10, kit.day_plate.shape)
        noisy = np.clip(kit.day_plate.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        self.assertLess(float(np.abs(kit.remove_sun(noisy, 1.0).astype(np.float32) - plate).max()), 24.0)
        # a black dog on the patch stays as he is, his shadow does not get darker than the shade
        dog = kit.day_plate.copy()
        dog[1080:1120, 500:600] = (22, 20, 24)
        self.assertLessEqual(int(np.abs(kit.remove_sun(dog, 1.0)[1084:1116, 504:596].astype(int) - (22, 20, 24)).max()), 2)
        half = np.rint(kit.day_plate * np.power(sun, 0.5)).astype(np.uint8)
        self.assertLess(float(np.abs(kit.remove_sun(half, 1.0).astype(np.float32) - plate).mean()), 1.0)

    def test_weather_atlases(self):
        kit = self.kit
        day = kit.day_plate
        clear = kit.render_look("MK-S-01", 0, day, "day", "clear")
        self.assertTrue(np.array_equal(clear, day))
        for w in ("overcast", "rain", "thunder", "snow", "fog"):
            for part in ("day", "night"):
                meta, fr = kit.meta["weathers"][w]["atlases"][part], kit.atlas(w, part)
                self.assertEqual(fr.shape, (meta["frames"], 512, 157, 3))
                step = [float(np.abs(fr[i].astype(np.int16) - fr[(i + 1) % len(fr)]).mean()) for i in range(len(fr))]
                self.assertLessEqual(step[-1], 1.3 * max(step[:-1]) + 0.2, f"{w} {part} seam")
            self.assertLess(float(kit.atlas(w, "night").mean()), 0.5 * float(kit.atlas(w, "day").mean()))
            for look in ("day", "evening", "dusk", "lamp", "night"):
                src = kit.night_plate if look == "night" else day
                out = kit.render_look("MK-S-01", 0, src, look, w, 1.0)
                self.assertGreater(float(out.mean()), 12.0)
        flash = kit.render_look("MK-S-01", 0, day, "day", "thunder", 1.0, 1.0).astype(np.float32)
        still = kit.render_look("MK-S-01", 0, day, "day", "thunder", 1.0, 0.0)
        self.assertGreater(float((flash - still).mean()), 5.0)

    # ---- Part 3 / costs ----
    def test_cost_cap_stops(self):
        costs = C.KIT_DIR / "costs.csv"
        self.assertTrue(costs.exists())
        with open(costs, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0][0], "timestamp")
        ok = [r for r in rows[1:] if len(r) > 7 and r[7] == "ok"]
        self.assertEqual(len(ok), 10)
        total = sum(float(r[6] or 0) for r in rows[1:] if len(r) > 7)
        self.assertLessEqual(total, 2.0 + 1e-9)
        self.assertAlmostEqual(total, 0.398, places=3)
        # offline cap check through the real node helper: same rule must stop > $2
        tmp = C.BUILD / "test_cap"
        tmp.mkdir(parents=True, exist_ok=True)
        def cap_file(name, committed):
            p = tmp / name
            with open(p, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(R_HEADER)
                w.writerow(["ts", "view", "1", "m", "0.0398", "0.0398", str(committed), "ok",
                            "id", "out", ""])
            return p
        allow_p = cap_file("allow.csv", 1.95)
        stop_p = cap_file("stop.csv", 1.97)
        node = "node"
        script = str(C.REPO_ROOT / "scripts" / "light_kit" / "weather_gen.mjs")
        def cap_check(p):
            proc = subprocess.run([node, script, "--cap-check", "--costs", str(p),
                                   "--price", "0.0398", "--cap", "2.00"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  cwd=str(C.REPO_ROOT))
            return proc.returncode, proc.stdout
        rc, out = cap_check(allow_p)
        self.assertEqual(rc, 0, out)
        self.assertIn('"allow":true', out)
        rc, out = cap_check(stop_p)
        self.assertEqual(rc, 2, out)
        self.assertIn('"allow":false', out)

    # ---- Part 4 / renderer scope ----
    def test_renderer_reads_only_kit_and_day_clip(self):
        opened = []
        popen_cmds = []
        real_popen = R.subprocess.Popen

        def hook(event, args):
            if event == "open":
                p = args[0]
                if isinstance(p, (str, bytes, os.PathLike)):
                    try:
                        opened.append(Path(os.fsdecode(p)).resolve())
                    except Exception:
                        pass

        def fake_popen(cmd, *a, **kw):
            popen_cmds.append([str(x) for x in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)])
            return real_popen(cmd, *a, **kw)

        sys.addaudithook(hook)
        R.subprocess.Popen = fake_popen
        try:
            kit = R.Kit(C.KIT_DIR)
            clip, idx = "MK-H-03", 60
            day = list(kit.decode_frames(clip, [idx]))[0][1]
            out = kit.render_look(clip, idx, day, "dusk", "rain")
            self.assertEqual(out.shape, (1280, 720, 3))
        finally:
            R.subprocess.Popen = real_popen
        kit_root = C.KIT_DIR.resolve()
        clip_path = (R.CLIPS_DIR / self.kit.meta["clips"][clip]["file"]).resolve()
        for p in opened:
            if p.is_relative_to(kit_root):
                continue
            if str(p).upper().endswith("NUL"):
                continue  # subprocess DEVNULL on Windows
            self.fail(f"renderer read outside kit: {p}")
        # ffmpeg may only open the requested day clip
        self.assertGreater(len(popen_cmds), 0)
        for cmd in popen_cmds:
            assert "-i" in cmd
            src = Path(cmd[cmd.index("-i") + 1]).resolve()
            self.assertEqual(src, clip_path, f"ffmpeg read unexpected input {src}")

    def test_kit_size_budget(self):
        total = sum(p.stat().st_size for p in C.KIT_DIR.rglob("*") if p.is_file())
        self.assertLessEqual(total, 6_000_000, f"kit too big: {total} bytes")
        # clip index has day clips only, no forbidden clip
        self.assertNotIn("MK-V-14", self.kit.meta["clips"])
        for cid, meta in self.kit.meta["clips"].items():
            if meta.get("mode") == "patch":
                self.assertIn("patch", meta)
        missing = {m["id"] for m in self.kit.meta["missing_day_sources"]}
        self.assertTrue({"MK-S-61_v2", "MK-S-61_v3draft", "MK-E-02"}.issubset(missing))


R_HEADER = ["timestamp", "view", "take", "model", "price_check_usd", "planned_usd",
            "actual_usd", "status", "request_id", "output", "error"]

if __name__ == "__main__":
    unittest.main()
