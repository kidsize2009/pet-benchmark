"""Stage 0 part 2 tests: allowance, mask guard, update mode, check_takes synthetic."""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SCRIPTS = os.path.dirname(PKG)
ROOT = os.path.dirname(SCRIPTS)
for path in (PKG, os.path.join(SCRIPTS, "pack_v2"), os.path.join(SCRIPTS, "anchors"),
             os.path.join(SCRIPTS, "qa")):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("PACK_V2_WORK_DIR", os.path.join(ROOT, "build", "pack_v2_test_work"))
os.environ.setdefault("PACK_V2_ANIMAL", "mikki")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AllowanceTests(unittest.TestCase):
    def test_per_clip_allowances_and_global_thresholds(self):
        import rebuild_exact as R
        cfg = R.P.cfg()
        a = R.clip_allowance("MK-S-29")
        self.assertEqual(a.get("near_max"), 1.25)
        self.assertTrue(a.get("reason"))
        b = R.clip_allowance("MK-V-10__evening")
        self.assertEqual(b.get("edge_max"), 0.86)
        self.assertTrue(b.get("reason"))
        self.assertEqual(R.clip_allowance("MK-S-01"), {})
        # global thresholds stay
        self.assertEqual(R.EDGE_MAX, 0.8)
        self.assertAlmostEqual(R.NEAR_MAX, 1.2)
        self.assertEqual(cfg["thresholds"]["base"]["near_max"], 1.2)
        self.assertEqual(cfg["thresholds"]["base"]["edge_max"], 0.8)
        self.assertNotIn("MK-S-29", cfg.get("clip_allowances", {}).get("MK-V-10__evening", {}))

    def test_a1_pack_used_allowance(self):
        qa_path = os.path.join(ROOT, "build", "pack_v2_2_4_final", "QA.json")
        if not os.path.exists(qa_path):
            self.skipTest("A1 build artifact not present")
        qa = json.load(open(qa_path, encoding="utf8"))
        self.assertEqual(qa["MK-S-29"]["mode"], "patch")
        g1 = qa["MK-S-29"]["gate"]
        self.assertTrue(g1["ok"])
        self.assertEqual(g1["rect"], [0, 786, 480, 1280])
        self.assertEqual(g1["near_max_used"], 1.25)
        self.assertEqual((g1.get("allowance") or {}).get("near_max"), 1.25)
        self.assertEqual(qa["MK-V-10__evening"]["mode"], "patch")
        g2 = qa["MK-V-10__evening"]["gate"]
        self.assertTrue(g2["ok"])
        self.assertEqual(g2["rect"], [0, 760, 720, 1280])
        self.assertEqual(g2["edge_max_used"], 0.86)
        self.assertEqual((g2.get("allowance") or {}).get("edge_max"), 0.86)


class MaskGuardTests(unittest.TestCase):
    def test_box_guard_rejects_more_than_40_percent(self):
        import anchor_tools as AT
        m = np.zeros((100, 100), bool)
        m[10:80, 10:80] = True  # 4900 px box = 49%
        with self.assertRaises(RuntimeError):
            AT._animal_box_guard(m, "test")
        small = np.zeros((100, 100), bool)
        small[40:60, 40:60] = True
        box = AT._animal_box_guard(small, "test")
        self.assertEqual((box["w"], box["h"]), (20, 20))

    def test_component_at_contact_point(self):
        import anchor_tools as AT
        m = np.zeros((100, 100), bool)
        m[10:25, 10:25] = True
        m[70:90, 70:90] = True
        out = AT._clean_animal_mask(m, "test", contact=(80, 80), place="cushion")
        self.assertTrue(out[70:90, 70:90].all())
        self.assertFalse(out[10:25, 10:25].any())

    def test_does_not_touch_place_errors(self):
        import anchor_tools as AT
        m = np.zeros((100, 100), bool)
        m[10:25, 10:25] = True
        with self.assertRaises(RuntimeError) as ctx:
            AT._clean_animal_mask(m, "test", contact=(80, 80), place="cushion")
        self.assertIn("does not touch its place", str(ctx.exception))

    def test_crop_guard_requires_animal_and_background(self):
        import anchor_tools as AT
        from PIL import Image
        rng = np.random.default_rng(1)
        img = Image.fromarray(rng.integers(0, 255, (100, 100, 3), dtype=np.uint8))
        all_animal = np.ones((100, 100), bool)
        with self.assertRaises(RuntimeError) as ctx:
            AT._crop3_guard(img, 50, 50, 40, "test", mask=all_animal)
        self.assertIn("both animal and background", str(ctx.exception))
        all_bg = np.zeros((100, 100), bool)
        with self.assertRaises(RuntimeError):
            AT._crop3_guard(img, 50, 50, 40, "test", mask=all_bg)
        mixed = np.zeros((100, 100), bool)
        mixed[:, :50] = True
        tile = AT._crop3_guard(img, 50, 50, 40, "test", mask=mixed)
        self.assertEqual(tile.size, (120, 120))

    def test_long_label_fits(self):
        import anchor_tools as AT
        from PIL import Image, ImageDraw
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        text = "MK-S-57 | real place: floor | phase: day | head canon n/a (perspective fit on contact Y) | factor 1.0"
        lines, font = AT._fit_label(draw, text, 180, 16)
        self.assertTrue(lines)
        for line in lines:
            self.assertLessEqual(AT._text_width(draw, line, font), 180)


class UpdateModeTests(unittest.TestCase):
    def test_resolve_ids_known_lineage_missing_from_pack(self):
        import update_pack as U
        manifest = {"clips": [{"id": "MK-OTHER__day", "file": "clips/MK-OTHER.mp4"}]}
        known, unknown = U.resolve_ids(["MK-S-59", "MK-S-45", "MK-S-29__day", "MK-NEW-99"], manifest)
        self.assertIn("MK-S-59", known)
        self.assertIn("MK-S-45", known)
        self.assertIn("MK-S-45__morning", known)
        self.assertIn("MK-S-45__evening", known)
        self.assertIn("MK-S-29", known)
        self.assertEqual(unknown, ["MK-NEW-99"])

    def test_copy_pack_files_byte_identical_and_skip_target(self):
        import update_pack as U
        base = os.path.join(ROOT, "build", "test_part2", "copy_src")
        dst = os.path.join(ROOT, "build", "test_part2", "copy_dst")
        os.makedirs(os.path.join(base, "clips"), exist_ok=True)
        os.makedirs(dst, exist_ok=True)
        open(os.path.join(base, "clips", "A.mp4"), "wb").write(b"AAA")
        open(os.path.join(base, "clips", "B.mp4"), "wb").write(b"BBB")
        open(os.path.join(base, "bg_day.png"), "wb").write(b"PNG")
        open(os.path.join(base, "manifest.json"), "w", encoding="utf8").write("{}")
        open(os.path.join(base, "QA.json"), "w", encoding="utf8").write("{}")
        U._copy_pack_files(base, dst, skip_clips=["B"])
        self.assertEqual(open(os.path.join(dst, "clips", "A.mp4"), "rb").read(), b"AAA")
        self.assertFalse(os.path.exists(os.path.join(dst, "clips", "B.mp4")))
        self.assertEqual(open(os.path.join(dst, "bg_day.png"), "rb").read(), b"PNG")
        self.assertFalse(os.path.exists(os.path.join(dst, "manifest.json")))
        self.assertFalse(os.path.exists(os.path.join(dst, "QA.json")))

    def test_update_proof_matches_v224_except_content_version(self):
        orig = os.path.join(ROOT, "build", "pack_v2_2_4_final")
        added = os.path.join(ROOT, "build", "stage0_part2", "update_proof", "added")
        if not (os.path.isdir(orig) and os.path.isdir(added)):
            self.skipTest("update proof artifacts not present")
        # all clip files byte-identical
        oc = os.path.join(orig, "clips")
        nc = os.path.join(added, "clips")
        self.assertEqual(sorted(os.listdir(oc)), sorted(os.listdir(nc)))
        for fn in os.listdir(oc):
            self.assertEqual(_sha(os.path.join(oc, fn)), _sha(os.path.join(nc, fn)), fn)
        o = json.load(open(os.path.join(orig, "manifest.json"), encoding="utf8"))
        n = json.load(open(os.path.join(added, "manifest.json"), encoding="utf8"))
        self.assertEqual([e["id"] for e in o["clips"]], [e["id"] for e in n["clips"]])
        oe = {e["id"]: e for e in o["clips"]}
        cv = 0
        for e in n["clips"]:
            a = oe[e["id"]]
            for k in set(a) | set(e):
                if k == "contentVersion":
                    if k in e and k not in a:
                        cv += 1
                    continue
                if k == "durationSec" and float(a[k]) == float(e.get(k, -1)):
                    continue
                self.assertEqual(a.get(k), e.get(k), (e["id"], k))
        self.assertEqual(cv, 13)
        for k in o:
            if k != "clips":
                self.assertEqual(o[k], n[k], k)


def _base_metrics():
    return {
        "framing": {"scale": 1.0, "tx_px": 0.0, "ty_px": 0.0, "scale_err_pct": 0.0,
                     "shift_err_px": 0.0, "expected_case": "identity",
                     "room_mae_after": 2.0, "room_move": 0.2},
        "ends": {"start_mae": 5.0, "end_mae": 5.0, "seam_mae": 1.0},
        "snaps": {"motion_total": 0.2, "motion_median": 0.2, "jerk_count": 0,
                  "jerk_max_ratio": 0.0, "jerk_max_abs": 0.0, "jerks": [],
                  "tail_share": 0.1, "tail_ratio": 1.0, "curve_jump": 1.0,
                  "curve": [0], "diffs": [0.1, 0.1, 0.1]},
        "size": {"place": "cushion", "head_width_px": 151.0, "head_canon_px": 151.0,
                 "size_ratio_pct": 0.0, "head_growth_pct": 1.0, "area_growth_pct": 1.0,
                 "boxes": []},
        "night": {}, "character": {}, "extras": {},
    }


class CheckTakesSyntheticTests(unittest.TestCase):
    def test_snap_and_late_squeeze_metrics(self):
        import check_takes as CT
        n = 64
        frames = np.full((n, 64, 48, 3), 100, np.uint8)
        for i in range(n):
            x = 10 + (i // 4) % 8
            frames[i, 20:40, x:x + 10] = 140
        m = CT._motion_metrics(frames)
        self.assertGreaterEqual(m["jerk_count"], 1)
        self.assertGreater(m["jerk_max_ratio"], 2.5)
        close = np.full((n, 64, 48, 3), 100, np.uint8)
        late = close.copy()
        for i in range(n - 12, n):
            late[i, 10:30, 5 + (i % 6) * 4:20 + (i % 6) * 4] = 230
        ml = CT._motion_metrics(late)
        self.assertGreater(ml["tail_share"], 0.55)
        self.assertGreater(ml["tail_ratio"], 3.5)

    def test_synthetic_verdict_defects(self):
        import check_takes as CT
        base = _base_metrics()
        color, checks, _ = CT._verdict(base, CT.DEFAULT_THRESHOLDS, sim=0.9)
        self.assertEqual(color, "green")
        # motion snap
        m = copy.deepcopy(base)
        m["snaps"].update({"jerk_count": 1, "jerk_max_ratio": 5.0, "jerk_max_abs": 9.0,
                           "jerks": [{"frame": 10, "diff": 9.0, "ratio": 5.0}]})
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["snaps"], "red")
        # action squeezed into last frames
        m = copy.deepcopy(base)
        m["snaps"].update({"tail_share": 0.75, "tail_ratio": 4.0})
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["snaps"], "red")
        # bright night
        m = copy.deepcopy(base)
        m["night"] = {"luma_delta": 40.0}
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["night"], "red")
        # bad framing
        m = copy.deepcopy(base)
        m["framing"].update({"shift_err_px": 20.0, "room_mae_after": 14.0})
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["framing"], "red")
        # mismatched first/last
        m = copy.deepcopy(base)
        m["ends"]["start_mae"] = 35.0
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["ends"], "red")
        # head too big
        m = copy.deepcopy(base)
        m["size"]["size_ratio_pct"] = 200.0
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["size"], "red")
        # character drift
        self.assertEqual(CT._verdict(base, CT.DEFAULT_THRESHOLDS, sim=0.3)[1]["character"], "red")
        # new object hint
        m = copy.deepcopy(base)
        m["extras"] = {"object_area": 400000}
        self.assertEqual(CT._verdict(m, CT.DEFAULT_THRESHOLDS, sim=0.9)[1]["extras"], "yellow")


class GraphGateTests(unittest.TestCase):
    def test_dead_end_fails(self):
        import graph_gate as GG
        man = {"clips": [{"id": "a", "phase": "day", "kind": "idle", "family": "idle_standing",
                          "poseStart": "standing", "poseEnd": "standing"},
                         {"id": "b", "phase": "day", "kind": "action", "family": "x",
                          "poseStart": "lying", "poseEnd": "lying"}]}
        rep = GG.check(man)
        self.assertFalse(rep["ok"])
        self.assertTrue(rep["dead_ends"])
        self.assertTrue(rep["unreachable"])


def _write_test_video(path, frames, crf=10):
    import subprocess
    import paths as P
    h, w = frames[0].shape[:2]
    ff = P.ffmpeg_path()
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf),
           "-g", "9999", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-an", path]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        pr.stdin.write(np.asarray(f, np.uint8).tobytes())
    pr.stdin.close()
    err = pr.stderr.read()
    if pr.wait() != 0:
        raise RuntimeError(err.decode("utf8", "replace"))


class ColourAndFadeTests(unittest.TestCase):
    def test_offset_target_is_per_channel_and_canon_matches_room(self):
        import simple_profile as SP
        plate = np.zeros((48, 64, 3), np.float32)
        plate[:] = [180.0, 140.0, 100.0]
        raw = np.zeros((48, 64, 3), np.float32)
        raw[:] = [170.0, 150.0, 120.0]
        off = np.array([10.0, -10.0, -20.0], np.float32)

        def fake_selected(path, idxs, w=SP.W, h=SP.H):
            return [(i, raw.copy()) for i in idxs]
        orig_dec = SP._decode_raw_selected
        orig_trial = SP._trial_offset
        try:
            SP._decode_raw_selected = fake_selected
            SP._trial_offset = lambda aligned, pl, room: off.copy()
            o, room, target, aligned, idxs = SP._offset_and_room(
                "x", None, "day", plate, 24)
        finally:
            SP._decode_raw_selected = orig_dec
            SP._trial_offset = orig_trial
        self.assertEqual(np.asarray(o).shape, (3,))
        np.testing.assert_allclose(o, off, atol=1e-3)
        self.assertEqual(np.asarray(target).shape, (3,))
        np.testing.assert_allclose(target, [180.0, 140.0, 100.0], atol=1e-3)
        self.assertGreater(float(target.max() - target.min()), 50.0)

        canon = np.zeros((48, 64, 3), np.float32)
        canon[:] = [170.0, 145.0, 110.0]
        adj, shift = SP._prepare_canon(canon, None, plate, room, None, "first")
        self.assertIsNotNone(shift)
        np.testing.assert_allclose(adj[room].mean(axis=0, dtype=np.float64),
                                   plate[room].mean(axis=0, dtype=np.float64), atol=0.05)

    def test_exposure_fade_smooth_zero_at_ramp_end(self):
        import simple_profile as SP
        n = 121
        w = [SP._exposure_weight(t, n) for t in range(n)]
        self.assertEqual(w[0], 1.0)
        self.assertEqual(w[SP.EXPOSURE], 0.0)
        self.assertLessEqual(w[SP.EXPOSURE - 1], 0.5)
        self.assertEqual(w[n - 1 - SP.EXPOSURE], 0.0)
        self.assertLessEqual(w[n - SP.EXPOSURE], 0.5)
        self.assertEqual(w[-1], 1.0)
        for t in range(SP.EXPOSURE):
            self.assertGreaterEqual(w[t], w[t + 1])
            self.assertLessEqual(w[t], 1.0)
        self.assertLess(abs(w[SP.EXPOSURE] - w[SP.EXPOSURE - 1]), 0.5)

    def test_phase_ratio_matches_full_builder_method(self):
        import simple_profile as SP
        pp = json.load(open(os.path.join(ROOT, "animals", "mikki", "animal.json"),
                            encoding="utf8"))
        self.assertIsNone(SP._phase_ratio(pp, "day"))
        rm = SP._phase_ratio(pp, "morning")
        re = SP._phase_ratio(pp, "evening")
        rb = SP._phase_ratio(pp, "bedtime")
        direct = SP._blurred_ratio(SP._plate(pp, "morning"), SP._plate(pp, "day"))
        np.testing.assert_allclose(rm, direct, atol=1e-6)
        np.testing.assert_allclose(rb, re, atol=1e-6)
        self.assertGreater(float(np.abs(rm - re).max()), 0.01)
        np.testing.assert_allclose(SP._plate(pp, "bedtime"), SP._plate(pp, "evening"),
                                   atol=1e-3)


class DecodeMatrixTests(unittest.TestCase):
    def test_encoded_decode_is_bt709_and_near_blotch_is_computed(self):
        import simple_profile as SP
        import paths as P
        base = os.path.join(ROOT, "build", "test_part2", "decode_matrix")
        os.makedirs(base, exist_ok=True)
        clip = os.path.join(base, "solid.mp4")
        col = [200, 80, 40]
        frames = [np.full((64, 96, 3), col, np.uint8) for _ in range(6)]
        _write_test_video(clip, frames)
        got = list(SP._decode_encoded_frames(clip, 96, 64))
        self.assertEqual(len(got), 6)
        mean = got[0].astype(np.float32).reshape(-1, 3).mean(0, dtype=np.float64)
        err_bt709 = float(np.abs(mean - np.array(col, np.float64)).max())

        def dmat(matrix):
            import subprocess
            ff = P.ffmpeg_path()
            vf = (f"scale=in_range=tv:out_range=pc:in_color_matrix={matrix}:"
                  f"out_color_matrix={matrix},format=rgb24")
            raw = subprocess.run([ff, "-v", "error", "-i", clip, "-vf", vf,
                                  "-frames:v", "1", "-f", "rawvideo",
                                  "-pix_fmt", "rgb24", "-"],
                                 stdout=subprocess.PIPE, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(64, 96, 3).astype(
                np.float32).reshape(-1, 3).mean(0, dtype=np.float64)
        err_smpte = float(np.abs(dmat("smpte170m") - np.array(col, np.float64)).max())
        self.assertLess(err_bt709, 2.5)
        self.assertLess(err_bt709, err_smpte)

        plate = np.zeros((100, 120, 3), np.float32)
        raw_frames = [np.full((100, 120, 3), 100, np.float32) for _ in range(3)]
        yy, xx = np.mgrid[0:100, 0:120]
        dist = np.minimum(np.minimum(xx, 119 - xx), np.minimum(yy, 99 - yy))
        cand_frames = []
        for _ in range(3):
            f = np.full((100, 120, 3), 100, np.float32)
            f[dist < 24, :] = 112.0
            cand_frames.append(f)
        orig_enc = SP._encode
        orig_dec = SP._decode_encoded_frames
        try:
            SP._encode = lambda *a, **k: 3

            def fake_dec(path, w, h):
                frames = raw_frames if "raw" in os.path.basename(path) else cand_frames
                for f in frames:
                    yield f.astype(np.uint8)
            SP._decode_encoded_frames = fake_dec
            g = SP._patch_gate("raw.mp4", None, "day", plate, 3,
                               [0, 0, 120, 100], np.zeros(3), None, None)
        finally:
            SP._encode = orig_enc
            SP._decode_encoded_frames = orig_dec
        self.assertIsNotNone(g["near_blotch"])
        self.assertGreater(g["near_blotch"], 8.0)
        self.assertFalse(g["ok"])


class RoomGateTests(unittest.TestCase):
    def _mk(self):
        import room_gate as RG
        from PIL import Image
        base = os.path.join(ROOT, "build", "test_part2", "room_gate")
        os.makedirs(base, exist_ok=True)
        plate = np.full((64, 96, 3), [128, 128, 128], np.uint8)
        pp_png = os.path.join(base, "plate.png")
        Image.fromarray(plate).save(pp_png)
        wm_png = os.path.join(base, "window.png")
        m = np.zeros((64, 96), np.uint8)
        m[:, :32] = 255
        Image.fromarray(m).save(wm_png)
        return RG, base, plate, pp_png, wm_png

    def test_gate_passes_clean_and_fails_room_jump(self):
        RG, base, plate, pp_png, wm_png = self._mk()
        good = os.path.join(base, "good.mp4")
        _write_test_video(good, [plate.copy() for _ in range(12)])
        rg = RG.measure_clip(good, pp_png, loop=True, window_mask_path=wm_png,
                             frame_count=12)
        self.assertTrue(rg["ok"], rg["reasons"])
        self.assertLess(rg["signed_room_error_max"], 2.0)
        self.assertLess(rg["room_step_max"], 0.9)
        self.assertIsNotNone(rg["window_p99_max"])
        self.assertGreater(rg["window_px"], 0)
        bad = os.path.join(base, "bad.mp4")
        frames = []
        for i in range(12):
            f = plate.astype(np.float32).copy()
            if i < 4:
                f += 12.0
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
        _write_test_video(bad, frames)
        rb = RG.measure_clip(bad, pp_png, loop=True, window_mask_path=wm_png,
                             frame_count=12)
        self.assertFalse(rb["ok"])
        self.assertGreater(rb["signed_room_error_max"], 2.0)
        self.assertGreater(rb["room_step_max"], 0.9)
        self.assertGreater(rb["room_first_last_max"], 0.6)
        with self.assertRaises(RuntimeError):
            RG.check_clip(bad, pp_png, loop=True, fail=True, frame_count=12)

    def test_accepted_calibration_and_old_proof_fail(self):
        calib = os.path.join(ROOT, "build", "stage0_part2", "fixes",
                             "room_gate_calibration.json")
        if os.path.exists(calib):
            d = json.load(open(calib, encoding="utf8"))
            self.assertEqual(len(d["rows"]), 12)
            for r in d["rows"]:
                self.assertLessEqual(r["signed_room_error_max"], 2.0, r["id"])
                self.assertLessEqual(r["local_p99_max"], 7.6, r["id"])
        old = os.path.join(ROOT, "build", "stage0_part2", "proof8_pack", "clips",
                           "MK-S-45.mp4")
        if os.path.exists(old):
            import room_gate as RG
            pp = json.load(open(os.path.join(ROOT, "build", "stage0_part2",
                                             "proof8_passport_fixed.json"), encoding="utf8"))
            r = RG.measure_clip(old, pp["plates"]["day"], loop=True,
                                window_mask_path=pp.get("windowMask"), frame_count=121)
            self.assertFalse(r["ok"])
            self.assertGreater(r["signed_room_error_max"], 2.0)


class PassportPackMetaAndGateTests(unittest.TestCase):
    def test_every_anchor_has_packpose_and_metadata(self):
        import update_pack as U
        pp = json.load(open(os.path.join(ROOT, "animals", "mikki", "animal.json"),
                            encoding="utf8"))
        man = json.load(open(os.path.join(ROOT, "build", "pack_v2_2_4_final",
                                          "manifest.json"), encoding="utf8"))
        poses = {e["poseStart"] for e in man["clips"]} | {e["poseEnd"] for e in man["clips"]}
        for key, rec in pp["anchors"].items():
            self.assertIn("packPose", rec, key)
            if rec.get("packPose") is not None:
                self.assertIn(rec["packPose"], poses, key)
                pack = rec.get("pack") or {}
                self.assertTrue(pack.get("byKind"), key)
                for kind, meta in pack["byKind"].items():
                    for f in U.META_FIELDS:
                        self.assertIn(f, meta, (key, kind, f))
                for fam, meta in (pack.get("byFamily") or {}).items():
                    for f in U.META_FIELDS:
                        self.assertIn(f, meta, (key, fam, f))

    def _fake_lib_entry(self, path, eid, etype, anchor, family, end=None):
        d = {"id": eid, "type": etype, "anchor": anchor, "family": family,
             "status": "ok", "takes": []}
        if end:
            d["end"] = end
        json.dump(d, open(path, "w", encoding="utf8"))

    def test_new_take_meta_uses_manifest_poses_and_flags_and_errors(self):
        import update_pack as U
        base = os.path.join(ROOT, "build", "test_part2", "packmeta")
        os.makedirs(base, exist_ok=True)
        pp_path = os.path.join(ROOT, "animals", "mikki", "animal.json")
        pp = json.load(open(pp_path, encoding="utf8"))
        end_file = pp["anchors"]["day_window"]["file"]
        entries = [
            ("T-IDLE", "idle", "day_sitting", "sniff_air", None),
            ("T-WIN", "idle", "day_window_sill", "watch_bird", None),
            ("T-HID", "idle", "day_frog_sploot", "frog_sploot", None),
            ("T-TR", "transition", "day_sitting", "sitting_to_window", end_file),
            ("T-REACT", "reaction", "day_standing", "happy_hop", None),
        ]
        for eid, etype, anchor, fam, end in entries:
            self._fake_lib_entry(os.path.join(base, eid + ".json"), eid, etype,
                                 anchor, fam, end)
        old_lib = os.environ.get("PACK_V2_LIBRARY_DIR")
        old_pp = os.environ.get("PACK_V2_PASSPORT")
        try:
            os.environ["PACK_V2_LIBRARY_DIR"] = base
            os.environ["PACK_V2_PASSPORT"] = pp_path
            e, _, phases, sp, ep, meta, kind = U._new_take_entry_meta("mikki", "T-IDLE")
            self.assertEqual((sp, ep, kind), ("sitting", "sitting", "idle"))
            self.assertEqual(meta["weight"], 0.6)
            self.assertEqual(meta["energy"], "active")
            self.assertTrue(meta["lookAtViewer"])
            ne = U.new_entry("mikki", "T-IDLE", "day", e, pp, sp, ep, 121,
                             {"mode": "fullframe", "hardJoin": False},
                             "clips/T-IDLE.mp4", "h", meta=meta, kind=kind)
            self.assertEqual(ne["poseStart"], "sitting")
            self.assertEqual(ne["poseEnd"], "sitting")
            self.assertNotIn("hiddenOnly", ne)
            self.assertEqual(ne["trigger"], "none")
            self.assertEqual(ne["energy"], "active")

            e, _, _, sp, ep, meta, kind = U._new_take_entry_meta("mikki", "T-WIN")
            self.assertEqual((sp, ep), ("day_window_sill", "day_window_sill"))
            self.assertTrue(meta["place"])
            ne = U.new_entry("mikki", "T-WIN", "day", e, pp, sp, ep, 121,
                             {"mode": "fullframe", "hardJoin": False},
                             "clips/T-WIN.mp4", "h", meta=meta, kind=kind)
            self.assertTrue(ne["place"])

            e, _, _, sp, ep, meta, kind = U._new_take_entry_meta("mikki", "T-HID")
            self.assertTrue(meta["hiddenOnly"])
            ne = U.new_entry("mikki", "T-HID", "day", e, pp, sp, ep, 121,
                             {"mode": "fullframe", "hardJoin": False},
                             "clips/T-HID.mp4", "h", meta=meta, kind=kind)
            self.assertTrue(ne["hiddenOnly"])

            e, _, _, sp, ep, meta, kind = U._new_take_entry_meta("mikki", "T-TR")
            self.assertEqual((sp, ep, kind), ("sitting", "day_window", "transition"))
            self.assertFalse(meta["lookAtViewer"])
            ne = U.new_entry("mikki", "T-TR", "day", e, pp, sp, ep, 121,
                             {"mode": "fullframe", "hardJoin": True},
                             "clips/T-TR.mp4", "h", meta=meta, kind=kind)
            self.assertEqual(ne["poseEnd"], "day_window")
            self.assertTrue(ne["hardJoin"])

            e, _, _, sp, ep, meta, kind = U._new_take_entry_meta("mikki", "T-REACT")
            self.assertEqual(kind, "action")
            self.assertTrue(meta["greetingOnly"])
            self.assertEqual(meta["cooldownMin"], 2)
            ne = U.new_entry("mikki", "T-REACT", "day", e, pp, sp, ep, 121,
                             {"mode": "fullframe", "hardJoin": False},
                             "clips/T-REACT.mp4", "h", meta=meta, kind=kind)
            self.assertTrue(ne["greetingOnly"])
            self.assertNotIn("energy", ne)

            self._fake_lib_entry(os.path.join(base, "T-BADEND.json"), "T-BADEND",
                                 "transition", "day_sitting", "sniff_air",
                                 "out/no/such/anchor.png")
            with self.assertRaises(RuntimeError):
                U._new_take_entry_meta("mikki", "T-BADEND")

            bad_pp = copy.deepcopy(pp)
            del bad_pp["anchors"]["day_sitting"]["packPose"]
            bad_path = os.path.join(base, "passport_nopackpose.json")
            json.dump(bad_pp, open(bad_path, "w", encoding="utf8"))
            os.environ["PACK_V2_PASSPORT"] = bad_path
            with self.assertRaises(RuntimeError):
                U._new_take_entry_meta("mikki", "T-IDLE")
        finally:
            if old_lib is None:
                os.environ.pop("PACK_V2_LIBRARY_DIR", None)
            else:
                os.environ["PACK_V2_LIBRARY_DIR"] = old_lib
            if old_pp is None:
                os.environ.pop("PACK_V2_PASSPORT", None)
            else:
                os.environ["PACK_V2_PASSPORT"] = old_pp

    def test_update_mode_gate_fails_build_on_bad_clip(self):
        import update_pack as U
        from PIL import Image
        base = os.path.join(ROOT, "build", "test_part2", "update_gate")
        os.makedirs(os.path.join(base, "clips"), exist_ok=True)
        work = os.path.join(base, "work")
        os.makedirs(work, exist_ok=True)
        plate = np.full((64, 96, 3), [120, 100, 80], np.uint8)
        plate_png = os.path.join(base, "plate.png")
        Image.fromarray(plate).save(plate_png)
        frames = []
        for i in range(12):
            f = plate.astype(np.float32).copy()
            if i < 4:
                f += 12.0
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
        clip = os.path.join(base, "clips", "BAD.mp4")
        _write_test_video(clip, frames)
        pp = {"plates": {"day": plate_png}, "windowMask": None}
        pp_path = os.path.join(base, "passport.json")
        json.dump(pp, open(pp_path, "w", encoding="utf8"))
        entry = {"id": "BAD__day", "file": "clips/BAD.mp4", "phase": "day",
                 "kind": "idle", "poseStart": "sitting", "poseEnd": "sitting",
                 "mode": "fullframe", "hardJoin": False}
        old_pp = os.environ.get("PACK_V2_PASSPORT")
        old_work = os.environ.get("PACK_V2_WORK_DIR")
        try:
            os.environ["PACK_V2_PASSPORT"] = pp_path
            os.environ["PACK_V2_WORK_DIR"] = work
            with self.assertRaises(RuntimeError):
                U._gate_built_entries([entry], base, "mikki", {})
        finally:
            if old_pp is None:
                os.environ.pop("PACK_V2_PASSPORT", None)
            else:
                os.environ["PACK_V2_PASSPORT"] = old_pp
            if old_work is None:
                os.environ.pop("PACK_V2_WORK_DIR", None)
            else:
                os.environ["PACK_V2_WORK_DIR"] = old_work


if __name__ == "__main__":
    unittest.main()
