"""Compare two pack manifests clip-by-clip with correct bt709 output decoding.

Mode comes from the manifest; room error / frame-to-frame change come from
room_gate (decoded bt709); sharpness is Laplacian std on luma of the same
region (for a patch clip of one pack, the other pack is cropped to that rect).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SCRIPTS, "pack_v2"))
import paths as P  # noqa: E402
import room_gate as RG  # noqa: E402


def _sharpness(path, crop_rect=None):
    import cv2
    w, h = RG._probe_size(path)
    vals = []
    for f in RG._decode_frames(path, w, h, "bt709", select=[30, 60, 72, 90, 110]):
        if crop_rect is not None and (w, h) == (720, 1280):
            x0, y0, x1, y1 = [int(v) for v in crop_rect]
            f = f[y0:y1, x0:x1]
        l = RG._luma(f)
        vals.append(float(cv2.Laplacian(l, cv2.CV_32F).std()))
    return round(float(np.mean(vals)), 3) if vals else None


def _compare_pair(job):
    phase, a_entry, a_path, b_entry, b_path, plate, wm = job
    rect_a = (a_entry.get("patch") or {}).get("rect") if a_entry.get("mode") == "patch" else None
    rect_b = (b_entry.get("patch") or {}).get("rect") if b_entry.get("mode") == "patch" else None
    ra = RG.measure_clip(a_path, plate, rect=rect_a,
                         loop=(a_entry.get("poseStart") == a_entry.get("poseEnd")
                               and a_entry.get("kind") != "transition"
                               and not a_entry.get("hardJoin")),
                         window_mask_path=wm)
    rb = RG.measure_clip(b_path, plate, rect=rect_b,
                         loop=(b_entry.get("poseStart") == b_entry.get("poseEnd")
                               and b_entry.get("kind") != "transition"
                               and not b_entry.get("hardJoin")),
                         window_mask_path=wm)
    # sharpness on the same region: use whichever side is patch (or whole)
    common_rect = rect_a or rect_b
    sa = _sharpness(a_path, common_rect)
    sb = _sharpness(b_path, common_rect)
    return {
        "id": a_entry["id"],
        "phase": phase,
        "mode_a": a_entry.get("mode"), "mode_b": b_entry.get("mode"),
        "room_signed_a": ra["signed_room_error_max"],
        "room_signed_b": rb["signed_room_error_max"],
        "room_step_a": ra["room_step_max"], "room_step_b": rb["room_step_max"],
        "room_loop_a": ra["room_first_last_max"], "room_loop_b": rb["room_first_last_max"],
        "sharpness_a": sa, "sharpness_b": sb,
        "sharpness_ratio": (round(sb / sa, 3) if sa and sb else None),
        "gate_a": ra["ok"], "gate_b": rb["ok"],
        "reasons_a": ra["reasons"], "reasons_b": rb["reasons"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reference pack dir (v2.2.4)")
    ap.add_argument("--b", required=True, help="candidate pack dir")
    ap.add_argument("--passport", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    pp = json.load(open(args.passport, encoding="utf8"))
    ma = json.load(open(os.path.join(args.a, "manifest.json"), encoding="utf8"))
    mb = json.load(open(os.path.join(args.b, "manifest.json"), encoding="utf8"))
    by_b = {e["id"]: e for e in mb["clips"]}
    jobs = []
    for ea in ma["clips"]:
        eb = by_b.get(ea["id"])
        if eb is None:
            continue
        phase = ea.get("phase")
        plate = (pp.get("plates") or {}).get(phase)
        if not plate and phase == "bedtime":
            plate = (pp.get("plates") or {}).get("evening")
        if not plate:
            raise RuntimeError(f"no plate for phase {phase}")
        jobs.append((phase, ea, os.path.join(args.a, ea["file"]),
                     eb, os.path.join(args.b, eb["file"]), plate, pp.get("windowMask")))
    rows = []
    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_compare_pair, jobs))
    else:
        rows = [_compare_pair(j) for j in jobs]
    out = {"a": args.a, "b": args.b, "rows": rows}
    with open(args.out, "w", encoding="utf8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    for r in rows:
        print(f"{r['id']}: mode {r['mode_a']}->{r['mode_b']} "
              f"signed {r['room_signed_a']}->{r['room_signed_b']} "
              f"step {r['room_step_a']}->{r['room_step_b']} "
              f"loop {r['room_loop_a']}->{r['room_loop_b']} "
              f"sharp {r['sharpness_a']}->{r['sharpness_b']} "
              f"({r['sharpness_ratio']})")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
