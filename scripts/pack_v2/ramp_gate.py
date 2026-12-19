"""Ramp gate: compare the dog silhouette and dog-region pixels of the first/last
4 frames with the adjacent body frames. Flags a fade (mask area < 90 % of body)
or a double exposure (dog-region difference above the body's own motion)."""
import os, sys, json, csv, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e4b2_common as E
C = E.C
K = 10
RAMP = 4
FB = C.W * C.H * 3
# extended because patch crops have their own size
import json as _json


def decode_head(path, w, h, k=K):
    cmd = [C.FFMPEG, "-v", "error", "-i", path,
           "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24",
           "-frames:v", str(k), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buf = out.stdout; fb = w * h * 3
    return [np.frombuffer(buf[i:i+fb], np.uint8).reshape(h, w, 3) for i in range(0, len(buf) - fb + 1, fb)]


def decode_tail(path, w, h, k=K):
    cmd = [C.FFMPEG, "-v", "error", "-sseof", "-0.75", "-i", path,
           "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24",
           "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buf = out.stdout; fb = w * h * 3
    frames = [np.frombuffer(buf[i:i+fb], np.uint8).reshape(h, w, 3) for i in range(0, len(buf) - fb + 1, fb)]
    return frames[-k:] if len(frames) >= k else frames


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def mask_of(f, plate, union):
    return union & (np.abs(f.astype(np.float32) - plate).max(axis=2) > 10)


def analyse_frames(head, tail, plate, union, phase):
    # head/tail are numpy frames (full-frame or patch composited)
    def m(f):
        return mask_of(f, plate, union)
    hm = [m(f) for f in head]; tm = [m(f) for f in tail]
    hb = hm[4:min(10, len(hm))]; tb = tm[max(0, len(tm)-10):max(1, len(tm)-4)]
    body = hb + tb
    if not body:
        return None
    areas = [int(x.sum()) for x in body]
    body_area = float(np.median(areas))
    if body_area < 500:
        return {"body_area": int(body_area), "fail": ""}
    ref_head = head[4] if len(head) > 4 else head[-1]
    ref_tail = tail[-5] if len(tail) >= 5 else tail[0]
    # body motion: adjacent body frames in the dog region
    motions = []
    for seq in (head[3:10], tail[-10:-3]):
        for i in range(1, len(seq)):
            motions.append(float(np.abs(seq[i].astype(np.float32) - seq[i-1]).max(axis=2)[union].mean()))
    motion = float(np.median(motions)) if motions else 0.0
    thresh = max(2.0 * motion, 6.0)
    # ramp frames 0..3 and last 4
    ramp = [(i, head[i], ref_head) for i in range(min(RAMP, len(head)))]
    ramp += [(len(tail) - RAMP + i, tail[i], ref_tail) for i in range(max(0, len(tail) - RAMP), len(tail))]
    min_ratio = 2.0; max_ghost = 0.0; dark_ratio_min = 2.0
    lref = luma(ref_head)
    for _, f, ref in ramp:
        if f.shape != ref.shape:
            continue
        mm = mask_of(f, plate, union)
        ar = float(mm.sum())
        ratio = ar / max(1.0, body_area)
        min_ratio = min(min_ratio, ratio)
        dog = np.abs(f.astype(np.float32) - ref).max(axis=2)[union]
        gh = float(dog.mean()) if dog.size else 0.0
        max_ghost = max(max_ghost, gh)
        # dark-fur fraction of the dog region (luma below 70), relative to body
        lf = luma(f)
        df = float((lf[union] < 70).mean()) if union.any() else 0.0
        db = float((lref[union] < 70).mean()) if union.any() else 0.0
        if db > 0.02:
            dark_ratio_min = min(dark_ratio_min, df / db)
    reasons = []
    if min_ratio < 0.9:
        reasons.append(f"fade {min_ratio:.2f}")
    if max_ghost > thresh:
        reasons.append(f"ghost {max_ghost:.1f}>{thresh:.1f}")
    if dark_ratio_min < 0.5:
        reasons.append(f"dark {dark_ratio_min:.2f}")
    return {"frames": len(head) + len(tail), "body_area": int(body_area),
            "min_area_ratio": round(min_ratio, 3), "max_ghost": round(max_ghost, 2),
            "body_motion": round(motion, 2), "ghost_thresh": round(thresh, 2),
            "dark_ratio": round(dark_ratio_min, 3) if dark_ratio_min <= 1.0 else None,
            "fail": ";".join(reasons)}


def endpoints(path, w, h, matrix="bt709", k=10):
    head = []; tail = []
    for f in C.decode_wh(path, w, h, matrix):
        head.append(f)
        tail.append(f)
        if len(head) > k:
            head.pop()
        if len(tail) > k:
            tail.pop(0)
    return head, tail


def scan_shipped():
    rows = []
    for _i, stem in enumerate(sorted(C.CLIPS), 1):
        if _i % 20 == 0:
            print("scan", _i, len(C.CLIPS), flush=True)
        phase = C.phase_of(stem); n = C.frames_of(stem)
        plate = C.load_plate(phase); union = ~C.load_static(stem)
        path = os.path.join(C.OUT, "exp", "colourfix3", "mikki_room_v2", "clips", stem + ".mp4")
        if not os.path.exists(path):
            rows.append({"stem": stem, "phase": phase, "fail": "missing"})
            continue
        head, tail = endpoints(path, C.W, C.H, "bt709", 10)
        r = analyse_frames(head, tail, plate, union, phase)
        rows.append({"stem": stem, "phase": phase, **(r or {"fail": "no-frames"})})
    out = os.path.join(E.WORK, "ramp_gate_shipped.csv")
    with open(out, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=["stem", "phase", "frames", "body_area", "min_area_ratio", "max_ghost",
                                           "body_motion", "ghost_thresh", "dark_ratio", "fail"])
        w.writeheader(); w.writerows(rows)
    bad = [r["stem"] for r in rows if r.get("fail")]
    print("shipped scanned", len(rows), "fail", len(bad))
    print("FAIL", ",".join(bad))
    return rows


def composite_frames(patch_frames, rect, plate, feather=32):
    x0, y0, x1, y1 = rect
    a, _ = E.alpha_dist(rect, feather); a3 = a[..., None]
    pr = plate[y0:y1, x0:x1].astype(np.float32)
    out = []
    for f in patch_frames:
        im = plate.copy()
        im[y0:y1, x0:x1] = (pr * (1 - a3) + f.astype(np.float32) * a3).astype(np.uint8)
        out.append(im)
    return out


def scan_v2():
    qa = json.load(open(os.path.join(C.OUT, "exp", "e4b_raw_v2", "mikki_room_v2", "QA.json"), encoding="utf8"))
    rows = []
    for stem, q in sorted(qa.items()):
        phase = C.phase_of(stem); n = C.frames_of(stem)
        plate = C.load_plate(phase); union = ~C.load_static(stem)
        path = os.path.join(C.OUT, "exp", "e4b_raw_v2", "mikki_room_v2", "clips", stem + ".mp4")
        if not os.path.exists(path):
            rows.append({"stem": stem, "phase": phase, "mode": q.get("mode"), "fail": "missing"})
            continue
        if q.get("mode") == "patch":
            rect = q["qa"]["rect"]; x0, y0, x1, y1 = rect
            head, tail = endpoints(path, x1-x0, y1-y0, "bt709", 10)
            head = composite_frames(head, rect, plate); tail = composite_frames(tail, rect, plate)
        else:
            head, tail = endpoints(path, C.W, C.H, "bt709", 10)
        r = analyse_frames(head, tail, plate, union, phase)
        rows.append({"stem": stem, "phase": phase, "mode": q.get("mode"), "hardJoin": q.get("hardJoin"),
                     **(r or {"fail": "no-frames"})})
    out = os.path.join(E.WORK, "ramp_gate_v2.csv")
    with open(out, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=["stem", "phase", "mode", "hardJoin", "body_area", "min_area_ratio",
                                           "max_ghost", "body_motion", "ghost_thresh", "dark_ratio", "fail"])
        w.writeheader(); w.writerows(rows)
    bad = [r["stem"] for r in rows if r.get("fail")]
    print("v2 scanned", len(rows), "fail", len(bad))
    print("FAIL", ",".join(bad))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "shipped"
    if what == "shipped":
        scan_shipped()
    else:
        scan_v2()
