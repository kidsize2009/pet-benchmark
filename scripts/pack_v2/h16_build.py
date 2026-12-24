# -*- coding: utf-8 -*-
"""Stage 6c step 2: rebuild MK-H-16 from the b3-fix retake-v2 raw.

Same raw-based pipeline as v2.2:
  * per-take registration against the day plate (identity if <=0.5 px);
  * edge-aware 5c fill of the no-source warp band if a transform is applied;
  * bookend to the standing canon (first/last 4 frames);
  * phase variants morning / day / evening (bedtime aliases evening);
  * patch mode if the patch gate passes, otherwise full frame;
  * global per-channel offset + 16-frame per-frame exposure match.
Outputs clips to build/stage6c/h16_clips/ and QA/registration JSON to build/stage6c/.
"""
import os, sys, json, re, time, shutil, tempfile, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as P
import edge_fix as EF
import s6_common as S6C

C = S6C.C
E = S6C.E
R = S6C.R
J = S6C.J
WL = np.array([0.299, 0.587, 0.114], np.float32)
ROOT = str(P.REPO_ROOT)
RAW = P.repo_path(P.cfg()["paths"]["h16"]["raw"])
_STAGE = P.work_root() / "stage6c"
OUTDIR = str(_STAGE / "h16_clips")
MASKDIR = str(_STAGE / "masks")
TMP = str(_STAGE / "tmp" / "h16")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(MASKDIR, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
S6C.TMP = TMP

STEMS = {"MK-H-16": "day", "MK-H-16__morning": "morning", "MK-H-16__evening": "evening"}
EDGE_FEATHER = int(P.cfg()["render"]["edge_feather"])


def raw_count(path):
    r = __import__("subprocess").run(
        [C.FFMPEG, "-hide_banner", "-loglevel", "info", "-i", path, "-an",
         "-vf", "showinfo", "-f", "null", "-"],
        stdout=__import__("subprocess").PIPE, stderr=__import__("subprocess").PIPE)
    ns = [int(x) for x in re.findall(r"\bn:\s*(\d+)\b", r.stderr.decode("utf8", "replace"))]
    return max(ns) + 1 if ns else 0


def decode_selected(path, idxs):
    import subprocess
    s = "+".join(f"eq(n\\,{i})" for i in idxs)
    vf = (f"select='{s}',scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
          "out_color_matrix=smpte170m,format=rgb24")
    fb = C.W * C.H * 3
    pr = subprocess.run([C.FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                         "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if pr.returncode != 0:
        raise RuntimeError("decode failed: " + pr.stderr.decode("utf8", "replace")[-300:])
    n = len(pr.stdout) // fb
    return [np.frombuffer(pr.stdout[i * fb:(i + 1) * fb], np.uint8)
            .reshape(C.H, C.W, 3).astype(np.float32) for i in range(n)]


def bilinear(img, u, v):
    x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, C.W - 1); y1 = np.clip(y0 + 1, 0, C.H - 1)
    x0 = np.clip(x0, 0, C.W - 1); y0 = np.clip(y0, 0, C.H - 1)
    tx = u - x0; ty = v - y0
    a = img[y0, x0]; b = img[y0, x1]; c = img[y1, x0]; d = img[y1, x1]
    return (a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + d * tx * ty)


def fit_transform(med, plate_l, room):
    ys, xs = np.nonzero(room)
    step = max(1, len(xs) // 40000)
    ys = ys[::step].astype(np.float64); xs = xs[::step].astype(np.float64)
    gy, gx = np.gradient(med)
    tgt = plate_l[ys.astype(int), xs.astype(int)]
    q = np.array([1.0, 0.0, 0.0])
    for _ in range(40):
        a, tx, ty = q
        u = a * xs + tx; v = a * ys + ty
        val = bilinear(med, u, v)
        gxv = bilinear(gx, u, v); gyv = bilinear(gy, u, v)
        r = val - tgt
        wgt = np.where(np.abs(r) <= 8.0, 1.0, 8.0 / np.maximum(np.abs(r), 1e-6))
        Jm = np.stack([gxv * xs + gyv * ys, gxv, gyv], 1)
        A = Jm.T @ (Jm * wgt[:, None]) + np.diag([1e-6, 1e-6, 1e-6])
        b = -(Jm * wgt[:, None]).T @ r
        try:
            dq = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break
        dq = np.clip(dq, -np.array([5e-3, 2.0, 2.0]), np.array([5e-3, 2.0, 2.0]))
        q = q + dq
        q[0] = np.clip(q[0], 0.95, 1.05)
        q[1] = np.clip(q[1], -40, 40); q[2] = np.clip(q[2], -40, 40)
        if np.abs(dq).max() < 1e-5:
            break
    return q, len(xs)


def room_mae(frames, plate_l, room, p=None):
    acc = 0.0
    for f in frames:
        if p is not None:
            coords = C.warp_coords([p[0], 0.0, p[1], 0.0, p[0], p[2]])
            fw, valid = C.warp_frame(f, coords, mode="bilinear")
        else:
            fw, valid = f, None
        d = np.abs((fw.astype(np.float32) @ WL) - plate_l)
        m = room if valid is None else (room & valid)
        acc += float(d[m].mean())
    return acc / max(1, len(frames))


# ------------------------------------------------------------------ main state
STATE = {}


def compute_registration(n, orig_union):
    plate = C.load_plate("day")
    plate_l = plate @ WL
    room = ~C.dilate(orig_union, 24)
    idxs = sorted(set(np.linspace(12, n - 12, 13).round().astype(int).tolist()))
    frames = decode_selected(RAW, idxs)
    med = np.median(np.stack([f @ WL for f in frames], 0), axis=0)
    q, npts = fit_transform(med, plate_l, room)
    disp = max(abs(q[1]), abs(q[2]), abs(q[0] - 1.0) * max(C.W, C.H))
    use_identity = disp <= 0.5
    p = None if use_identity else [float(q[0]), 0.0, float(q[1]), 0.0, float(q[0]), float(q[2])]
    before = room_mae(frames, plate_l, room, None)
    after_m = room_mae(frames, plate_l, room, q)
    after = before if use_identity else after_m
    reg = {
        "take": "MK-H-16", "version": "b3-fix retake-v2", "phase": "day",
        "raw": os.path.relpath(RAW, ROOT), "frames": n,
        "scale": round(float(q[0]), 6), "tx": round(float(q[1]), 4),
        "ty": round(float(q[2]), 4), "max_disp_px": round(float(disp), 3),
        "applied": "identity" if use_identity else "measured",
        "transform": None if use_identity else [round(v, 6) for v in p],
        "room_mae_before": round(before, 3),
        "room_mae_after_measured": round(after_m, 3),
        "room_mae_after_applied": round(after, 3),
        "room_px": int(room.sum()), "fit_points": npts, "sample_frames": idxs,
    }
    return reg, p


def compute_swept_mask(n, p):
    plate = C.load_plate("day")
    idxs = sorted(set(np.linspace(min(12, max(0, n - 2)), max(1, n - 12), 31)
                      .round().astype(int).tolist()))
    samples = decode_selected(RAW, idxs)
    coords = C.warp_coords(np.array(p, np.float32)) if p is not None else None
    al = []
    for f in samples:
        if coords is not None:
            fw, _v = C.warp_frame(f.astype(np.uint8), coords, mode="bilinear")
            fw = fw.astype(np.float32)
        else:
            fw = f
        al.append(fw)
    bg = np.median(np.stack(al[::max(1, len(al) // 17)], 0), axis=0)
    union = np.zeros((C.H, C.W), bool)
    cnt = 0
    for f in C.decode_rgb(RAW, "smpte170m"):
        if coords is not None:
            fw, _v = C.warp_frame(f, coords, mode="bilinear")
            fw = fw.astype(np.float32)
        else:
            fw = f.astype(np.float32)
        d0 = fw - bg
        shift = np.median(d0.reshape(-1, 3)[::7], axis=0)
        dev = np.abs(d0 - shift[None, None, :]).max(axis=2) > 25.0
        union |= dev
        cnt += 1
        if cnt >= n:
            break
    # ignore stray light-flicker pixels outside the standing cushion zone
    zone = np.zeros_like(union)
    zone[650:1230, 0:600] = True
    union &= zone
    union = EF.dilate_bool(union, 4)
    path = os.path.join(MASKDIR, "MK-H-16_retake.bits")
    np.packbits(union.reshape(-1)).tofile(path)
    ys, xs = np.nonzero(union)
    return union, path, {"px": int(union.sum()), "bbox": [int(xs.min()), int(ys.min()),
                                                         int(xs.max()), int(ys.max())],
                         "frames": cnt}


def load_bits(path):
    bits = np.fromfile(path, dtype=np.uint8)
    return np.unpackbits(bits)[:C.W * C.H].reshape(C.H, C.W).astype(bool)


# ------------------------------------------------------------- registry hooks
def install_hooks(union, p, n, rn, bbox_y0):
    global H16_UNION, H16_P, H16_N, H16_RN
    H16_UNION, H16_P, H16_N, H16_RN = union, p, n, rn
    orig_union = C.load_union
    orig_static = C.load_static
    orig_raw_for = C.raw_for

    def load_union(stem):
        if stem in STEMS:
            return H16_UNION
        return orig_union(stem)

    def load_static(stem):
        if stem in STEMS:
            return ~H16_UNION
        return orig_static(stem)

    def raw_for(stem):
        if stem in STEMS:
            note = "b3-fix retake-v2 registered"
            return RAW, H16_P, note
        return orig_raw_for(stem)

    C.load_union = load_union
    C.load_static = load_static
    C.raw_for = raw_for
    for stem, phase in STEMS.items():
        C.CLIPS[stem] = {"stem": stem, "phase": phase, "frames": n,
                         "poseStart": "standing", "poseEnd": "standing",
                         "family": "wiggle", "in_manifest": True}
        E.CENSUS[stem] = {"stem": stem, "patch_rect": rn,
                          "bbox_y0": str(bbox_y0), "patch_rect_source": "stage6c"}


# -------------------------------------------------------------- edge / fill
_ALPHA = None


def feather_alpha():
    global _ALPHA
    if _ALPHA is not None:
        return _ALPHA
    if H16_P is None:
        _ALPHA = None
        return None
    valid = C.warp_coords(np.array(H16_P, np.float32))[4]
    inv = ~valid
    a = inv.astype(np.float32)
    prev = inv.copy()
    for i in range(1, EDGE_FEATHER + 1):
        cur = C.dilate(inv, i)
        a[cur & ~prev] = 1.0 - i / float(EDGE_FEATHER + 1)
        prev = cur
    _ALPHA = a
    return _ALPHA


def plate_fill_canon(img, phase):
    a = feather_alpha()
    if a is None:
        return img
    pl = C.load_plate(phase)
    return (img.astype(np.float32) * (1.0 - a[..., None]) + pl * a[..., None]).astype(np.float32)


class FrameStream:
    def __init__(self, stem, phase=None):
        self.phase = phase or C.phase_of(stem)
        self.ratio = (C.phase_ratio(self.phase) if self.phase in ("morning", "evening") else None)
        self.coords = C.warp_coords(np.array(H16_P, np.float32)) if H16_P is not None else None
        self.fa = feather_alpha()
        self.plate = C.load_plate(self.phase)
        self.fb = C.W * C.H * 3
        self.cmd = [C.FFMPEG, "-v", "error", "-i", RAW,
                    "-vf", ("scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:"
                            "out_color_matrix=smpte170m,format=rgb24"),
                    "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = __import__("subprocess").Popen(self.cmd, stdout=__import__("subprocess").PIPE,
                                                   stderr=__import__("subprocess").PIPE,
                                                   bufsize=self.fb)
        self.n = 0
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        chunk = self.proc.stdout.read(self.fb)
        if len(chunk) < self.fb:
            self.close()
            raise StopIteration
        frame = np.frombuffer(chunk, np.uint8).reshape(C.H, C.W, 3)
        if self.coords is not None:
            f, valid = C.warp_frame(frame, self.coords)
            f = f.astype(np.float32)
            if self.ratio is not None:
                f = f * self.ratio
            f = EF.fill_edge(f, valid, H16_UNION, self.plate, feather_alpha=self.fa)
        else:
            f = frame.astype(np.float32)
            if self.ratio is not None:
                f = f * self.ratio
        self.n += 1
        return f, None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try: self.proc.kill()
        except Exception: pass
        try: self.proc.stdout.close()
        except Exception: pass
        try: self.proc.stderr.close()
        except Exception: pass
        try: self.proc.wait(timeout=5)
        except Exception: pass

    def __del__(self):
        try: self.close()
        except Exception: pass


def frames6(stem, phase=None):
    return FrameStream(stem, phase)


def standing_canon(phase):
    img = S6C.W.B.canon_for(phase, "standing")
    if img is None:
        raise RuntimeError("no standing canon for " + phase)
    return plate_fill_canon(img.astype(np.float32), phase)


def fit_global6(stem, phase, n):
    pl = C.load_plate(phase)
    static = C.load_static(stem)
    room = static & ~C.dilate(~static, 24)
    EXPOSURE = R.EXPOSURE
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    k = min(12, max(1, hi - lo))
    idxs = set(np.linspace(lo, hi - 1, k).round().astype(int).tolist())
    tmpd = tempfile.mkdtemp(prefix="h16g_", dir=TMP)
    try:
        trial = os.path.join(tmpd, "trial.mp4")
        proc = E.enc_start(trial + ".tmp.mp4", C.W, C.H)
        written = 0
        stop = max(idxs)
        for t, (f, _v) in enumerate(frames6(stem, phase)):
            if t in idxs:
                C.write_frame(proc, f); written += 1
            if t >= stop:
                break
        if written != len(idxs):
            raise RuntimeError("trial wrote %d/%d" % (written, len(idxs)))
        E.enc_finish(proc, trial, trial + ".tmp.mp4")
        acc = np.zeros(3, np.float64); cnt = 0
        for f in C.decode_wh(trial, C.W, C.H, "bt709"):
            acc += (pl - f.astype(np.float32))[room].mean(axis=0); cnt += 1
        d = (acc / max(cnt, 1)).astype(np.float32)
        field = np.broadcast_to(d, (C.H, C.W, 3)).astype(np.float32).copy()
        return field, {"frames": cnt, "offset": [round(float(v), 3) for v in d],
                       "field_mean": [round(float(v), 3) for v in d],
                       "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                       "room_px": int(room.sum())}
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def build_fullframe(stem, out):
    phase = C.phase_of(stem)
    n = H16_N
    canon = standing_canon(phase)
    room = C.load_static(stem) & ~C.dilate(~C.load_static(stem), 24)
    field, fstats = fit_global6(stem, phase, n)
    col = []
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    J._write_frames(proc, frames6(stem, phase), phase, n,
                    canon_first=canon, canon_last=canon, field=field,
                    collect=col, collect_room=room)
    E.enc_finish(proc, out, out + ".tmp.mp4")
    g = R.gate_fullframe(stem, out, False, pre_seam=(col, col))
    return {"mode": "fullframe", "hardJoin": False, "frames": n,
            "reason": "standing canon bookend + global level match",
            "ff_gate": g, "join_field": fstats, "align": {"max_abs": None}}


def _crop(f, rect):
    x0, y0, x1, y1 = rect
    return f[y0:y1, x0:x1]


def _offset_patch(stem, rect, n, tmpd):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    phase = C.phase_of(stem)
    pl = C.load_plate(phase)[y0:y1, x0:x1]
    static = C.load_static(stem)[y0:y1, x0:x1]
    union = C.load_union(stem)[y0:y1, x0:x1]
    room = static & ~C.dilate(union, 24)
    if room.sum() < 200:
        return None, {"room_px": int(room.sum())}, None
    EXPOSURE = R.EXPOSURE
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    k = min(12, max(1, hi - lo))
    idxs = sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))
    trial = os.path.join(tmpd, "trial.mp4")
    proc = E.enc_start(trial + ".tmp.mp4", w, h)
    for t, (f, _v) in enumerate(frames6(stem, phase)):
        if t in idxs:
            C.write_frame(proc, _crop(f, rect))
        if t >= idxs[-1]:
            break
    E.enc_finish(proc, trial, trial + ".tmp.mp4")
    acc = np.zeros(3, np.float64); body = []; cnt = 0
    for f in C.decode_wh(trial, w, h, "bt709"):
        ff = f.astype(np.float32)
        acc += (pl - ff)[room].mean(axis=0)
        body.append(ff[room].mean(axis=0))
        cnt += 1
    off = (acc / max(cnt, 1)).astype(np.float32)
    target = np.median(np.stack(body, 0), axis=0).astype(np.float32) + off
    return off, {"mode": "global_offset", "offset": [round(float(v), 3) for v in off],
                 "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                 "room_px": int(room.sum()), "frames": cnt, "_target": target}, trial


def build_patch(stem, rect, out):
    phase = C.phase_of(stem)
    n = H16_N
    canon = standing_canon(phase)
    tmpd = tempfile.mkdtemp(prefix="h16p_", dir=TMP)
    try:
        off, stats, trial = _offset_patch(stem, rect, n, tmpd)
        if off is None:
            return None, None, stats
        target = stats.pop("_target")
        field = np.broadcast_to(off, (rect[3] - rect[1], rect[2] - rect[0], 3)).astype(np.float32).copy()
        col = []

        def crops():
            for t, (f, _v) in enumerate(frames6(stem, phase)):
                wgt = C.bookend_weight(t, n)
                if wgt > 0:
                    f = f * (1.0 - wgt) + canon * wgt
                yield _crop(f, rect), None

        R.encode_patch_frames(stem, rect, crops(), field, out, exposure=True,
                              exposure_target=target, n_eff=n, room_collect=col)
        g = R.gate_patch(stem, rect, out, trial, n_eff=n, pre_seam=col)
        return g["ok"], g, stats
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def build_one(stem, rect):
    t0 = time.time()
    out = os.path.join(OUTDIR, stem + ".mp4")
    phase = C.phase_of(stem)
    patch_reason = ""
    if rect is not None and phase != "morning":
        try:
            ok, g, stats = build_patch(stem, rect, out)
        except Exception as exc:
            ok, g, stats = False, {"reasons": ["patch build error %r" % (exc,)]}, {}
        if ok:
            return {"mode": "patch", "hardJoin": False, "gate": g,
                    "field": stats, "frames": H16_N, "rect_name": H16_RN,
                    "sec": round(time.time() - t0, 1)}
        patch_reason = "patch failed: " + ";".join(g.get("reasons") or [])
        try: os.remove(out)
        except OSError: pass
    elif phase == "morning":
        patch_reason = "morning is full-frame per the v2 rule"
    elif rect is None:
        patch_reason = "census FULL"
    rec = build_fullframe(stem, out)
    if patch_reason:
        rec["reason"] = patch_reason
    rec["sec"] = round(time.time() - t0, 1)
    return rec


def main():
    n = raw_count(RAW)
    print("raw", RAW, "frames", n)
    orig_union = C.load_union("MK-H-16")   # provisional room mask for registration
    reg, p = compute_registration(n, orig_union)
    print("registration:", json.dumps(reg, ensure_ascii=False))
    union, mask_path, mask_stats = compute_swept_mask(n, p)
    print("swept mask:", mask_stats)
    bbox = mask_stats["bbox"]
    rn = S6C.W.choose_rect((bbox[0], bbox[1], bbox[2] + 1, bbox[3] + 1))
    if rn in ("R1", "R2") and bbox[1] >= 810:
        rn = rn + "n"
    if rn not in E.RECTS:
        rn = "FULL"
    rect = None if rn == "FULL" else tuple(E.RECTS[rn])
    print("rect", rn, rect)
    install_hooks(union, p, n, rn, bbox[1])
    qa = {}
    for stem in STEMS:
        rec = build_one(stem, rect)
        rec["_stage"] = "6c"
        qa[stem] = rec
        g = rec.get("gate") or rec.get("ff_gate") or {}
        print(stem, rec["mode"], "ok=", g.get("ok"), "reasons", g.get("reasons"),
              "sec", rec.get("sec"))
        json.dump(qa, open(os.path.join(str(_STAGE), "h16_qa.json"), "w", encoding="utf8"),
                  ensure_ascii=False, indent=2)
        json.dump({"registration": reg, "mask": mask_stats, "rect_name": rn,
                   "rect": list(rect) if rect else None},
                  open(os.path.join(str(_STAGE), "h16_meta.json"), "w", encoding="utf8"),
                  ensure_ascii=False, indent=2)
    # compact QA with stage fields
    for stem, rec in qa.items():
        rec.pop("_stage", None)
        rec["stage"] = "6c"
        rec["registration"] = reg["applied"]
    json.dump(qa, open(os.path.join(str(_STAGE), "h16_qa.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=2)
    json.dump({"registration": reg, "mask": mask_stats, "rect_name": rn,
               "rect": list(rect) if rect else None},
              open(os.path.join(str(_STAGE), "h16_meta.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
