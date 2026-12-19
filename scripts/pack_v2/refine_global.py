"""Targeted refinement for a full-frame clip whose global-offset build failed
the full-frame gate (MK-H-09 in v2.2: marginal 0.2-0.5 level step at an end).

Closed loop, still one encode from the raw per iteration:
  build from raw with stored constant field + 16-frame exposure match + per-frame
  global extra offset -> decode, measure static-room error to plate -> add
  0.5*smooth(clip(err,-2,2)) to extra (loop wrap: taper delta over last 16) ->
  accept when the existing full-frame gate passes (max 5 passes).
Adapted from out/exp/_work/e4b_raw_v2/refine_global.py; same math.
"""
import os

import numpy as np

import paths as P
import e4b2_common as E
import canon as B
import rebuild_exact as R
import rebuild_join as J

C = E.C
_RENDER = P.cfg()["render"]
EXP = int(_RENDER["exposure_frames"])
_PLATE = {}


def plate(phase):
    if phase not in _PLATE:
        _PLATE[phase] = C.load_plate(phase)
    return _PLATE[phase]


def smooth(a, k=3):
    if len(a) < 3:
        return a.copy()
    out = a.copy(); half = k // 2
    for i in range(len(a)):
        lo = max(0, i - half); hi = min(len(a), i + half + 1)
        out[i] = a[lo:hi].mean(axis=0)
    return out


def write_shifted(proc, frames, stem, phase, n, a_s, a_e, field, extra):
    pl = plate(phase)
    static = C.load_static(stem); room = static & ~C.dilate(~static, 24)
    t = 0; last = None; buf = []; target = None
    for f, valid in frames:
        f = f.astype(np.float32)
        if valid is not None:
            f[~valid] = pl[~valid]
        w = C.bookend_weight(t, n)
        if w > 0 and (a_s is not None or a_e is not None):
            tgt = a_s if t < C.RAMP else a_e
            if tgt is not None:
                f = f * (1.0 - w) + tgt.astype(np.float32) * w
        f = f + field
        if t < EXP:
            buf.append(f)
            if t == EXP - 1:
                bm = np.stack([b[room].mean(axis=0) for b in buf[EXP // 2:]], 0)
                target = np.median(bm, axis=0).astype(np.float32)
                for j, b in enumerate(buf):
                    off = np.clip(target - b[room].mean(axis=0), -12.0, 12.0)
                    C.write_frame(proc, b + off[None, None, :] + extra[j][None, None, :])
                buf = []
            last = f
        elif t >= n - EXP:
            off = np.clip(target - f[room].mean(axis=0), -12.0, 12.0) if target is not None else 0.0
            C.write_frame(proc, f + off[None, None, :] + extra[t][None, None, :]); last = f
        else:
            C.write_frame(proc, f + extra[t][None, None, :]); last = f
        t += 1
        if t >= n:
            break
    while t < n and last is not None:
        C.write_frame(proc, last); t += 1
    if t != n:
        raise RuntimeError(f"{n} frames expected, wrote {t}")


def measure(clips_dir, stem, n, room, desired):
    m = []
    for i, f in enumerate(C.decode_wh(os.path.join(clips_dir, stem + ".mp4"),
                                      C.W, C.H, "bt709")):
        m.append(f.astype(np.float32)[room].mean(axis=0))
        if i + 1 >= n:
            break
    m = np.stack(m, 0)
    return m, (desired - m)


def build_once(clips_dir, stem, rec, n, phase, a_s, a_e, field, extra):
    out = os.path.join(clips_dir, stem + ".mp4")
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    write_shifted(proc, C.raw_aligned_frames(stem, phase), stem, phase, n,
                  a_s, a_e, field, extra)
    E.enc_finish(proc, out, out + ".tmp.mp4")


def refine_one(stem, rec, clips_dir, max_pass=5):
    """Returns the fields to merge into rec (refined/refine_pass/ff_gate/...)."""
    n = int(rec["frames"]); phase = C.phase_of(stem)
    pl = plate(phase)
    static = C.load_static(stem); room = static & ~C.dilate(~static, 24)
    desired = pl[room].mean(axis=0)
    pose_s = C.CLIPS[stem].get("poseStart"); pose_e = C.CLIPS[stem].get("poseEnd")
    loop = R.is_loop(stem); hard = bool(rec.get("hardJoin"))
    a_s = a_e = None
    if not hard:
        if loop:
            a_s = a_e = R.first_aligned_frame(stem, phase); hard = a_s is None
        else:
            if pose_s in B.CUSHION_POSES:
                a_s = B.canon_for(phase, pose_s)
            if pose_e in B.CUSHION_POSES:
                a_e = B.canon_for(phase, pose_e)
            hard = (a_s is None) or (a_e is None)
    field = np.broadcast_to(
        np.asarray(rec["join_field"]["offset"], np.float32),
        (C.H, C.W, 3)).astype(np.float32).copy()
    extra = np.zeros((n, 3), np.float32)
    best = None
    g = None
    for k in range(max_pass):
        build_once(clips_dir, stem, rec, n, phase, a_s, a_e, field, extra)
        g = R.gate_fullframe(stem, os.path.join(clips_dir, stem + ".mp4"),
                             hard, pre_seam=None)
        m, err = measure(clips_dir, stem, n, room, desired)
        hist = {"pass": k + 1, "gate": g.get("ok"), "reasons": g.get("reasons"),
                "head": [round(float(v), 2) for v in m[:EXP].mean(0)],
                "tail": [round(float(v), 2) for v in m[-EXP:].mean(0)],
                "err_absmax": round(float(np.abs(err).max()), 3)}
        best = hist
        if g.get("ok"):
            return {"refined": True, "refine_pass": k + 1, "ff_gate": g,
                    "refine_offset_max": [round(float(np.abs(extra[:, c]).max()), 3)
                                          for c in range(3)],
                    "align": J.measure_alignment(stem, phase, room, n),
                    "history": [hist]}
        extra = extra + 0.5 * smooth(np.clip(err, -2.0, 2.0), 3)
        if any(str(r).startswith("wrap") for r in (g.get("reasons") or [])):
            h = m[:EXP].mean(axis=0); tl = m[-EXP:].mean(axis=0)
            delta = h - tl
            taper = np.arange(1, EXP + 1, dtype=np.float32) / EXP
            extra[n - EXP:] += taper[:, None] * delta[None, :]
        extra = np.clip(extra, -6.0, 6.0)
    return {"refined": True, "refine_pass": max_pass, "ff_gate": g,
            "refine_offset_max": [round(float(np.abs(extra[:, c]).max()), 3)
                                  for c in range(3)],
            "align": J.measure_alignment(stem, phase, room, n),
            "history": [best]}
