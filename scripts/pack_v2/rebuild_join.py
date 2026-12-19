"""Full-frame frame writer and alignment measurement (from rebuild_join.py)."""
import os
import subprocess

import numpy as np

import paths as P
import e4b2_common as E
import rebuild_exact as R

C = E.C
EXPOSURE = int(P.cfg()["render"]["exposure_frames"])
CLIPS = str(P.work_root() / "unused_clips")


def _write_frames(proc, frames, phase, n, canon_first=None, canon_last=None,
                  field=None, exposure_target=None, collect=None, collect_room=None):
    """Write n frames. Exposure uses a buffered head so the target is measured on
    the same (field-corrected) body the encoder sees."""
    pl = C.load_plate(phase)
    t = 0
    last = None
    buf = []
    target = exposure_target
    for f, valid in frames:
        f = f.astype(np.float32)
        if valid is not None:
            f[~valid] = pl[~valid]
        w = C.bookend_weight(t, n)
        if w > 0 and (canon_first is not None or canon_last is not None):
            tgt = canon_first if t < C.RAMP else canon_last
            if tgt is not None:
                f = f * (1.0 - w) + tgt.astype(np.float32) * w
        if field is not None:
            f = f + field
        if t < EXPOSURE:
            buf.append(f.copy())
            last = f
            if t == EXPOSURE - 1:
                if target is None and collect_room is not None and collect_room.sum() >= 500:
                    bm = np.stack([b[collect_room].mean(axis=0) for b in buf[EXPOSURE // 2:]], 0)
                    target = np.median(bm, axis=0).astype(np.float32)
                for b in buf:
                    bb = b
                    if target is not None and collect_room is not None and collect_room.sum() >= 500:
                        off = np.clip(target - b[collect_room].mean(axis=0), -12.0, 12.0)
                        bb = b + off[None, None, :]
                    if collect is not None and collect_room is not None and collect_room.sum() >= 500:
                        collect.append(bb[collect_room].mean(axis=0))
                    C.write_frame(proc, bb)
                buf = []
        elif t >= n - EXPOSURE:
            if target is not None and collect_room is not None and collect_room.sum() >= 500:
                off = np.clip(target - f[collect_room].mean(axis=0), -12.0, 12.0)
                f = f + off[None, None, :]
            if collect is not None and collect_room is not None and collect_room.sum() >= 500:
                collect.append(f[collect_room].mean(axis=0))
            C.write_frame(proc, f)
            last = f
        else:
            if collect is not None and collect_room is not None and collect_room.sum() >= 500:
                collect.append(f[collect_room].mean(axis=0))
            C.write_frame(proc, f)
            last = f
        t += 1
        if t >= n:
            break
    if buf and last is not None:
        if target is None and collect_room is not None and collect_room.sum() >= 500:
            bm = np.stack([b[collect_room].mean(axis=0) for b in buf[max(0, len(buf) // 2):]], 0)
            target = np.median(bm, axis=0).astype(np.float32)
        for b in buf:
            bb = b
            if target is not None and collect_room is not None and collect_room.sum() >= 500:
                off = np.clip(target - b[collect_room].mean(axis=0), -12.0, 12.0)
                bb = b + off[None, None, :]
            if collect is not None and collect_room is not None and collect_room.sum() >= 500:
                collect.append(bb[collect_room].mean(axis=0))
            C.write_frame(proc, bb)
            last = b
    while t < n and last is not None:
        C.write_frame(proc, last); t += 1
    if t != n:
        raise RuntimeError(f"{n} frames expected, wrote {t}")


def measure_alignment(stem, phase, room, n):
    path = os.path.join(CLIPS, stem + ".mp4")
    pl = C.load_plate(phase)
    idxs = sorted(set([0, n // 2, n - 1]))
    s = "+".join(f"eq(n,{i})" for i in idxs)
    vf = (f"select='{s}',scale=in_range=tv:out_range=pc:in_color_matrix=bt709:"
          "out_color_matrix=bt709,format=rgb24")
    fb = C.W * C.H * 3
    pr = subprocess.run([C.FFMPEG, "-v", "error", "-i", path, "-vf", vf,
                         "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if pr.returncode != 0:
        return None
    buf = pr.stdout
    lv = []
    for k in range(len(idxs)):
        f = np.frombuffer(buf[k * fb:(k + 1) * fb], np.uint8).reshape(C.H, C.W, 3).astype(np.float32)
        lv.append(f[room].mean(axis=0))
    plv = pl[room].mean(axis=0)
    d = [np.abs(np.asarray(x) - plv).max() for x in lv]
    return {"levels": [[round(float(v), 2) for v in x] for x in lv],
            "plate": [round(float(v), 2) for v in plv],
            "max_abs": round(float(max(d)), 2)}
