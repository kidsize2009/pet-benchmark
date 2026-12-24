"""Preparation of deterministic stage inputs (masks, rects, registration).

Writes only under the configured work dir (default build/pack_v2_work).
"""
import json
import os
import sys


def _loops_register_take(take):
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths as P
    import s5_spec as S
    import e4b2_common as E
    C = E.C
    WL = np.array([0.299, 0.587, 0.114], np.float32)
    SAMPLE = list(range(12, 109, 8))

    def luma(rgb):
        return rgb @ WL

    def bilinear(img, u, v):
        x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
        x1 = np.clip(x0 + 1, 0, C.W - 1); y1 = np.clip(y0 + 1, 0, C.H - 1)
        x0 = np.clip(x0, 0, C.W - 1); y0 = np.clip(y0, 0, C.H - 1)
        tx = u - x0; ty = v - y0
        a = img[y0, x0]; b = img[y0, x1]; c = img[y1, x0]; d = img[y1, x1]
        return (a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty
                + d * tx * ty)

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
            raise RuntimeError(f"decode {path}: {pr.stderr.decode('utf8', 'replace')[-300:]}")
        n = len(pr.stdout) // fb
        return [np.frombuffer(pr.stdout[i * fb:(i + 1) * fb], np.uint8)
                .reshape(C.H, C.W, 3).astype(np.float32) for i in range(n)]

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
            J = np.stack([gxv * xs + gyv * ys, gxv, gyv], 1)
            A = J.T @ (J * wgt[:, None]) + np.diag([1e-6, 1e-6, 1e-6])
            b = -(J * wgt[:, None]).T @ r
            try:
                dq = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                break
            lim = np.array([5e-3, 2.0, 2.0])
            dq = np.clip(dq, -lim, lim)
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
            d = np.abs(luma(fw) - plate_l)
            m = room if valid is None else (room & valid)
            acc += float(d[m].mean())
        return acc / max(1, len(frames))

    masks = str(P.work_root() / "stage5" / "masks")
    ph = dict(S.TAKES)[take]
    path = S.raw_path(take)
    plate = C.load_f32(P.repo_path(P.cfg()["paths"]["base"]["plates"][ph]))
    plate_l = luma(plate)
    bits = __import__("numpy").fromfile(os.path.join(masks, C.safe(take) + ".bits"),
                                        dtype=np.uint8)
    union = np.unpackbits(bits)[:C.W * C.H].reshape(C.H, C.W).astype(bool)
    room = ~C.dilate(union, 24)
    frames = decode_selected(path, SAMPLE)
    med = np.median(np.stack([luma(f) for f in frames], 0), axis=0)
    q, npts = fit_transform(med, plate_l, room)
    disp = max(abs(q[1]), abs(q[2]), abs(q[0] - 1.0) * max(C.W, C.H))
    use_identity = disp <= 0.5
    p = None if use_identity else q
    before = room_mae(frames, plate_l, room, None)
    after_measured = room_mae(frames, plate_l, room, q)
    after_applied = before if use_identity else after_measured
    pub = {
        "take": take, "phase": ph,
        "scale": round(float(q[0]), 6), "tx": round(float(q[1]), 4),
        "ty": round(float(q[2]), 4),
        "max_disp_px": round(float(disp), 3),
        "applied": "identity" if use_identity else "measured",
        "transform": None if use_identity else [round(float(v), 6) for v in
                                                (q[0], 0.0, q[1], 0.0, q[0], q[2])],
        "room_mae_before": round(before, 3),
        "room_mae_after_measured": round(after_measured, 3),
        "room_mae_after_applied": round(after_applied, 3),
        "room_px": int(room.sum()), "fit_points": npts,
    }
    return take, pub


def prepare_loops(workers=4):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths as P
    import s5_spec as S
    import s5_common as W
    W.prepare_masks()
    takes = [t for t, _ in S.TAKES] + [t for t, _, _ in S.REVERSED]
    stems = sorted({S.REV_SRC.get(t, t) for t in takes})
    res = {}
    if workers <= 1:
        for t in stems:
            _t, pub = _loops_register_take(t)
            res[_t] = pub
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_loops_register_take, t) for t in stems]
            for f in as_completed(futs):
                t, pub = f.result()
                res[t] = pub
    out_json = P.work_root() / "stage5b" / "registration.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_json, "w", encoding="utf8"), indent=1, sort_keys=True)
    lines = ["# loops-20 per-take registration", "",
             "Static room only (dog/motion mask dilated out, 24 px); isotropic affine "
             "raw <- pack fitted on the median of 13 body frames. Identity is used when "
             "the max displacement is <= 0.5 px.", "",
             "| take | phase | scale | tx | ty | disp px | applied | room MAE before | after |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for t in sorted(res):
        r = res[t]
        lines.append(f"| {t} | {r['phase']} | {r['scale']:.6f} | {r['tx']} | {r['ty']} | "
                     f"{r['max_disp_px']} | {r['applied']} | {r['room_mae_before']} | "
                     f"{r['room_mae_after_applied']} |")
    open(str(out_json).replace(".json", ".md"), "w", encoding="utf8").write(
        "\n".join(lines) + "\n")
    return res


def prepare_a1():
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths as P
    import s6_common as W
    import s6_spec as S
    C = W.C
    rects = {}
    for take in W.TAKE_META:
        u = np.zeros((C.H, C.W), bool)
        for x0, y0, x1, y1 in S.boxes(take):
            u[y0:y1, x0:x1] = True
        np.packbits(u.reshape(-1)).tofile(W.mask_path(take))
        ys, xs = np.nonzero(u)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        rects[take] = W.W.choose_rect(bbox)
    json.dump(rects, open(W.RECTS, "w", encoding="utf8"), indent=1, sort_keys=True)
    for stem in W.STEM_META:
        W.E.CENSUS[stem]["patch_rect"] = rects[W.STEM_META[stem]["take"]]
        W.W.RECTS_MAP[stem] = W.E.CENSUS[stem]["patch_rect"]

    WL = np.array([0.299, 0.587, 0.114], np.float32)
    N_SAMPLE = 13
    DAY_PLATE = P.repo_path(P.cfg()["paths"]["base"]["plates"]["day"])

    def luma(rgb):
        return rgb @ WL

    def bilinear(img, u, v):
        x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
        x1 = np.clip(x0 + 1, 0, C.W - 1); y1 = np.clip(y0 + 1, 0, C.H - 1)
        x0 = np.clip(x0, 0, C.W - 1); y0 = np.clip(y0, 0, C.H - 1)
        tx = u - x0; ty = v - y0
        a = img[y0, x0]; b = img[y0, x1]; c = img[y1, x0]; d = img[y1, x1]
        return (a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty
                + d * tx * ty)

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
            raise RuntimeError(f"decode {path}: {pr.stderr.decode('utf8', 'replace')[-300:]}")
        n = len(pr.stdout) // fb
        return [np.frombuffer(pr.stdout[i * fb:(i + 1) * fb], np.uint8)
                .reshape(C.H, C.W, 3).astype(np.float32) for i in range(n)]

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
            J = np.stack([gxv * xs + gyv * ys, gxv, gyv], 1)
            A = J.T @ (J * wgt[:, None]) + np.diag([1e-6, 1e-6, 1e-6])
            b = -(J * wgt[:, None]).T @ r
            try:
                dq = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                break
            lim = np.array([5e-3, 2.0, 2.0])
            dq = np.clip(dq, -lim, lim)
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
            d = np.abs(luma(fw) - plate_l)
            m = room if valid is None else (room & valid)
            acc += float(d[m].mean())
        return acc / max(1, len(frames))

    plate = C.load_f32(DAY_PLATE)
    plate_l = luma(plate)
    res = {}
    for take in W.TAKE_META:
        n = W.TAKE_META[take]["frames"]
        path = S.take_raw(take)
        union = W.mask_take(take)
        room = ~C.dilate(union, 24)
        idxs = sorted(set(np.linspace(12, n - 12, N_SAMPLE).round().astype(int).tolist()))
        frames = decode_selected(path, idxs)
        med = np.median(np.stack([luma(f) for f in frames], 0), axis=0)
        q, npts = fit_transform(med, plate_l, room)
        disp = max(abs(q[1]), abs(q[2]), abs(q[0] - 1.0) * max(C.W, C.H))
        use_identity = disp <= 0.5
        p = None if use_identity else q
        before = room_mae(frames, plate_l, room, None)
        after_m = room_mae(frames, plate_l, room, q)
        after = before if use_identity else after_m
        res[take] = {
            "take": take, "phase": "day",
            "scale": round(float(q[0]), 6), "tx": round(float(q[1]), 4),
            "ty": round(float(q[2]), 4), "max_disp_px": round(float(disp), 3),
            "applied": "identity" if use_identity else "measured",
            "transform": None if use_identity else [round(float(v), 6) for v in
                                                   (q[0], 0.0, q[1], 0.0, q[0], q[2])],
            "room_mae_before": round(before, 3),
            "room_mae_after_measured": round(after_m, 3),
            "room_mae_after_applied": round(after, 3),
            "room_px": int(room.sum()), "fit_points": npts,
            "sample_frames": idxs,
        }
    json.dump(res, open(W.REG, "w", encoding="utf8"), indent=1, sort_keys=True)
    return res
