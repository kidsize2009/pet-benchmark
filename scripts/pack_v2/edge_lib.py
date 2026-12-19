# -*- coding: utf-8 -*-
"""Shared helpers for the Stage 6c edge audit (dog at frame edge bands)."""
import os, sys, json
import numpy as np

import paths as P

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6_common as W
import s5_common as W5
import e4b2_common as E
C = W.C
W_, H_ = C.W, C.H
BAND = 24
DOG_T = 35.0
MIN_DOG_PX = 40

# loops-20 clips in v2.1b/v2.2.1 were built by stage 5b/5c with the per-take
# registration transform (identity for 14 of the 36 takes), not with the shared
# s5_common fallback ALIGN.  Resolve them from the loops registration.
_REG5B_PATH = str(P.work_root() / "stage5b" / "registration.json")
_REG5B = json.load(open(_REG5B_PATH, encoding="utf8")) \
    if os.path.exists(_REG5B_PATH) else {}
_LOOPS_RAW = P.repo_path(P.cfg()["paths"]["loops"]["raw_dir"])


def resolve_raw(stem):
    take = None
    if stem in _REG5B:
        take = stem
    elif stem in W5.RAW_STEM and W5.RAW_STEM[stem] in _REG5B:
        take = W5.RAW_STEM[stem]
    elif stem in W5.REV_STEM:
        take = W5.RAW_STEM.get(stem)
    if take in _REG5B:
        rec = _REG5B[take]
        path = os.path.join(_LOOPS_RAW, take + ".mp4")
        if not os.path.exists(path):
            return None, None, "missing loops-20 raw"
        p = rec.get("transform") if rec.get("applied") == "measured" else None
        return path, p, "loops-20 " + str(rec.get("applied"))
    return C.raw_for(stem)


class BandGeom:
    def __init__(self, band=BAND):
        ys, xs = np.mgrid[0:H_, 0:W_]
        m = (xs < band) | (xs >= W_ - band) | (ys < band) | (ys >= H_ - band)
        self.mask = m
        self.y = ys[m].astype(np.int32)
        self.x = xs[m].astype(np.int32)
        self.B = len(self.x)
        self.side = {
            "left": self.x < band,
            "right": self.x >= W_ - band,
            "top": self.y < band,
            "bottom": self.y >= H_ - band,
        }

    def raw_coords(self, p):
        if p is None:
            return {
                "ix": self.x, "iy": self.y, "ix1": self.x, "iy1": self.y,
                "tx": np.zeros(self.B, np.float32), "ty": np.zeros(self.B, np.float32),
                "valid": np.ones(self.B, bool), "p": None,
            }
        p = [float(v) for v in p]
        xx = self.x.astype(np.float32)
        yy = self.y.astype(np.float32)
        u = p[0] * xx + p[1] * yy + p[2]
        v = p[3] * xx + p[4] * yy + p[5]
        valid = (u >= 0) & (v >= 0) & (u <= W_ - 1.001) & (v <= H_ - 1.001)
        uc = np.clip(u, 0, W_ - 1.001)
        vc = np.clip(v, 0, H_ - 1.001)
        ix = np.floor(uc).astype(np.int32)
        iy = np.floor(vc).astype(np.int32)
        tx = (uc - ix).astype(np.float32)
        ty = (vc - iy).astype(np.float32)
        return {"ix": ix, "iy": iy, "ix1": ix + 1, "iy1": iy + 1,
                "tx": tx, "ty": ty, "valid": valid, "p": p}

    def sample_raw(self, frame, rc):
        ix, iy = rc["ix"], rc["iy"]
        a = frame[iy, ix].astype(np.float32)
        if rc["p"] is None:
            return np.clip(np.round(a), 0, 255).astype(np.uint8)
        b = frame[iy, rc["ix1"]].astype(np.float32)
        c = frame[rc["iy1"], ix].astype(np.float32)
        d = frame[rc["iy1"], rc["ix1"]].astype(np.float32)
        tx = rc["tx"][:, None]
        ty = rc["ty"][:, None]
        out = a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + d * tx * ty
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def raw_unclamped(self, frame, rc):
        """Raw source sample at the same coords; for invalid pixels clamp already done."""
        return self.sample_raw(frame, rc)


class BuiltBand:
    def __init__(self, geom, pack, entry, rec):
        self.g = geom
        self.path = os.path.join(pack, entry["file"].replace("/", os.sep))
        self.mode = rec.get("mode")
        self.phase = C.phase_of(os.path.splitext(os.path.basename(entry["file"]))[0])
        self.plate = C.load_plate(self.phase)
        self.pband = self.plate[self.g.y, self.g.x].astype(np.float32)
        self.w = self.h = None
        if self.mode == "patch":
            rect = rec["gate"]["rect"]
            self.rect = rect
            x0, y0, x1, y1 = rect
            self.w, self.h = x1 - x0, y1 - y0
            a, _ = E.alpha_dist(rect, 32)
            self.crop = np.zeros(len(self.g.x), bool)
            self.a = np.ones(len(self.g.x), np.float32)
            xs, ys = self.g.x, self.g.y
            inm = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
            self.crop = inm
            self.crop_idx = np.nonzero(inm)[0]
            self.cx = (xs[inm] - x0).astype(np.int32)
            self.cy = (ys[inm] - y0).astype(np.int32)
            self.ca = a[self.cy, self.cx][:, None].astype(np.float32)
        else:
            self.alpha_band = None

    def frames(self):
        if self.mode == "patch":
            for pf in C.decode_wh(self.path, self.w, self.h, "bt709"):
                out = self.pband.copy()
                pv = pf[self.cy, self.cx].astype(np.float32)
                out[self.crop_idx] = self.pband[self.crop_idx] * (1 - self.ca) + pv * self.ca
                yield out
        else:
            for f in C.decode_wh(self.path, W_, H_, "bt709"):
                yield f[self.g.y, self.g.x].astype(np.float32)


def raw_band_frames(geom, stem, n):
    path, p, note = resolve_raw(stem)
    if path is None:
        raise RuntimeError(f"{stem}: no raw ({note})")
    rc = geom.raw_coords(p)
    rev = stem in W5.REV_STEM
    frames = []
    for f in C.decode_rgb(path, "smpte170m"):
        frames.append(geom.sample_raw(f, rc))
    if rev:
        frames.reverse()
    if len(frames) > n:
        frames = frames[:n]
    while len(frames) < n:
        frames.append(frames[-1] if frames else np.zeros((geom.B, 3), np.uint8))
    return np.stack(frames, 0), rc, path, p, note


def band_metrics(geom, rc, raw_band, built_band, bg, phase, ratio_band, plate_band,
                 dog_t=DOG_T, union_band=None):
    """Per-frame dog-in-band detection + built vs raw source comparison."""
    raw = raw_band.astype(np.float32)
    diff0 = raw - bg
    # remove a uniform per-frame light/exposure shift of the whole band
    shift = np.median(diff0, axis=0)
    dev = np.abs(diff0 - shift).max(axis=1)
    dog = dev > dog_t
    if union_band is not None:
        dog &= union_band
    n_dog = int(dog.sum())
    # invalid geometry: pixels where the warp has no source sample
    invalid = ~rc["valid"]
    res = np.abs(built_band - raw)
    raw_m = raw * ratio_band if ratio_band is not None else raw
    res_m = np.abs(built_band - raw_m)
    out = {
        "dog_px": n_dog,
        "dog_px_left": int((dog & geom.side["left"]).sum()),
        "dog_px_right": int((dog & geom.side["right"]).sum()),
        "dog_px_top": int((dog & geom.side["top"]).sum()),
        "dog_px_bottom": int((dog & geom.side["bottom"]).sum()),
        "mae_band": float(res_m.mean()),
        "mae_dog": float(res_m[dog].mean()) if n_dog else 0.0,
        "dog_invalid_px": int((dog & invalid).sum()),
        "mae_dog_invalid": float(res_m[dog & invalid].mean()) if (dog & invalid).any() else 0.0,
        # plate-fill fingerprint: built matches plate while raw source differs strongly
        "plate_fill_dog_px": int(((np.abs(built_band - plate_band).max(axis=1) < 8) &
                                  (np.abs(raw_m - plate_band).max(axis=1) > 18) & dog).sum()),
        "mae_dog_raw": float(res[dog].mean()) if n_dog else 0.0,
    }
    # straight-cut score: line profile of the residual on each side band
    cut = {}
    for side in ("left", "right", "top", "bottom"):
        sm = geom.side[side]
        if not dog[sm].any():
            continue
        if side in ("left", "right"):
            coord = geom.x[sm]
            m = dog[sm]
            ys = geom.y[sm]
            lines = sorted(set(coord[m].tolist()))
            vals = []
            for c in lines:
                sel = m & (coord == c)
                if sel.any():
                    vals.append(float(res_m[sm][sel].mean()))
            if vals:
                base = float(np.median(vals))
                cut[side] = {"lines": len(lines), "max": round(max(vals), 2),
                             "median": round(base, 2),
                             "step": round(max(vals) - base, 2)}
        else:
            coord = geom.y[sm]
            m = dog[sm]
            lines = sorted(set(coord[m].tolist()))
            vals = []
            for r in lines:
                sel = m & (coord == r)
                if sel.any():
                    vals.append(float(res_m[sm][sel].mean()))
            if vals:
                base = float(np.median(vals))
                cut[side] = {"lines": len(lines), "max": round(max(vals), 2),
                             "median": round(base, 2),
                             "step": round(max(vals) - base, 2)}
    out["cut"] = cut
    return out, dog
