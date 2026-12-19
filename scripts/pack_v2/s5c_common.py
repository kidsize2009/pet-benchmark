"""Stage 5c: feathered plate fill for the no-source warp band (pack v2.1b).

The stage-5b build warps every measured take with a ~1.021 centred zoom.  After
the warp the outer rows/columns have no source pixels (top 14, bottom 14, left
7, right 8-9 rows/cols) and _write_frames fills them with the phase plate by a
hard assignment, then blends the end canons (raw anchor frames) over the first
and last 4 frames, which reintroduces raw content into that band at every clip
end and leaves a 5-18 level step against the content just inside.

This module keeps the transforms untouched and replaces only the fill:
  * the no-source region is filled from the matching phase plate (bg_*.png)
    with an 8 px linear feather into the valid pixels;
  * the same feathered fill is applied to the end canons (pose anchors and the
    loop self-canon), so the end blend no longer pulls raw content into the band.

It monkeypatches s5b_common at import, in the same way stage 5b patched stage 5.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as P
import s5b_common as S5  # noqa: E402
import s5_spec as S  # noqa: E402

W = S5.W
C = W.C
R = W.R

EDGE_FEATHER = int(P.cfg()["render"]["edge_feather"])

_ALPHA = {}


def feather_alpha(take):
    """1 inside the no-source region, linear down to 0 over 8 px outside."""
    if take in _ALPHA:
        return _ALPHA[take]
    p = S5.TRANSFORM.get(take)
    a = None
    if p is not None:
        valid = C.warp_coords(np.array(p, np.float32))[4]
        inv = ~valid
        if inv.any():
            a = inv.astype(np.float32)
            prev = inv.copy()
            for i in range(1, EDGE_FEATHER + 1):
                cur = C.dilate(inv, i)
                a[cur & ~prev] = 1.0 - i / float(EDGE_FEATHER + 1)
                prev = cur
            a = a[..., None].astype(np.float32)
    _ALPHA[take] = a
    return a


def plate_fill(f, take, phase):
    a = feather_alpha(take)
    if a is None:
        return f
    pl = C.load_plate(phase)
    return (f.astype(np.float32) * (1.0 - a) + pl * a).astype(np.float32)


# ---------------------------------------------------------------- frame stream
_orig_stream = S5.raw_aligned_frames_b


def raw_aligned_frames_c(stem, phase=None, apply_ratio=True):
    ph = phase or C.phase_of(stem)
    take = S5.take_of(stem)
    a = feather_alpha(take)
    if a is None:
        yield from _orig_stream(stem, ph, apply_ratio)
        return
    for f, _valid in _orig_stream(stem, ph, apply_ratio):
        yield plate_fill(f, take, ph), None


# ------------------------------------------------------------------- end canons
_CANON = {}


def canon_frame_c(pose, phase, take):
    key = (pose, phase, take)
    if key not in _CANON:
        img = S5.canon_frame(pose, phase).astype(np.float32)
        _CANON[key] = plate_fill(img, take, phase)
    return _CANON[key]


def belly_canons_c(stem):
    ph = C.phase_of(stem)
    c = C.CLIPS[stem]
    take = S5.take_of(stem)
    cf = cl = None
    if c["poseStart"] in S.BELLY_CANON:
        cf = canon_frame_c(c["poseStart"], ph, take)
    if c["poseEnd"] in S.BELLY_CANON:
        cl = canon_frame_c(c["poseEnd"], ph, take)
    return cf, cl


_orig_first = R.first_aligned_frame


def first_aligned_frame_c(stem, phase):
    f = _orig_first(stem, phase)
    if f is None:
        return None
    return plate_fill(f, S5.take_of(stem), phase)


S5.raw_aligned_frames_b = raw_aligned_frames_c
S5.belly_canons = belly_canons_c
R.first_aligned_frame = first_aligned_frame_c


def affected_stems():
    out = []
    for stem in S5.W.STEMS:
        take = S5.take_of(stem)
        if S5.TRANSFORM.get(take) is not None:
            out.append(stem)
    return sorted(out)


def build_one(stem):
    return S5.build_one_b(stem)
