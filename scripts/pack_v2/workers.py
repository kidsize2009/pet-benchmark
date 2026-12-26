"""Process-pool workers for each build stage (light top-level imports only)."""
import json
import os
import sys
import time
import traceback

_MODS = {}
_EDGE = {}


def _init_env(args):
    os.environ["PACK_V2_WORK_DIR"] = args["work"]
    if args.get("animal"):
        os.environ["PACK_V2_ANIMAL"] = args["animal"]
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)


def _base_mods():
    if "base" not in _MODS:
        import paths as P
        import cf4_common
        import e4b2_common as E
        import canon as B
        import ramp_gate
        import rebuild_join as J
        import rebuild_exact as R
        import rebuild_global as G
        _MODS["base"] = (P, E, B, J, R, G)
    return _MODS["base"]


def _fullframe_hard(stem, R, B, C, phase, out=None, n_eff=None):
    if stem in R.RESTORE:
        return True
    if R.is_loop(stem):
        return False
    c = C.CLIPS[stem]
    pose_s = c.get("poseStart"); pose_e = c.get("poseEnd")
    a_s = B.canon_for(phase, pose_s) if pose_s in B.CUSHION_POSES else None
    a_e = B.canon_for(phase, pose_e) if pose_e in B.CUSHION_POSES else None
    if a_s is None or a_e is None:
        return True
    # The original v2 _attempt builds the canon-blend R1 and gates it; a ramp
    # ghost/wrap failure retries as raw-end hardJoin.  That gate decides
    # hardJoin for v2 full-frame clips whose two canons exist.
    if out is not None and n_eff is not None:
        hard, g = R.r1_fallback(stem, out, n_eff)
        return bool(hard)
    return False


def _build_base_final(stem, out_clips, tmp_root, stage=None, pipeline=None,
                      use_edge=False):
    P, E, B, J, R, G = _base_mods()
    C = E.C
    t0 = time.time()
    os.makedirs(out_clips, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    R.CLIPS = out_clips
    G.CLIPS = out_clips
    J.CLIPS = out_clips
    R.TMPROOT = tmp_root
    G.TMPROOT = tmp_root
    phase = C.phase_of(stem)
    n_eff = R.raw_frame_count(stem)
    restored = stem in R.RESTORE
    rects = []
    if restored:
        r = R.swept_rect(stem)
        if r is not None:
            rects.append((r, "swept"))
    else:
        rect, rn = R.rect_for(stem)
        if rect is not None:
            rects.append((rect, rn))

    out = os.path.join(out_clips, stem + ".mp4")
    patch_reasons = []
    if rects and (restored or phase != "morning"):
        tmpd = __import__("tempfile").mkdtemp(prefix="rx_", dir=tmp_root)
        try:
            for i, (rect, tag) in enumerate(rects):
                ok, g, stats, target, cand = R._try_patch(
                    stem, rect, tmpd, f"{i}_{tag}", n_eff)
                if ok:
                    os.replace(cand, out)
                    rec = {"mode": "patch", "hardJoin": not R.is_loop(stem),
                           "gate": g, "field": stats, "frames": n_eff,
                           "rect_name": tag,
                           "sec": round(time.time() - t0, 1)}
                    if stage:
                        rec["stage"] = stage
                    if pipeline:
                        rec["pipeline"] = pipeline
                    return rec
                patch_reasons.append(f"{tag}: " + ";".join(g["reasons"]))
                try:
                    os.remove(cand)
                except OSError:
                    pass
        finally:
            import shutil
            shutil.rmtree(tmpd, ignore_errors=True)

    if not restored and rects and phase == "morning":
        reason = "morning plate window mismatch (v2 pre-check)"
    elif not rects:
        reason = "census FULL"
    else:
        reason = (("patch: " + " | ".join(patch_reasons))
                  if patch_reasons else "patch failed")
    hard = _fullframe_hard(stem, R, B, C, phase, out=out, n_eff=n_eff)
    cin = {"reason": reason, "hardJoin": hard, "frames": n_eff, "trimmed": False}
    _s, rec = G.build_global(stem, cin, n_eff, force_hard=bool(hard))
    refine_clips = P.cfg()["paths"]["base"].get("refine_clips") or []
    if rec.get("mode") == "fullframe" and stem in refine_clips and stage is None:
        import refine_global as RF
        upd = RF.refine_one(stem, rec, out_clips)
        rec.update(upd)
    rec["stage"] = stage
    rec["pipeline"] = pipeline
    if rec.get("sec") is None:
        rec["sec"] = round(time.time() - t0, 1)
    return rec


def _probe_base_edge(stem, out_clips, tmp_root):
    """Decide the v2 base mode (patch vs fullframe) with the legacy fill.

    Edge-affected base clips keep the mode/hardJoin decided by the original v2
    build; only the clip bytes are rebuilt in the edge stage.
    """
    P, E, B, J, R, G = _base_mods()
    C = E.C
    t0 = time.time()
    os.makedirs(out_clips, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    R.CLIPS = out_clips
    R.TMPROOT = tmp_root
    phase = C.phase_of(stem)
    n_eff = R.raw_frame_count(stem)
    restored = stem in R.RESTORE
    rects = []
    if restored:
        r = R.swept_rect(stem)
        if r is not None:
            rects.append((r, "swept"))
    else:
        rect, rn = R.rect_for(stem)
        if rect is not None:
            rects.append((rect, rn))
    out = os.path.join(out_clips, stem + ".mp4")
    patch_reasons = []
    if rects and (restored or phase != "morning"):
        tmpd = __import__("tempfile").mkdtemp(prefix="rxp_", dir=tmp_root)
        try:
            for i, (rect, tag) in enumerate(rects):
                ok, g, stats, target, cand = R._try_patch(
                    stem, rect, tmpd, f"{i}_{tag}", n_eff)
                if ok:
                    os.replace(cand, out)
                    return {"mode": "patch", "hardJoin": not R.is_loop(stem),
                            "gate": g, "field": stats, "frames": n_eff,
                            "rect_name": tag,
                            "sec": round(time.time() - t0, 1)}
                patch_reasons.append(f"{tag}: " + ";".join(g["reasons"]))
                try:
                    os.remove(cand)
                except OSError:
                    pass
        finally:
            import shutil
            shutil.rmtree(tmpd, ignore_errors=True)
    if not restored and rects and phase == "morning":
        reason = "morning plate window mismatch (v2 pre-check)"
    elif not rects:
        reason = "census FULL"
    else:
        reason = (("patch: " + " | ".join(patch_reasons))
                  if patch_reasons else "patch failed")
    hard = _fullframe_hard(stem, R, B, C, phase, out=out, n_eff=n_eff)
    return {"mode": "fullframe", "hardJoin": bool(hard), "frames": n_eff,
            "reason": reason, "sec": round(time.time() - t0, 1)}


def work_base(args):
    stem = args["stem"]
    try:
        _init_env(args)
        out_clips = os.path.join(args["out"], "clips")
        tmp_root = os.path.join(args["work"], "base", "tmp")
        probe = bool(args.get("probe_only"))
        last = None
        for k in range(3):
            try:
                if probe:
                    rec = _probe_base_edge(stem, out_clips, tmp_root)
                else:
                    rec = _build_base_final(stem, out_clips, tmp_root)
                return stem, rec
            except Exception as exc:
                last = exc
                time.sleep(2.0 * (k + 1))
        return stem, {"mode": "ERR", "error": repr(last),
                      "tb": traceback.format_exc()[-1200:]}
    except Exception as exc:
        return stem, {"mode": "ERR", "error": repr(exc),
                      "tb": traceback.format_exc()[-1200:]}


def _loops_mods():
    if "loops" not in _MODS:
        import paths as P
        import s5_spec as S
        import s5_common as W
        import s5b_common as S5B
        import s5c_common as SC
        import rebuild_global as G
        import rebuild_exact as R
        _MODS["loops"] = (P, S, W, S5B, SC, G, R)
    return _MODS["loops"]


def work_loops(args):
    stem = args["stem"]
    try:
        _init_env(args)
        P, S, W, S5B, SC, G, R = _loops_mods()
        out_clips = os.path.join(args["out"], "clips")
        os.makedirs(out_clips, exist_ok=True)
        S5B.CLIPS = out_clips
        S5B.TMP = os.path.join(args["work"], "loops", "tmp")
        os.makedirs(S5B.TMP, exist_ok=True)
        G.CLIPS = out_clips
        G.TMPROOT = os.path.join(args["work"], "loops", "tmp", "global")
        os.makedirs(G.TMPROOT, exist_ok=True)
        R.TMPROOT = os.path.join(args["work"], "loops", "tmp")
        t0 = time.time()
        _s, rec = SC.build_one(stem)
        rec["sec"] = round(time.time() - t0, 1)
        take = S5B.take_of(stem)
        if SC.feather_alpha(take) is not None:
            rec["stage"] = "5c"
        return stem, rec
    except Exception as exc:
        return stem, {"mode": "ERR", "error": repr(exc),
                      "tb": traceback.format_exc()[-1200:]}


def _a1_mods():
    if "a1" not in _MODS:
        import paths as P
        import s6_common as W
        import s6_spec as S6
        _MODS["a1"] = (P, W, S6)
    return _MODS["a1"]


def work_a1(args):
    stem = args["stem"]
    try:
        _init_env(args)
        P, W, S6 = _a1_mods()
        os.makedirs(os.path.join(args["out"], "clips"), exist_ok=True)
        S6.PACK_22 = args["out"]
        W.TMP = os.path.join(args["work"], "stage6", "tmp")
        os.makedirs(W.TMP, exist_ok=True)
        _s, rec = W.build_one(stem)
        return stem, rec
    except Exception as exc:
        return stem, {"mode": "ERR", "error": repr(exc),
                      "tb": traceback.format_exc()[-1200:]}


def work_h16(args):
    try:
        _init_env(args)
        import paths as P
        import h16_build as H
        out_clips = os.path.join(args["out"], "clips")
        os.makedirs(out_clips, exist_ok=True)
        H.OUTDIR = out_clips
        H.TMP = os.path.join(args["work"], "stage6c", "tmp", "h16")
        os.makedirs(H.TMP, exist_ok=True)
        H.main()
        qa = json.load(open(os.path.join(args["work"], "stage6c", "h16_qa.json"),
                            encoding="utf8"))
        return qa
    except Exception as exc:
        return {"__error__": {"mode": "ERR", "error": repr(exc),
                              "tb": traceback.format_exc()[-1500:]}}


def _edge_setup():
    if _EDGE:
        return _EDGE
    import numpy as np
    import paths as P
    import edge_fix as EF
    import edge_lib as EL
    import rebuild_join as J
    import s6_common as S6C
    import s5c_common as SC
    import s5b_common as S5B
    import rebuild_global as G2
    import rebuild_exact as R
    C = S6C.C
    E = S6C.E
    W5 = SC.W

    orig_aligned = C.raw_aligned_frames
    orig_crop = R.raw_crop_frames
    maskers = {}

    def get_masker(stem, phase):
        key = (stem, phase)
        if key not in maskers:
            n = int(C.frames_of(stem))
            maskers[key] = EF.DogMasker(stem, phase, n=n)
        return maskers[key]

    def clear_maskers():
        maskers.clear()
        EF._FEATHER_CACHE.clear()

    def is_loops(stem):
        if stem in W5.RAW_STEM or stem in W5.REV_STEM or stem in W5.REV_SRC \
                or stem in S5B.REGISTRY:
            return True
        if stem in S5B.TRANSFORM:
            return True
        return False

    def loops_take(stem):
        return S5B.take_of(stem)

    def loops_feather(stem):
        take = loops_take(stem)
        p = S5B.TRANSFORM.get(take)
        if p is None:
            return None
        return SC.feather_alpha(take)

    def stretcher(stem, p):
        spec = EF.stretch_spec(loops_take(stem)) if is_loops(stem) else None
        if spec is None or p is None:
            return None
        return EF.EdgeStretch(spec, p, (C.H, C.W))

    def edge_aligned_frames(stem, phase=None, apply_ratio=True):
        ph = phase or C.phase_of(stem)
        loops = is_loops(stem)
        fa = loops_feather(stem) if loops else None
        union = C.load_union(stem)
        plate = C.load_plate(ph)
        mk = get_masker(stem, ph)
        path, p, _note = C.raw_for(stem)
        st = stretcher(stem, p)
        raws = C.decode_rgb(path, "smpte170m") if st is not None else None
        ratio = (C.phase_ratio(ph)
                 if ph in ("morning", "evening") and apply_ratio else None)
        for idx, (f, valid) in enumerate(orig_aligned(stem, phase, apply_ratio)):
            if valid is not None:
                f = EF.fill_edge(f, valid, union, plate, feather_alpha=fa,
                                 dog_alpha=mk.alpha(idx))
            if st is not None:
                f = st.apply(f, next(raws), ratio)
            yield f, None

    def edge_crop_frames(stem, rect, phase=None, path=None, p=None):
        ph = phase or C.phase_of(stem)
        loops = is_loops(stem)
        if loops:
            take = loops_take(stem)
            pp = S5B.TRANSFORM.get(take) if p is None else p
            fa = SC.feather_alpha(take) if pp is not None else None
        else:
            pp = p
            if pp is None and path is None:
                _path, pp, _note = C.raw_for(stem)
            fa = None
        x0, y0, x1, y1 = rect
        union = C.load_union(stem)[y0:y1, x0:x1]
        plate = C.load_plate(ph)[y0:y1, x0:x1]
        mk = get_masker(stem, ph)
        for idx, (f, valid) in enumerate(orig_crop(stem, rect, phase, path, p)):
            if valid is not None:
                f = EF.fill_edge(f, valid, union, plate, feather_alpha=fa,
                                 dog_alpha=mk.alpha(idx, rect=rect))
            yield f, None

    def edge_first_aligned(stem, phase):
        import subprocess
        loops = is_loops(stem)
        path, p, note = C.raw_for(stem)
        if path is None:
            return None
        cmd = [C.FFMPEG, "-v", "error", "-i", path,
               "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=smpte170m:out_color_matrix=smpte170m,format=rgb24",
               "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        fb = C.W * C.H * 3
        if len(out.stdout) < fb:
            return None
        raw = np.frombuffer(out.stdout[:fb], np.uint8).reshape(C.H, C.W, 3)
        if p is not None:
            f, valid = C.warp_frame(raw, C.warp_coords(p))
            f = f.astype(np.float32)
            if phase in ("morning", "evening"):
                f = f * C.phase_ratio(phase)
            fa = SC.feather_alpha(loops_take(stem)) if loops else None
            mk = get_masker(stem, phase)
            f = EF.fill_edge(f, valid, C.load_union(stem), C.load_plate(phase),
                             feather_alpha=fa, dog_alpha=mk.alpha(0))
            st = stretcher(stem, p)
            if st is not None:
                ratio = (C.phase_ratio(phase)
                         if phase in ("morning", "evening") else None)
                f = st.apply(f, raw, ratio)
            return f
        f = raw.astype(np.float32)
        if phase in ("morning", "evening"):
            f = f * C.phase_ratio(phase)
        return f

    C.raw_aligned_frames = edge_aligned_frames
    S5B.raw_aligned_frames_b = edge_aligned_frames
    R.raw_crop_frames = edge_crop_frames
    S5B.raw_crop_frames_b = edge_crop_frames
    R.first_aligned_frame = edge_first_aligned

    _EDGE.update({
        "P": P, "EF": EF, "EL": EL, "S6C": S6C, "SC": SC, "S5B": S5B,
        "G2": G2, "R": R, "C": C, "E": E, "J": J,
        "is_loops": is_loops, "clear_maskers": clear_maskers,
    })
    return _EDGE


def work_edge(args):
    stem = args["stem"]
    try:
        _init_env(args)
        M = _edge_setup()
        P, S6C, S5B, G2, R, C = M["P"], M["S6C"], M["S5B"], M["G2"], M["R"], M["C"]
        out_clips = os.path.join(args["out"], "clips")
        os.makedirs(out_clips, exist_ok=True)
        tmp_root = os.path.join(args["work"], "edge", "tmp")
        os.makedirs(tmp_root, exist_ok=True)
        t0 = time.time()
        try:
            if M["is_loops"](stem):
                S5B.CLIPS = out_clips
                S5B.TMP = os.path.join(tmp_root, "s5b")
                os.makedirs(S5B.TMP, exist_ok=True)
                G2.CLIPS = out_clips
                G2.TMPROOT = os.path.join(tmp_root, "global")
                os.makedirs(G2.TMPROOT, exist_ok=True)
                _s, rec = S5B.build_one_b(stem)
                rec["stage"] = "6d-edge"
                rec["pipeline"] = "stage5c"
                rec["sec"] = round(time.time() - t0, 1)
                return stem, rec
            base_rec = (args.get("base_recs") or {}).get(stem)
            if base_rec is None:
                rec = _build_base_final(stem, out_clips, tmp_root,
                                        stage="6d-edge", pipeline=None)
            elif base_rec.get("mode") == "patch":
                R.CLIPS = out_clips
                M["J"].CLIPS = out_clips
                R.TMPROOT = os.path.join(tmp_root, "rexact")
                os.makedirs(R.TMPROOT, exist_ok=True)
                tmpd = __import__("tempfile").mkdtemp(prefix="re_", dir=R.TMPROOT)
                try:
                    _s, rec = R._attempt(stem, tmpd, t0)
                finally:
                    import shutil
                    shutil.rmtree(tmpd, ignore_errors=True)
                rec["stage"] = "6d-edge"
                rec["pipeline"] = "rebuild_exact"
                rec["sec"] = round(time.time() - t0, 1)
                return stem, rec
            else:
                G2.CLIPS = out_clips
                M["J"].CLIPS = out_clips
                G2.TMPROOT = os.path.join(tmp_root, "global")
                os.makedirs(G2.TMPROOT, exist_ok=True)
                cin = {"reason": base_rec.get("reason"),
                       "hardJoin": base_rec.get("hardJoin"),
                       "frames": base_rec.get("frames"),
                       "trimmed": base_rec.get("trimmed")}
                _s, rec = G2.build_global(
                    stem, cin, int(base_rec.get("frames")),
                    force_hard=bool(base_rec.get("hardJoin")))
                rec["stage"] = "6d-edge"
                rec["pipeline"] = "rebuild_global"
                rec["sec"] = round(time.time() - t0, 1)
                return stem, rec
            pipeline = "rebuild_exact" if rec.get("mode") == "patch" else "rebuild_global"
            rec["pipeline"] = pipeline
            rec["sec"] = round(time.time() - t0, 1)
            return stem, rec
        finally:
            M["clear_maskers"]()
    except Exception as exc:
        return stem, {"mode": "ERR", "error": repr(exc),
                      "tb": traceback.format_exc()[-1200:]}
