"""Rebuild the full-frame clips of e4b_raw_v2 with a GLOBAL per-channel level
correction (offset only, gain 1.0) matched to the phase plate's static room.

Replaces the sigma-72 smooth spatial field of rebuild_join.py, which picked up
generation differences (cushion position, shadows) and extrapolated them into
the dog area. The correction here is one constant per channel, so it cannot add
a local blotch and the dog/near-dog shift equals the room shift exactly.

The clip is still built in one step from the exact aligned raw:
  1. encode a short trial (12 body frames) from the raw with the same encoder,
     decode it, and take the mean (plate - trial) per channel over the static
     room body;
  2. apply that constant offset to every raw frame, plus the same canon
     bookends and 16-frame per-frame exposure match as before;
  3. this final encode is the shipped clip (the raw is never replaced by the
     current pack).

`trim_plan.json` (if present) maps a stem to the number of frames to keep
(trimmed end), so MK-H-09 and the retake island can be rebuilt from the raw with
a shorter length. Nothing is committed.
"""
import os, sys, io, json, time, tempfile, shutil, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P
import e4b2_common as E
import rebuild_exact as R
import rebuild_join as J
C = E.C

_RENDER = P.cfg()["render"]
_CFG = P.cfg()["thresholds"]["base"]
PACK = str(P.work_root() / "unused_pack")
CLIPS = os.path.join(PACK, "clips")
DONE = str(P.work_root() / "rebuild_done.json")
GDONE = str(P.work_root() / "global_done.json")
TRIM = str(P.work_root() / "trim_plan.json")
LOG = str(P.work_root() / "global.log")
TMPROOT = str(P.work_root() / "global")
EXPOSURE = int(_RENDER["exposure_frames"])
TRIAL_FRAMES = int(_CFG["body_frames"])
FIELD_SIGMA = float(_CFG["field_sigma"])
FIELD_CLAMP = float(_CFG["field_clamp"])
_PLATE = {}


def plate(phase):
    if phase not in _PLATE:
        _PLATE[phase] = C.load_plate(phase)
    return _PLATE[phase]


def fit_global(stem, phase, n, a_s, a_e):
    """Encode a short body trial and return the constant per-channel offset
    plate - trial on the static room, plus stats. The final clip is then built
    from the raw with this offset (never from the trial)."""
    pl = plate(phase)
    static = C.load_static(stem)
    union = ~static
    room = static & ~C.dilate(union, 24)
    lo, hi = EXPOSURE, max(EXPOSURE + 1, n - EXPOSURE)
    k = min(TRIAL_FRAMES, max(1, hi - lo))
    idxs = sorted(set(np.linspace(lo, hi - 1, k).round().astype(int).tolist()))
    tmpd = tempfile.mkdtemp(prefix="rg_", dir=TMPROOT)
    try:
        trial = os.path.join(tmpd, "trial.mp4")
        proc = E.enc_start(trial + ".tmp.mp4", C.W, C.H)
        written = 0
        stop = idxs[-1]
        for t, (f, valid) in enumerate(C.raw_aligned_frames(stem, phase)):
            if t in idxs:
                f = f.astype(np.float32)
                if valid is not None:
                    f[~valid] = pl[~valid]
                C.write_frame(proc, f)
                written += 1
            if t >= stop:
                break
        if written != len(idxs):
            raise RuntimeError(f"{stem}: trial wrote {written}/{len(idxs)}")
        E.enc_finish(proc, trial, trial + ".tmp.mp4")
        acc = np.zeros(3, np.float64)
        cnt = 0
        for f in C.decode_wh(trial, C.W, C.H, "bt709"):
            acc += (pl - f.astype(np.float32))[room].mean(axis=0)
            cnt += 1
        d = (acc / max(cnt, 1)).astype(np.float32)
        field = np.broadcast_to(d, (C.H, C.W, 3)).astype(np.float32).copy()
        return field, {"frames": cnt, "offset": [round(float(v), 3) for v in d],
                       "field_mean": [round(float(v), 3) for v in d],
                       "field_spread": 0.0, "gain": [1.0, 1.0, 1.0],
                       "room_px": int(room.sum())}
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def build_global(stem, rec, n, force_hard=False):
    phase = C.phase_of(stem)
    pose_s = C.CLIPS[stem].get("poseStart"); pose_e = C.CLIPS[stem].get("poseEnd")
    loop = R.is_loop(stem)
    hard = force_hard
    a_s = a_e = None
    if not hard:
        if loop:
            a_s = a_e = R.first_aligned_frame(stem, phase)
            hard = a_s is None
        else:
            import canon as B
            if pose_s in B.CUSHION_POSES:
                a_s = B.canon_for(phase, pose_s)
            if pose_e in B.CUSHION_POSES:
                a_e = B.canon_for(phase, pose_e)
            hard = (a_s is None) or (a_e is None)
    room = C.load_static(stem) & ~C.dilate(~C.load_static(stem), 24)
    out = os.path.join(CLIPS, stem + ".mp4")
    field, fstats = fit_global(stem, phase, n, a_s, a_e)
    col = []
    proc = E.enc_start(out + ".tmp.mp4", C.W, C.H)
    J._write_frames(proc, C.raw_aligned_frames(stem, phase), phase, n,
                    canon_first=a_s, canon_last=a_e, field=field,
                    collect=col, collect_room=room)
    E.enc_finish(proc, out, out + ".tmp.mp4")
    g = R.gate_fullframe(stem, out, hard, pre_seam=(col, col))
    align = J.measure_alignment(stem, phase, room, n)
    return stem, {"mode": "fullframe", "hardJoin": bool(hard), "frames": n,
                  "reason": rec.get("reason", "global level match"),
                  "ff_gate": g, "join_field": fstats, "align": align,
                  "trimmed": bool(rec.get("trimmed")),
                  "sec": round(time.time() - rec.get("_t0", time.time()), 1)}


def do_one(stem, rec, attempts=3):
    t0 = time.time(); last = None
    n = int(rec.get("_n") or rec.get("frames") or R.raw_frame_count(stem))
    rec = dict(rec); rec["_t0"] = t0
    for k in range(attempts):
        try:
            return build_global(stem, rec, n, force_hard=bool(rec.get("hardJoin")))
        except Exception as exc:
            last = exc
            if k + 1 < attempts:
                time.sleep(2.0 * (k + 1))
    return stem, {"mode": "ERR", "error": repr(last),
                  "tb": traceback.format_exc()[-800:]}


def main():
    os.makedirs(CLIPS, exist_ok=True)
    os.makedirs(TMPROOT, exist_ok=True)
    base = json.load(open(DONE, encoding="utf8"))
    trim = json.load(open(TRIM, encoding="utf8")) if os.path.exists(TRIM) else {}
    done = json.load(open(GDONE, encoding="utf8")) if os.path.exists(GDONE) else {}
    force = set(sys.argv[1:])
    stems = sorted([s for s, r in base.items() if r.get("mode") == "fullframe"])
    jobs = {}
    for s in stems:
        rec = dict(base[s])
        if s in trim:
            rec["_n"] = int(trim[s]["frames"])
            rec["trimmed"] = True
            rec["reason"] = trim[s].get("reason", "trimmed end")
        jobs[s] = rec
    if force:
        stems = [s for s in stems if s in force]
    else:
        stems = [s for s in stems
                 if s not in done or done[s].get("mode") == "ERR"
                 or int(done[s].get("frames") or -1) != int(jobs[s].get("_n") or jobs[s].get("frames") or R.raw_frame_count(s))]
    print("todo", len(stems), flush=True)
    log = io.open(LOG, "a", encoding="utf8")

    def w(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True); log.write(line + "\n"); log.flush()

    if not stems:
        w("=== global rebuild: nothing to do ===")
        log.close(); return
    w(f"=== global rebuild start: {len(stems)} clips ===")
    workers = min(6, os.cpu_count() or 2)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(do_one, s, jobs[s]): s for s in stems}
        for i, fut in enumerate(as_completed(futs), 1):
            stem, rec = fut.result()
            done[stem] = rec
            tmp = GDONE + ".tmp"
            json.dump(done, open(tmp, "w", encoding="utf8"), indent=2, sort_keys=True)
            os.replace(tmp, GDONE)
            al = rec.get("align") or {}
            w(f"[{i}/{len(stems)}] {stem} {rec.get('mode')} n={rec.get('frames')} "
              f"offset={rec.get('join_field',{}).get('offset')} "
              f"spread={rec.get('join_field',{}).get('field_spread')} "
              f"align={al.get('max_abs')} gate={rec.get('ff_gate',{}).get('ok')} "
              f"{rec.get('sec')}s" + (f" ERR {rec.get('error')}" if rec.get('error') else ""))
    w(f"=== global rebuild done in {(time.time()-t0)/60:.1f} min ===")
    log.close()


if __name__ == "__main__":
    main()
