"""Pure manifest assembly and base/plus split rules (no numpy / ffmpeg).

Replicates the lineage that produced pack v2.2.3:
base v2 metadata -> loops-20 entries -> locomotion A1 entries -> v2.2.1
rejections -> H16 retake + edge rebuild records -> v2.2.3 metadata.
"""
import json
import os

import paths as P
import s5_spec as S5
import s6_spec as S6
import verdict_gate as VG

PLATE = {"day": "bg_day.png", "morning": "bg_morning.png",
         "evening": "bg_evening.png", "bedtime": "bg_evening.png",
         "night": "bg_night.png"}
BACKGROUNDS = {"morning": "bg_morning.png", "day": "bg_day.png",
               "evening": "bg_evening.png", "night": "bg_night.png"}
FPS = 24.0
REMOVED_IDS = {"MK-R-05__day", "MK-R-06__day", "MK-R-09__day", "MK-R-10__day"}
REMOVED_STEMS = {"MK-R-05", "MK-R-06", "MK-R-09", "MK-R-10"}
REMOVED_REASON = ("rejected: брак / не берём — настоящая такса, не Mikki; "
                  "R-06/09/10 also wide room framing with ceiling, R-06 head ~3x")


def stem_of(entry):
    return os.path.splitext(os.path.basename(entry["file"]))[0]


def apply_rec(entry, rec):
    entry["mode"] = rec["mode"]
    entry["hardJoin"] = bool(rec.get("hardJoin", entry.get("hardJoin", False)))
    if rec.get("frames"):
        entry["durationSec"] = round(float(rec["frames"]) / FPS, 6)
    if rec["mode"] == "patch":
        rect = rec["gate"]["rect"]
        oldp = entry.get("patch") or {}
        entry["patch"] = {
            "rect": [int(v) for v in rect],
            "feather": oldp.get("feather", 32),
            "plate": oldp.get("plate") or PLATE.get(entry.get("phase"), "bg_day.png"),
            "field": oldp.get("field", "grid3_edge4"),
            "exposure_ramp": oldp.get("exposure_ramp", 16),
        }
    else:
        entry.pop("patch", None)


def _base_entries(recs):
    old = json.load(open(P.repo_path(P.cfg()["paths"]["base"]["manifest_meta"]),
                         encoding="utf8"))
    entries = []
    for e in old["clips"]:
        stem = stem_of(e)
        rec = recs.get(stem)
        if rec is None or rec.get("mode") in ("ERR", "excluded"):
            continue
        e = dict(e)
        mode = rec.get("mode")
        e["mode"] = mode
        e["hardJoin"] = bool(rec.get("hardJoin", False))
        e["durationSec"] = round(float(rec["frames"]) / FPS, 6)
        if mode == "patch":
            g = rec.get("gate") or {}
            rect = g.get("rect")
            if not rect:
                raise ValueError(f"{stem}: patch record has no gate rect")
            e["patch"] = {
                "rect": rect,
                "feather": 32,
                "plate": PLATE[_BASE_PHASE[stem]],
                "field": "grid3_edge4",
                "exposure_ramp": 16,
            }
        else:
            e.pop("patch", None)
        entries.append(e)
    return old, entries


def s5_spec_phase_of(stem):
    return _BASE_PHASE[stem]


_BASE_PHASE = {}


def _load_base_meta():
    old = json.load(open(P.repo_path(P.cfg()["paths"]["base"]["manifest_meta"]),
                         encoding="utf8"))
    for e in old["clips"]:
        stem = stem_of(e)
        if stem not in _BASE_PHASE:
            _BASE_PHASE[stem] = e["phase"]
    return old


_LOADED_BASE_META = _load_base_meta()





def _loops_entry(take, stem, entry_id, file, phase, qa):
    meta = S5.entry_meta(take)
    ps, pe = S5.pose_of(take)
    rec = qa[stem]
    mode = rec["mode"]
    if mode == "excluded":
        raise RuntimeError(f"{stem} excluded")
    e = {
        "id": entry_id,
        "file": "clips/" + file,
        "phase": phase,
        "kind": meta["kind"],
        "trigger": "none",
        "poseStart": S5.manifest_poses(take)[0],
        "poseEnd": S5.manifest_poses(take)[1],
        "durationSec": 5.041667,
        "weight": 0.6 if meta["kind"] == "idle" else 0.8,
        "cooldownMin": 0,
        "family": meta["family"],
        "lookAtViewer": meta["lookAtViewer"],
        "energy": S5.energy_of(take, ps),
        "mode": mode,
        "hardJoin": bool(rec.get("hardJoin")),
    }
    if mode == "patch":
        g = rec["gate"]
        e["patch"] = {"rect": g["rect"], "feather": 32,
                      "plate": PLATE[phase],
                      "field": "global_offset", "exposure_ramp": 16}
    if S5.hidden_of(take, ps):
        e["hiddenOnly"] = True
    if S5.place_of(take, ps):
        e["place"] = True
    if take in S5.REV_SRC:
        e["caveat"] = True
    return e


def loops_entries(recs):
    entries = []
    for take, ph in S5.TAKES + [(t, p) for t, p, _ in S5.REVERSED]:
        if ph == S5.DAY:
            for suffix, phase in (("", "day"), ("__morning", "morning"),
                                  ("__evening", "evening")):
                stem = take + suffix
                entries.append(_loops_entry(take, stem, _ENTRY_IDS[stem],
                                            stem + ".mp4", phase, recs))
            ev = entries[-1].copy()
            ev["id"] = take + "__bedtime"
            ev["phase"] = "bedtime"
            entries.append(ev)
        elif ph == S5.NIGHT:
            entries.append(_loops_entry(take, take, _ENTRY_IDS[take],
                                        take + ".mp4", "night", recs))
        else:
            entries.append(_loops_entry(take, take, _ENTRY_IDS[take],
                                        take + ".mp4", "morning", recs))
    return entries


def _loop_entry_ids():
    out = {}
    for take, ph in S5.TAKES + [(t, p) for t, p, _ in S5.REVERSED]:
        if ph == S5.DAY:
            out[take] = take + "__day"
            out[take + "__morning"] = take + "__morning"
            out[take + "__evening"] = take + "__evening"
        elif ph == S5.NIGHT:
            out[take] = take if take.endswith("__night") else take + "__night"
        else:
            out[take] = take + "__morning"
    return out


_ENTRY_IDS = _loop_entry_ids()


def a1_stem_meta():
    meta = {}
    for eid, take in S6.TAKES:
        fam = S6.family_of(take)
        frames = S6.frames_from_metrics(take)
        for suffix, phase in S6.PHASES:
            stem = take + suffix
            meta[stem] = {"take": take, "phase": phase, "frames": frames,
                          "family": fam}
    return meta


def a1_entries(recs):
    meta = a1_stem_meta()
    out = []
    for stem in sorted(meta):
        rec = recs[stem]
        m = meta[stem]
        phase = m["phase"]
        eid = stem + ("__day" if phase == "day" else "")
        e = {
            "id": eid,
            "file": "clips/" + stem + ".mp4",
            "phase": phase,
            "kind": S6.KIND,
            "trigger": "none",
            "poseStart": S6.POSE,
            "poseEnd": S6.POSE,
            "durationSec": round(m["frames"] / FPS, 6),
            "weight": S6.WEIGHT,
            "cooldownMin": S6.COOLDOWN_MIN,
            "family": m["family"],
            "lookAtViewer": False,
            "energy": S6.ENERGY,
            "mode": rec["mode"],
            "hardJoin": False,
        }
        if rec["mode"] == "patch":
            e["patch"] = {"rect": rec["gate"]["rect"], "feather": 32,
                          "plate": S6.PHASE_PLATE[phase],
                          "field": "global_offset", "exposure_ramp": 16}
        out.append(e)
    return out


def assemble_manifest(base_recs, loops_recs, a1_recs, h16_recs, edge_recs, cfg=None):
    cfg = cfg or P.cfg()
    old, base = _base_entries(base_recs)
    man = {k: v for k, v in old.items() if k != "clips"}
    man["clips"] = base
    man["mode"] = "patch"
    man["packed"] = False
    man["backgrounds"] = dict(BACKGROUNDS)
    man["description"] = (
        "E4b-raw v2 rebuilt from the raw generation with the exact pipeline affine. Each patch "
        "is cropped from the aligned raw, colour-corrected with a per-clip 3x3 edge-weighted "
        "field measured on a decoded trial of the same raw, and exposure-matched to the clip's "
        "own body level over the first/last 16 frames (per-frame, so the room level is "
        "continuous; no 4-frame brightness step). Full-frame R1 is used for the six census FULL "
        "clips, morning plate mismatches and per-clip QA fallbacks; those fallbacks carry the "
        "same 16-frame whole-frame exposure match. Clips that fail both the patch and the R1 "
        "gates are excluded; the previously excluded 17 are retried with a swept-area relaxed "
        "patch rect and then as raw-end full-frame clips (hardJoin, no canon blend)."
    )
    VG.apply_disabled(man, P.repo_path(cfg["paths"]["base"]["disabled"]))

    # v2.1b: loops-20 entries
    man["clips"].extend(loops_entries(loops_recs))
    man["id"] = "mikki_room_v2_1b"
    man["name"] = ("Mikki room v2.1b - E4b-raw v2 + loops-20 (per-take "
                   "registration, belly-up canon seams)")
    man["description"] = (
        "v2.1b replaces the one global loops-20 alignment with a per-take "
        "registration against the phase plate (identity when within 0.5 px; 14 "
        "takes identity, 22 a measured ~1.021 centred zoom). Belly-up loop and "
        "roll-transition ends are blended to the pose anchor from anchors4e/4f "
        "over 4 frames (bookend.mjs method), so the roll<->loop seams share the "
        "same canon frame. One global per-channel level correction, no spatial "
        "field; patch clips fit the offset on the decoded trial and are used only "
        "where the stage-5 patch gate passes, otherwise full frame. Same v2 "
        "morning full-frame rule. Reversed roll transitions are a test.")
    # v2.2: A1 entries
    old_ids = {e["id"] for e in man["clips"]}
    new_a1 = a1_entries(a1_recs)
    dup = [e["id"] for e in new_a1 if e["id"] in old_ids]
    if dup:
        man["clips"] = [e for e in man["clips"] if e["id"] not in {x["id"] for x in new_a1}]
    man["clips"].extend(new_a1)
    man["id"] = "mikki_room_v2_2"
    man["name"] = ("Mikki room v2.2 - v2.1b + accepted locomotion A1 episodes "
                   "(sitting-canon bookends)")
    man["description"] = (
        "v2.2 = pack v2.1b unchanged + 5 accepted locomotion A1 takes "
        "(MK-E-04_t2 zoomies, MK-E-05_t1/t2 rug_sniff, MK-E-06_t1/t2 door_dash). "
        "Each take is published for day, morning and evening. Every clip starts "
        "and ends on the pack's sitting bookend canon (4 frames) and carries one "
        "global per-channel level offset plus the 16-frame exposure match. "
        "Per-take registration measured identity (<=0.5 px) for all five takes, "
        "so no warp and no edge fill were applied. Patch mode only where the "
        "stage-5 patch gate passed (MK-E-05_t2 day); everything else full frame. "
        "Episodes are energetic (energy active, cooldown 10 min) and are not in "
        "the free set.")
    # v2.2.1: remove rejected R clips
    man["clips"] = [e for e in man["clips"] if e["id"] not in REMOVED_IDS]
    for e in man["clips"]:
        if e.get("avoidNext"):
            new = [x for x in e["avoidNext"] if x not in REMOVED_IDS]
            if new:
                e["avoidNext"] = new
            else:
                e.pop("avoidNext", None)
    man["id"] = "mikki_room_v2_2_1"
    man["name"] = ("Mikki room v2.2.1 - v2.2 without rejected MK-R-05/06/09/10 "
                   "(sitting-canon bookends)")
    man["description"] = (
        "v2.2.1 = pack v2.2 with the four rejected empty-room clips removed "
        "(MK-R-05, MK-R-06, MK-R-09, MK-R-10: брак / не берём — real dachshund, "
        "not Mikki; R-06/09/10 wide room framing with ceiling, R-06 head ~3x). "
        "No enabled clip uses a take without an accepted library verdict "
        "(or the one-time legacy approval list). " + man["description"])

    # v2.2.2: H16 retake + edge rebuild
    for stem, rec in sorted(h16_recs.items()):
        for e in man["clips"]:
            if stem_of(e) == stem:
                apply_rec(e, rec)
    for stem, rec in sorted(edge_recs.items()):
        for e in man["clips"]:
            if stem_of(e) == stem:
                apply_rec(e, rec)
    man["id"] = "mikki_room_v2_2_2"
    man["name"] = ("Mikki room v2.2.2 - MK-H-16 retake-v2 + edge-aware warp-band fill")
    man["description"] = (
        "v2.2.2 = v2.2.1 with: MK-H-16 rebuilt from the b3-fix retake-v2 raw "
        "(standing-canon bookend, fullframe; original b3 = брак, retake-v2 = "
        "годен, Pavel 17 Dec 2026); 22 edge-affected clips (legacy b4-b7 and "
        "loops-20 measured-transform) rebuilt from raw with edge-aware fill of "
        "the no-source warp band (dog pixels keep the clamped source; plate "
        "fill only on static room); verdict gate library-only (legacy list "
        "archived); junction day p95 exception accepted by Pavel 17 Dec in the "
        "gate config. " + man["description"])

    # v2.2.3: dog-only warp-band fill
    man["id"] = cfg.get("pack_id", "mikki_room_v2_2_3")
    man["name"] = "Mikki room v2.2.3 - dog-only warp-band fill (edge fill fix)"
    man["description"] = (
        "v2.2.3 = v2.2.2 with the 22 edge-affected clips rebuilt from raw with "
        "the fixed fill of the no-source warp band: the clamped source is used "
        "only for the per-frame raw dog mask (dilated 4 px, temporal max +/-1, "
        "Gaussian 3 px), and the phase plate (with the clip's existing global "
        "per-frame correction only) fills every other pixel in the band and "
        "its 5c-style 8 px feather; the per-pixel 'differs from plate' rule is "
        "removed. Verdict gate library-only; junction day p95 exception "
        "accepted by Pavel 17 Dec kept in the gate config. " + man["description"])
    # v2.2.4: Lanczos 8-tap resampling of every output frame that is resampled
    man["id"] = cfg.get("pack_id", "mikki_room_v2_2_4")
    man["name"] = "Mikki room v2.2.4 - Lanczos 8-tap resampling (sharper, no blur)"
    man["description"] = (
        "v2.2.4 = v2.2.3 with the shared Lanczos 8-tap resampler for every "
        "resampled OUTPUT frame (warps and crop warps), clipped 0..255; "
        "registration, masks and gates keep the bilinear measurement path, so "
        "all transforms, masks, rectangles, modes, clip ids and durations stay "
        "identical to v2.2.3. Identity clips are byte-identical. " + man["description"])
    enabled = [e for e in man["clips"] if not e.get("disabled")]
    man["qa_summary"] = {
        "patch": sum(1 for e in enabled if e["mode"] == "patch"),
        "fullframe": sum(1 for e in enabled if e["mode"] == "fullframe"),
    }
    return man


# ------------------------------------------------------------------- split
def is_weather(v, cfg):
    v = (v or "").lower()
    toks = cfg["weather_tokens"]
    return v in toks or v.startswith(tuple(t + "_" for t in toks))


def free_reason(e, split_cfg=None):
    c = split_cfg or P.cfg()["split"]
    fam = (e.get("family") or e.get("id") or "").lower()
    cid = (e.get("id") or "").lower()
    kind = e.get("kind")
    if kind == "story" and (fam in set(c["free_stories"]) or "wake" in cid or "bed" in cid):
        return "story"
    if fam in set(c["free_habits"]):
        return "free habit"
    if fam in set(c["free_reactions"]):
        return "free reaction"
    if is_weather(fam, c) or is_weather(cid, c):
        return "weather reaction"
    cushion = set(c["cushion_poses"])
    if kind == "idle" and e.get("poseStart") == e.get("poseEnd") and \
            e.get("poseStart") in cushion:
        return "cushion idle"
    if kind == "transition" and e.get("poseStart") in cushion and \
            e.get("poseEnd") in cushion:
        return "cushion transition"
    return None


def split_clips(man, split_cfg=None):
    c = split_cfg or P.cfg()["split"]
    base, plus, reasons = [], [], {}
    for e in man["clips"]:
        r = free_reason(e, c)
        if r:
            base.append(e)
            reasons[e["id"]] = r
        else:
            plus.append(e)
    return base, plus, reasons


def split_manifest_dict(man, clips, suffix, extra_desc, split_cfg=None):
    c = split_cfg or P.cfg()["split"]
    d = {k: v for k, v in man.items() if k != "clips"}
    d["id"] = c.get("pack_id", "mikki_room_v2")
    d["name"] = man.get("name", "") + suffix
    d["description"] = man.get("description", "") + extra_desc
    d["clips"] = clips
    return d
