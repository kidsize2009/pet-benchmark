"""Update mode for build_pack.py: add new clips or rebuild existing clip files.

`build_pack.py --animal mikki --update-from <accepted pack> --out <new pack> --ids A,B`

* copies the accepted pack files byte-for-byte;
* rebuilds only the requested clip files / takes (their phase versions);
* keeps every older manifest entry unchanged; new entries get contentVersion
  (sha256 of the clip file);
* runs verdict allowlist, graph gate and media gate;
* writes the base/plus split.
"""
import copy
import hashlib
import json
import os
import re
import shutil
import time
from collections import defaultdict


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stem_of(entry):
    return os.path.splitext(os.path.basename(entry["file"]))[0]


def _copy_pack_files(src, dst, skip_clips=()):
    """Copy accepted pack files byte-identical, except manifest/QA/verdicts."""
    os.makedirs(dst, exist_ok=True)
    skip_root = {"manifest.json", "QA.json", "verdicts.json"}
    skip_clips = set(skip_clips)
    for name in sorted(os.listdir(src)):
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        if name in skip_root or name == "checks":
            continue
        if os.path.isdir(sp):
            if name == "clips":
                os.makedirs(dp, exist_ok=True)
                for fn in sorted(os.listdir(sp)):
                    stem = os.path.splitext(fn)[0]
                    if stem in skip_clips:
                        continue
                    shutil.copy2(os.path.join(sp, fn), os.path.join(dp, fn))
            else:
                if os.path.isdir(dp):
                    shutil.rmtree(dp)
                shutil.copytree(sp, dp)
        else:
            shutil.copy2(sp, dp)


def _known_stems_from_specs(rid):
    """Stems of a known lineage take even when its entries are absent from the pack."""
    import paths as P
    import manifest as M
    import s5_common
    import s5_spec as S5
    out = set()
    base_meta = json.load(open(P.repo_path(P.cfg()["paths"]["base"]["manifest_meta"]),
                               encoding="utf8"))
    for e in base_meta["clips"]:
        stem = os.path.splitext(os.path.basename(e["file"]))[0]
        eid = e.get("id") or ""
        if (stem == rid or stem.startswith(rid + "__")
                or eid == rid or eid.startswith(rid + "__")):
            out.add(stem)
    for take, ph in S5.TAKES + [(t, p) for t, p, _ in S5.REVERSED]:
        stems = [take]
        if ph == S5.DAY:
            stems += [take + "__morning", take + "__evening"]
        for s in stems:
            eid = M._ENTRY_IDS.get(s, s)
            if rid in (s, eid, take):
                out.add(s)
    for stem in M.a1_stem_meta():
        take = stem.split("__")[0]
        if rid in (stem, take) or stem.startswith(rid + "__"):
            out.add(stem)
    for s in ("MK-H-16", "MK-H-16__morning", "MK-H-16__evening"):
        if rid in (s, "MK-H-16") or s.startswith(rid + "__"):
            out.add(s)
    return sorted(out)


def resolve_ids(ids, manifest):
    """Map --ids to (known stems, unknown take/entry ids).

    * exact manifest entry id -> its clip file stem
    * exact clip file stem -> that stem
    * take id prefix -> every stem equal to it or starting with id + "__"
    * known lineage take absent from the pack -> its lineage stems
    * otherwise -> a new take / library entry id
    """
    entries = manifest.get("clips") or []
    by_entry = {e["id"]: e for e in entries}
    stems = {_stem_of(e) for e in entries}
    known, unknown = set(), []
    for raw in ids:
        rid = str(raw).strip()
        if not rid:
            continue
        if rid in by_entry:
            known.add(_stem_of(by_entry[rid]))
        elif rid in stems:
            known.add(rid)
        else:
            pref = sorted(s for s in stems if s == rid or s.startswith(rid + "__"))
            if pref:
                known.update(pref)
            else:
                spec = _known_stems_from_specs(rid)
                if spec:
                    known.update(spec)
                else:
                    unknown.append(rid)
    return sorted(known), unknown


def _base_stems():
    import paths as P
    cfg = P.cfg()
    base_meta = json.load(open(P.repo_path(cfg["paths"]["base"]["manifest_meta"]),
                               encoding="utf8"))
    return {os.path.splitext(os.path.basename(e["file"]))[0]
            for e in base_meta["clips"]}


def classify_stem(stem, cfg=None):
    """Which Mikki pipeline builds this stem (None -> new generic take)."""
    import paths as P
    import s5_common
    import manifest as M
    cfg = cfg or P.cfg()
    if stem in s5_common.STEMS:
        return "loops"
    if stem in M.a1_stem_meta():
        return "a1"
    if stem in {"MK-H-16", "MK-H-16__morning", "MK-H-16__evening"}:
        return "h16"
    if stem in set(cfg.get("edge_affected") or []):
        return "edge"
    if stem in _base_stems():
        return "base"
    return None


def _worker_call(fn_name, args):
    import workers as Wk
    fn = getattr(Wk, fn_name)
    return fn(args)


def _update_job(payload):
    name, base_args, stem = payload
    import workers as Wk
    if name == "edge_probe":
        _s, probe = Wk.work_base(dict(base_args, stem=stem))
        if probe.get("mode") == "ERR":
            return stem, {"mode": "ERR", "error": probe.get("error")}
        _s, rec = Wk.work_edge(dict(base_args, stem=stem,
                                    base_recs={stem: probe}))
        return stem, rec
    fn = getattr(Wk, name)
    return fn(dict(base_args, stem=stem))


def rebuild_known(stems, out, work, workers=1, reuse_setup=False):
    """Rebuild known Mikki stems with their own pipeline into out/clips."""
    import paths as P
    import manifest as M
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cfg = P.cfg()
    cat = {s: classify_stem(s, cfg) for s in stems}
    need_setup = any(c in ("loops", "a1") for c in cat.values())
    if need_setup:
        import setup
        setup_ready = all(os.path.exists(p) for p in (
            os.path.join(work, "stage5", "rects.json"),
            os.path.join(work, "stage5b", "registration.json"),
            os.path.join(work, "stage6", "rects.json"),
            os.path.join(work, "stage6", "registration.json"))) and \
            os.path.isdir(os.path.join(work, "stage5", "masks")) and \
            os.path.isdir(os.path.join(work, "stage6", "masks"))
        if reuse_setup and setup_ready:
            print("[update] setup reused from work dir", flush=True)
        else:
            print("[update] preparing loops/A1 setup...", flush=True)
            setup.prepare_loops(workers=min(4, workers))
            setup.prepare_a1()
    base_args = {"out": out, "work": work, "animal": os.environ.get("PACK_V2_ANIMAL", "mikki")}
    recs = {}

    def run_one(name, args):
        return _worker_call(name, args)

    h16_targets = [s for s in stems if cat[s] == "h16"]
    if h16_targets:
        import workers as Wk
        res = Wk.work_h16(base_args)
        if "__error__" in res:
            raise RuntimeError("h16: " + str(res["__error__"]))
        for s in ("MK-H-16", "MK-H-16__morning", "MK-H-16__evening"):
            if s in h16_targets:
                r = dict(res[s])
                r["stage"] = "6c"
                recs[s] = r

    simple_jobs = []
    for stem in stems:
        c = cat[stem]
        if c == "loops":
            simple_jobs.append(("work_loops", base_args, stem))
        elif c == "a1":
            simple_jobs.append(("work_a1", base_args, stem))
        elif c == "base":
            simple_jobs.append(("work_base", base_args, stem))
        elif c == "edge":
            simple_jobs.append(("edge_probe", dict(base_args, probe_only=True), stem))

    if simple_jobs:
        if workers <= 1:
            for job in simple_jobs:
                s, r = _update_job(job)
                recs[s] = r
                print("[update]", s, r.get("mode"), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_update_job, j) for j in simple_jobs]
                for fut in as_completed(futs):
                    s, r = fut.result()
                    recs[s] = r
                    print("[update]", s, r.get("mode"), flush=True)
    errors = {s: r for s, r in recs.items() if r.get("mode") == "ERR"}
    if errors:
        raise RuntimeError("rebuild errors: " + ", ".join(
            f"{s}: {r.get('error')}" for s, r in errors.items()))
    return recs


TYPE_KIND = {
    "idle": "idle", "night": "idle", "sleep": "idle",
    "episode": "episode", "transition": "transition",
    "enter": "transition", "exit": "transition",
    "reaction": "action", "action": "action",
    "story": "story", "loop": "idle",
}
META_FIELDS = ("weight", "cooldownMin", "energy", "trigger", "hiddenOnly",
               "place", "lookAtViewer", "greetingOnly")


def _pack_kind(entry):
    etype = entry.get("type")
    if etype not in TYPE_KIND:
        raise RuntimeError(f"library entry type {etype!r} has no pack kind mapping")
    return TYPE_KIND[etype]


def _resolve_pack_meta(anchor_key, rec, kind, family):
    if not rec.get("packPose"):
        raise RuntimeError(f"anchor {anchor_key}: missing packPose")
    pack = rec.get("pack")
    if not isinstance(pack, dict):
        raise RuntimeError(f"anchor {anchor_key}: missing pack metadata")
    chosen = (pack.get("byFamily") or {}).get(family)
    if chosen is None:
        by_kind = pack.get("byKind") or {}
        if kind not in by_kind:
            raise RuntimeError(f"anchor {anchor_key} ({rec.get('packPose')}): "
                               f"no pack metadata for kind {kind} / family {family}")
        chosen = by_kind[kind]
    if not isinstance(chosen, dict):
        raise RuntimeError(f"anchor {anchor_key}: bad pack metadata for {kind}/{family}")
    missing = [k for k in META_FIELDS if k not in chosen]
    if missing:
        raise RuntimeError(f"anchor {anchor_key} ({rec.get('packPose')}): pack metadata "
                           f"missing {missing} for kind {kind} / family {family}")
    return chosen


def _new_take_entry_meta(animal, raw_id):
    """Metadata for a new clip from the prompt library + passport."""
    import paths as P
    lib_dir = os.environ.get("PACK_V2_LIBRARY_DIR") or os.path.join(
        str(P.REPO_ROOT), "prompts", "library", animal)
    pp_path = os.environ.get("PACK_V2_PASSPORT") or os.path.join(
        str(P.REPO_ROOT), "animals", animal, "animal.json")
    pp = json.load(open(pp_path, encoding="utf8"))
    entry = None
    for name in (raw_id + ".json",):
        p = os.path.join(lib_dir, name)
        if os.path.exists(p):
            entry = json.load(open(p, encoding="utf8"))
            break
    if entry is None:
        raise RuntimeError(f"{raw_id}: not a known clip stem and no library entry "
                           f"{lib_dir}/{raw_id}.json")
    anchors = pp.get("anchors") or {}
    start_key = entry.get("anchor")
    start_rec = anchors.get(start_key or "")
    if not start_rec:
        raise RuntimeError(f"{raw_id}: start anchor {start_key!r} not found in passport")
    if not start_rec.get("packPose"):
        raise RuntimeError(f"{raw_id}: anchor {start_key} missing packPose")
    base_phase = start_rec.get("phase")
    if base_phase not in ("day", "night", "morning", "evening"):
        raise RuntimeError(f"{raw_id}: anchor {start_key} has unknown phase {base_phase!r}")
    if base_phase == "day":
        phases = [("", "day"), ("__morning", "morning"),
                  ("__evening", "evening"), ("__bedtime", "bedtime")]
    elif base_phase == "night":
        phases = [("__night", "night")]
    else:
        phases = [("__" + base_phase, base_phase)]
    kind = _pack_kind(entry)
    family = entry.get("family")
    if not family:
        raise RuntimeError(f"{raw_id}: library entry has no family")
    start_pose = start_rec["packPose"]
    end_pose = start_pose
    if entry.get("type") == "transition":
        end_file = entry.get("end")
        if not end_file:
            raise RuntimeError(f"{raw_id}: transition has no end anchor")
        end_key = None
        end_rec = None
        for k, rec in anchors.items():
            if str(rec.get("file")) == str(end_file):
                end_key, end_rec = k, rec
                break
        if end_rec is None:
            raise RuntimeError(f"{raw_id}: transition end anchor not found "
                               f"(file {end_file})")
        if not end_rec.get("packPose"):
            raise RuntimeError(f"{raw_id}: end anchor {end_key} missing packPose")
        end_pose = end_rec["packPose"]
    meta = _resolve_pack_meta(start_key, start_rec, kind, family)
    return entry, pp, phases, start_pose, end_pose, meta, kind


def new_entry(animal, raw_id, phase, entry, pp, start_pose, end_pose,
              frames, rec, file_rel, content_version, meta=None, kind=None):
    if meta is None or kind is None:
        raise RuntimeError(f"{raw_id}: new_entry requires passport pack metadata")
    if not start_pose or not end_pose:
        raise RuntimeError(f"{raw_id}: missing packPose for start/end")
    family = entry.get("family")
    if not family:
        raise RuntimeError(f"{raw_id}: library entry has no family")
    if not file_rel.endswith(".mp4"):
        raise RuntimeError(f"{raw_id}: bad clip file {file_rel}")
    if "mode" not in rec:
        raise RuntimeError(f"{raw_id}: build record has no mode")
    eid = raw_id + (
        f"__{phase}" if phase in ("morning", "evening", "bedtime")
        else ("__day" if phase == "day" else "__night"))
    e = {
        "id": eid,
        "file": "clips/" + os.path.basename(file_rel),
        "phase": phase,
        "kind": kind,
        "trigger": meta["trigger"],
        "poseStart": start_pose,
        "poseEnd": end_pose,
        "durationSec": round(float(frames) / 24.0, 6),
        "weight": meta["weight"],
        "cooldownMin": meta["cooldownMin"],
        "family": family,
        "lookAtViewer": bool(meta["lookAtViewer"]),
    }
    if meta["energy"] is not None:
        e["energy"] = meta["energy"]
    if meta["greetingOnly"]:
        e["greetingOnly"] = True
    if meta["hiddenOnly"]:
        e["hiddenOnly"] = True
    if meta["place"]:
        e["place"] = True
    e["mode"] = rec["mode"]
    e["hardJoin"] = bool(rec.get("hardJoin", False))
    e["contentVersion"] = content_version
    if rec["mode"] == "patch":
        import manifest as M
        g = rec.get("gate") or {}
        if not g.get("rect"):
            raise RuntimeError(f"{raw_id}: patch mode without gate rect")
        e["patch"] = {
            "rect": [int(v) for v in g["rect"]],
            "feather": 32,
            "plate": M.PLATE.get(phase, "bg_day.png"),
            "field": "global_offset",
            "exposure_ramp": 16,
        }
    return e


def _gate_built_entries(entries, out, animal, qa):
    """New room gates for every rebuilt/new clip in update mode."""
    import paths as P
    import room_gate as RG
    pp_path = os.environ.get("PACK_V2_PASSPORT") or P.repo_path(
        f"animals/{animal}/animal.json")
    pp = json.load(open(pp_path, encoding="utf8"))
    plates = pp.get("plates") or {}
    wm = pp.get("windowMask")
    seen = {}
    results = []
    for e in entries:
        if e.get("disabled"):
            continue
        stem = os.path.splitext(os.path.basename(e["file"]))[0]
        fp = os.path.join(out, e["file"])
        if not os.path.exists(fp):
            raise RuntimeError(f"room gate: missing clip {e['file']}")
        phase = e.get("phase")
        plate_rel = plates.get(phase)
        if not plate_rel and phase == "bedtime":
            plate_rel = plates.get("evening")
        if not plate_rel:
            raise RuntimeError(f"room gate: no plate for phase {phase}")
        rect = (e.get("patch") or {}).get("rect") if e.get("mode") == "patch" else None
        loop = bool(e.get("poseStart") == e.get("poseEnd")
                    and e.get("kind") != "transition" and not e.get("hardJoin"))
        key = (e["file"], phase, tuple(rect) if rect else None, loop)
        if key in seen:
            rep = seen[key]
        else:
            rep = RG.check_clip(fp, plate_rel, rect=rect, loop=loop,
                                window_mask_path=wm, fail=True,
                                label=f"{e['id']} ({phase})",
                                frame_count=qa.get(stem, {}).get("frames"))
            seen[key] = rep
        if stem in qa:
            qa[stem]["room_gate"] = rep
        results.append({"id": e["id"], "room_gate": rep})
    json.dump(results, open(os.path.join(os.environ["PACK_V2_WORK_DIR"],
                                         "room_gate_update.json"), "w",
                            encoding="utf8"), ensure_ascii=False, indent=2)
    return results


def run_update(args):
    import paths as P
    import manifest as M
    import verdict_gate as VG
    import graph_gate as GG
    import build_pack as BP
    import simple_profile as SP

    accepted = os.path.abspath(args.update_from)
    out = os.path.abspath(args.out)
    work = os.environ["PACK_V2_WORK_DIR"]
    cfg = P.cfg()
    ac_man = json.load(open(os.path.join(accepted, "manifest.json"), encoding="utf8"))
    ac_qa = json.load(open(os.path.join(accepted, "QA.json"), encoding="utf8"))
    ids = [x.strip() for x in (args.ids or "").split(",") if x.strip()]
    if not ids:
        raise SystemExit("--ids is required in update mode")
    known_stems, unknown = resolve_ids(ids, ac_man)
    allow = os.environ.get("PACK_V2_ALLOW_RAW")
    passport = P.REPO_ROOT / "animals" / os.environ.get("PACK_V2_ANIMAL", "mikki") / "animal.json"
    current = json.load(open(passport, encoding="utf8")).get("acceptedPack") if os.path.exists(passport) else None
    if current and not allow and os.path.normcase(os.path.abspath(P.REPO_ROOT / current)) != os.path.normcase(accepted):
        raise SystemExit(f"--update-from must be the accepted pack of the passport ({current}): an older pack brings repaired faults back")
    if known_stems and ac_man.get("cleanRoom") and not allow:
        raise SystemExit(f"{known_stems}: these clips were repaired after the raw build (clean room). Building them from raw again would "
                         "bring the old room back. Clean the raw take (clean_take.py) and give it a new take id.")
    print(f"[update] accepted={accepted} out={out} ids={ids}", flush=True)
    print(f"[update] known stems: {known_stems}; new takes: {unknown}", flush=True)

    # copy accepted files byte-identical
    _copy_pack_files(accepted, out, skip_clips=known_stems)
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)

    recs = {}
    if known_stems:
        t0 = time.time()
        recs.update(rebuild_known(known_stems, out, work, workers=args.workers or 1,
                                  reuse_setup=args.reuse_setup))
        print(f"[update] rebuilt {len(known_stems)} stem(s) in {(time.time() - t0) / 60:.1f} min",
              flush=True)

    new_man = copy.deepcopy(ac_man)
    qa = copy.deepcopy(ac_qa)
    for stem, rec in sorted(recs.items()):
        qa[stem] = rec
        if rec.get("mode") == "patch" and qa[stem].get("stage") is None and \
                stem in set(cfg.get("edge_affected") or []):
            qa[stem]["stage"] = "6d-edge"
    # update existing entries for rebuilt stems
    for e in new_man["clips"]:
        stem = _stem_of(e)
        if stem in recs:
            M.apply_rec(e, recs[stem])
    # Known stems removed from the accepted manifest are re-created from the
    # lineage catalog (same metadata as the full builder) and get contentVersion.
    present = {_stem_of(e) for e in new_man["clips"]}
    missing_known = [s for s in recs if s not in present]
    cat_order = None
    if missing_known:
        try:
            import s5_common
            loops_stems = set(s5_common.STEMS)
            a1_stems = set(M.a1_stem_meta())
            base_meta = json.load(open(P.repo_path(cfg["paths"]["base"]["manifest_meta"]),
                                       encoding="utf8"))
            base_stems = {os.path.splitext(os.path.basename(e["file"]))[0]
                          for e in base_meta["clips"]}
            base_recs = {k: v for k, v in qa.items() if k in base_stems}
            loops_recs = {k: v for k, v in qa.items() if k in loops_stems}
            a1_recs = {k: v for k, v in qa.items() if k in a1_stems}
            cat = M.assemble_manifest(base_recs, loops_recs, a1_recs, {}, {}, cfg)
            cat_order = [e["id"] for e in cat["clips"]]
            cat_by_stem = {}
            for e in cat["clips"]:
                cat_by_stem.setdefault(_stem_of(e), []).append(e)
            for stem in missing_known:
                for e in cat_by_stem.get(stem, []):
                    e = copy.deepcopy(e)
                    fp = os.path.join(out, e["file"])
                    if os.path.exists(fp):
                        e["contentVersion"] = _sha256(fp)
                    new_man["clips"].append(e)
        except Exception as exc:
            raise RuntimeError(f"cannot rebuild entries for {missing_known}: {exc}")
    if missing_known:
        # A1 anchor: keep the normal entry order (base -> loops -> A1)
        order_ids = []
        for e in new_man["clips"]:
            order_ids.append(e["id"])
        print(f"[update] added {len(missing_known)} rebuilt known stem(s) from lineage catalog",
              flush=True)

    # build new takes with the simple profile
    new_entries = []
    if unknown:
        for raw_id in unknown:
            entry, pp, phases, start_pose, end_pose, meta, kind = \
                _new_take_entry_meta(os.environ.get("PACK_V2_ANIMAL", "mikki"), raw_id)
            take = None
            for t in entry.get("takes", []):
                v = (t.get("verdict") or "").strip()
                if v in VG.ACCEPT and os.path.exists(t.get("file") or ""):
                    take = t
                    break
            if take is None:
                raise RuntimeError(f"{raw_id}: no accepted library take with an existing raw file")
            specs = []
            for suffix, phase in phases:
                if phase == "bedtime":
                    continue
                eid = raw_id + (
                    f"__{phase}" if phase in ("morning", "evening")
                    else ("__day" if phase == "day" else "__night"))
                specs.append({"id": eid, "phase": phase})
            base_phase = next((p for _, p in phases if p in ("day", "night", "morning")),
                              phases[0][1])
            if not take.get("clean") and not os.environ.get("PACK_V2_ALLOW_RAW"):
                raise RuntimeError(f"{raw_id}: the take has no cleaned files (field \"clean\" of the take: {{phase: file}}). "
                                   "Run scripts/room_clean/clean_take.py first, see reference/room-clean.md")
            job = {
                "take": raw_id,
                "raw": take["file"],
                "clean": take.get("clean"),
                "phases": [p for _, p in phases if p != "bedtime"],
                "base_phase": base_phase,
                "entry": entry,
                "poseStart": start_pose,
                "poseEnd": end_pose,
                "place": entry.get("place"),
                "start": entry.get("start"),
                "end": entry.get("end"),
                "loop": bool(start_pose == end_pose
                             and (entry.get("type") or "") not in ("transition", "enter", "exit")),
            }
            built = SP.build_take(job, out, work, pp=pp)
            for phase, rec in built["phases"].items():
                if phase == "bedtime":
                    continue
                stem = os.path.splitext(os.path.basename(rec["file"]))[0]
                qa[stem] = rec["qa"]
                cv = _sha256(os.path.join(out, rec["file"]))
                new_e = new_entry(os.environ.get("PACK_V2_ANIMAL", "mikki"),
                                  raw_id, phase, entry, pp, start_pose, end_pose,
                                  rec["frames"], rec["qa"], rec["file"], cv,
                                  meta=meta, kind=kind)
                new_entries.append(new_e)
                if phase == "evening" and job.get("base_phase") == "day":
                    alias = new_entry(os.environ.get("PACK_V2_ANIMAL", "mikki"),
                                      raw_id, "bedtime", entry, pp, start_pose, end_pose,
                                      rec["frames"], rec["qa"], rec["file"], cv,
                                      meta=meta, kind=kind)
                    alias["file"] = new_e["file"]
                    new_entries.append(alias)
    existing_ids = {e["id"] for e in new_man["clips"]}
    for e in new_entries:
        if e["id"] in existing_ids:
            new_man["clips"] = [x for x in new_man["clips"] if x["id"] != e["id"]]
    new_man["clips"].extend(new_entries)
    if cat_order:
        pos = {eid: i for i, eid in enumerate(cat_order)}
        indexed = list(enumerate(new_man["clips"]))
        indexed.sort(key=lambda t: (0, pos[t[1]["id"]]) if t[1]["id"] in pos
                     else (1, t[0]))
        new_man["clips"] = [e for _, e in indexed]
    enabled = [e for e in new_man["clips"] if not e.get("disabled")]
    new_man["backgrounds"] = dict(M.BACKGROUNDS)
    new_man["qa_summary"] = {
        "patch": sum(1 for e in enabled if e.get("mode") == "patch"),
        "fullframe": sum(1 for e in enabled if e.get("mode") == "fullframe"),
    }
    # normalize integral durations written as 5.0 by the full builder (v2.2.3 has 5)
    for e in new_man["clips"]:
        d = e.get("durationSec")
        if isinstance(d, float) and d.is_integer():
            e["durationSec"] = int(d)
    # keep the accepted v2.2.3 key order: clips before qa_summary
    order = ["id", "name", "mode", "packed", "description", "backgrounds",
             "anchor", "clips", "qa_summary"]
    ordered = {k: new_man[k] for k in order if k in new_man}
    for k, v in new_man.items():
        if k not in ordered:
            ordered[k] = v
    new_man = ordered
    built_ids = {os.path.splitext(os.path.basename(e["file"]))[0]
                 for e in new_entries}
    built_ids |= set(recs)
    gate_entries = [e for e in new_man["clips"]
                    if os.path.splitext(os.path.basename(e["file"]))[0] in built_ids]
    if gate_entries:
        _gate_built_entries(gate_entries, out, args.animal, qa)
    mpath = os.path.join(out, "manifest.json")
    with open(mpath, "w", encoding="utf8") as fh:
        json.dump(new_man, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    with open(os.path.join(out, "QA.json"), "w", encoding="utf8") as fh:
        json.dump(qa, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    VG.check_manifest(mpath, fail=True,
                      csv_path=os.path.join(work, "verdict_crosscheck_update.csv"))
    VG.write_verdicts_json(out, mpath, pack_id=new_man.get("id") or cfg["pack_id"])
    graph_rep = GG.check_manifest(mpath, fail=True)
    json.dump(graph_rep, open(os.path.join(work, "graph_gate_update.json"), "w",
                              encoding="utf8"), ensure_ascii=False, indent=2)
    bad = BP._validate(os.path.join(out, "clips"), out, qa, new_man, cfg,
                       media_check=not args.skip_media_check)
    if bad:
        raise SystemExit(f"update validation failed: {len(bad)} problem(s)")
    if not args.no_split:
        split_out = args.split_out or (out.rstrip("\\/") + "_split")
        summary = BP._split_pack(out, split_out, cfg)
        print("SPLIT:", json.dumps({k: summary[k] for k in (
            "base_entries", "base_enabled", "plus_entries", "plus_enabled",
            "base_clip_files", "plus_clip_files", "overlap_files")},
            ensure_ascii=False), flush=True)
    summary = {
        "mode": "update",
        "animal": args.animal,
        "update_from": accepted, "out": out,
        "ids": ids, "rebuilt_stems": sorted(recs),
        "new_entries": [e["id"] for e in new_entries],
        "entries": len(new_man["clips"]),
        "enabled": len(enabled),
        "clip_files": len(os.listdir(os.path.join(out, "clips"))),
        "qa_summary": new_man["qa_summary"],
    }
    json.dump(summary, open(os.path.join(work, "update_summary.json"), "w",
                            encoding="utf8"), ensure_ascii=False, indent=2)
    print("DONE:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
