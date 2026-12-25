#!/usr/bin/env python
"""Mikki pack v2 builder CLI.

Usage:
  python scripts/pack_v2/build_pack.py --animal mikki --out build/pack_v2_repro

Rebuilds the accepted pack v2.2.3 from the raw takes + prompt library verdicts
(no generation, no API calls). Temporary files live under --work-dir (default
build/pack_v2_work). Output pack: manifest.json, QA.json, APP_SPEC.md,
verdicts.json, bg_*.png, clips/*.mp4; D1 base/plus split at <out>_split.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_results(path):
    if os.path.exists(path):
        return json.load(open(path, encoding="utf8"))
    return {}


def _save_results(path, done):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        json.dump(done, fh, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _finished(stem, rec, clips_dir):
    if not rec or rec.get("mode") == "ERR":
        return False
    if rec.get("mode") == "excluded":
        return True
    return os.path.exists(os.path.join(clips_dir, stem + ".mp4"))


def _run_stage(name, worker_fn, stems, base_args, work_dir, out_dir, resume,
               max_workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rpath = os.path.join(work_dir, "results", name + ".json")
    done = _load_results(rpath) if resume else {}
    clips_dir = os.path.join(out_dir, "clips")
    todo = [s for s in stems if not _finished(s, done.get(s), clips_dir)]
    print(f"[{name}] {len(todo)}/{len(stems)} clips to build "
          f"({max_workers} workers)", flush=True)
    if not todo:
        return done
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(worker_fn, dict(base_args, stem=s)): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            stem, rec = fut.result()
            done[stem] = rec
            _save_results(rpath, done)
            g = rec.get("gate") or rec.get("ff_gate") or {}
            print(f"[{name} {i}/{len(todo)}] {stem} {rec.get('mode')} "
                  f"ok={g.get('ok')} {rec.get('sec', '')}s "
                  f"elapsed={(time.time() - t0) / 60:.1f}m"
                  + (f" ERR {str(rec.get('error'))[:160]}"
                     if rec.get("mode") == "ERR" else ""), flush=True)
    return done


def _run_h16(base_args, work_dir, out_dir, resume, max_workers):
    from concurrent.futures import ProcessPoolExecutor
    import workers
    rpath = os.path.join(work_dir, "results", "h16.json")
    done = _load_results(rpath) if resume else {}
    stems = ["MK-H-16", "MK-H-16__morning", "MK-H-16__evening"]
    clips_dir = os.path.join(out_dir, "clips")
    if resume and all(_finished(s, done.get(s), clips_dir) for s in stems):
        print("[h16] already done", flush=True)
        return done
    print("[h16] building 3 clips", flush=True)
    with ProcessPoolExecutor(max_workers=1) as ex:
        res = ex.submit(workers.work_h16, base_args).result()
    if "__error__" in res:
        err = res["__error__"]
        for s in stems:
            done[s] = dict(err)
    else:
        for s in stems:
            rec = dict(res[s])
            rec["stage"] = "6c"
            done[s] = rec
    _save_results(rpath, done)
    return done


def _pack_stems(cfg):
    import s5_spec
    import s5_common
    import manifest
    base_meta = json.load(open(
        os.path.join(HERE, "data", "base_manifest.json"), encoding="utf8"))
    base_stems = sorted({os.path.splitext(os.path.basename(e["file"]))[0]
                         for e in base_meta["clips"]})
    rejected = manifest.REMOVED_STEMS
    h16_stems = {"MK-H-16", "MK-H-16__morning", "MK-H-16__evening"}
    loops_stems = sorted(s5_common.STEMS)
    a1_stems = sorted(manifest.a1_stem_meta())
    edge = sorted(cfg["edge_affected"])
    edge_set = set(edge)
    edge_loops = [s for s in edge if s in s5_common.STEMS]
    edge_base = [s for s in edge if s not in s5_common.STEMS]
    base_build = [s for s in base_stems
                  if s not in rejected and s not in h16_stems
                  and s not in edge_set]
    loops_build = [s for s in loops_stems if s not in edge_set]
    return {
        "base_all": base_stems,
        "base_build": base_build,
        "loops_all": loops_stems,
        "loops_build": loops_build,
        "a1": a1_stems,
        "h16": sorted(h16_stems),
        "edge": edge,
        "edge_base": edge_base,
        "edge_loops": edge_loops,
        "rejected": sorted(rejected),
    }


def _write_pack(out_dir, cfg, base_recs, loops_recs, a1_recs, h16_recs,
                edge_recs, all_stems):
    import manifest
    import verdict_gate as VG
    os.makedirs(os.path.join(out_dir, "clips"), exist_ok=True)
    man = manifest.assemble_manifest(base_recs, loops_recs, a1_recs,
                                     h16_recs, edge_recs, cfg)
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w", encoding="utf8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    qa = {}
    for stem in all_stems:
        if stem in manifest.REMOVED_STEMS:
            prev = "patch" if stem == "MK-R-05" else "fullframe"
            rec = qa.get(stem)
            if rec is None:
                rec = {"previous_mode": prev, "mode": "excluded",
                       "excluded_reason": manifest.REMOVED_REASON}
            qa[stem] = rec
            continue
        if stem in edge_recs:
            rec = edge_recs[stem]
            rec["stage"] = "6d-edge"
        elif stem in h16_recs:
            rec = dict(h16_recs[stem])
            rec["stage"] = "6c"
            rec["replaced_take"] = "b3-fix retake-v2 (original b3 = брак)"
        elif stem in loops_recs:
            rec = loops_recs[stem]
        elif stem in a1_recs:
            rec = a1_recs[stem]
        else:
            rec = base_recs.get(stem)
        if rec is None:
            rec = {"mode": "excluded"}
        qa[stem] = rec
    with open(os.path.join(out_dir, "QA.json"), "w", encoding="utf8") as fh:
        json.dump(qa, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # plates + APP_SPEC
    for phase, name in (("morning", "bg_morning.png"),
                        ("day", "bg_day.png"),
                        ("evening", "bg_evening.png"),
                        ("night", "bg_night.png")):
        src = os.path.realpath(
            os.path.join(os.path.dirname(HERE), "..", ".."))
        plate_rel = cfg["paths"]["base"]["plates"][phase]
        plate_src = os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                 plate_rel.replace("/", os.sep))
        plate_src = os.path.normpath(plate_src)
        shutil.copyfile(plate_src, os.path.join(out_dir, name))
    shutil.copyfile(os.path.join(HERE, "data", "APP_SPEC.md"),
                    os.path.join(out_dir, "APP_SPEC.md"))

    # verdict gate (library-only allowlist) + verdicts.json
    work = os.environ["PACK_V2_WORK_DIR"]
    VG.check_manifest(mpath, fail=True,
                      csv_path=os.path.join(work, "verdict_crosscheck.csv"))
    VG.write_verdicts_json(out_dir, mpath, pack_id=cfg["pack_id"])
    return man, qa


def _validate(clips_dir, out_dir, qa, man, cfg, media_check=True):
    import verdict_gate as VG
    bad = []
    files_on_disk = set(os.listdir(clips_dir)) if os.path.isdir(clips_dir) else set()
    expected = {s + ".mp4" for s, r in qa.items()
                if r.get("mode") != "excluded"}
    missing = sorted(expected - files_on_disk)
    extra = sorted(files_on_disk - expected)
    if missing:
        bad.append(("missing clips", missing[:10], len(missing)))
    if extra:
        bad.append(("unexpected clips", extra[:10], len(extra)))
    for e in man["clips"]:
        stem = os.path.splitext(os.path.basename(e["file"]))[0]
        r = qa.get(stem)
        if r is None or r.get("mode") == "excluded":
            bad.append((stem, "manifest entry for missing/excluded clip"))
            continue
        if e.get("mode") != r.get("mode"):
            bad.append((stem, "manifest/QA mode mismatch"))
        if e.get("mode") == "patch":
            pf = e.get("patch") or {}
            if not os.path.exists(os.path.join(out_dir, pf.get("plate", "?"))):
                bad.append((stem, "missing plate " + str(pf.get("plate"))))
            g = r.get("gate") or {}
            if g.get("rect") and list(pf.get("rect") or []) != list(g["rect"]):
                bad.append((stem, "patch rect mismatch"))
    if media_check:
        import paths as P
        ffmpeg = P.ffmpeg_path()
        for stem in sorted(s for s, r in qa.items()
                           if r.get("mode") != "excluded"):
            p = os.path.join(clips_dir, stem + ".mp4")
            if not os.path.exists(p):
                continue
            r = qa[stem]
            out = subprocess.run([ffmpeg, "-hide_banner", "-i", p],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
            t = out.stderr.decode("utf8", "replace")
            m = re.search(r", (\d+)x(\d+)[ ,]", t)
            if not m:
                bad.append((stem, "no media size"))
                continue
            w, h = int(m.group(1)), int(m.group(2))
            if r.get("mode") == "patch":
                rect = (r.get("gate") or {}).get("rect")
                want = (rect[2] - rect[0], rect[3] - rect[1]) if rect else None
            else:
                want = (int(cfg["render"]["width"]), int(cfg["render"]["height"]))
            if want and (w, h) != want:
                bad.append((stem, f"size {w}x{h} != {want}"))
            dm = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
            if dm and r.get("frames"):
                secs = (int(dm.group(1)) * 3600 + int(dm.group(2)) * 60
                        + float(dm.group(3)))
                if abs(secs - int(r["frames"]) / 24.0) > 0.15:
                    bad.append((stem, f"duration {secs:.2f}s vs {r['frames']} frames"))
    print(f"VALIDATE: {len(qa)} QA stems, {len(man['clips'])} manifest entries, "
          f"bad={len(bad)}", flush=True)
    for b in bad[:30]:
        print("  ", b)
    return bad


def _split_pack(src, dst, cfg):
    import verdict_gate as VG
    import manifest
    man = json.load(open(os.path.join(src, "manifest.json"), encoding="utf8"))
    base_clips, plus_clips, reasons = manifest.split_clips(man, cfg["split"])
    base_dir = os.path.join(dst, "mikkibase", "src", "main", "assets",
                            "packs", "mikki_room_v2")
    plus_dir = os.path.join(dst, "mikkiplus", "src", "main", "assets",
                            "packs", "mikki_room_v2")
    os.makedirs(os.path.join(base_dir, "clips"), exist_ok=True)
    os.makedirs(os.path.join(plus_dir, "clips"), exist_ok=True)
    bm = manifest.split_manifest_dict(man, base_clips, cfg["split"]["base_suffix"],
                                      cfg["split"]["base_desc"], cfg["split"])
    pm = manifest.split_manifest_dict(man, plus_clips, cfg["split"]["plus_suffix"],
                                      cfg["split"]["plus_desc"], cfg["split"])
    with open(os.path.join(base_dir, "manifest.json"), "w", encoding="utf8") as fh:
        json.dump(bm, fh, ensure_ascii=False, indent=2); fh.write("\n")
    with open(os.path.join(plus_dir, "manifest_plus.json"), "w", encoding="utf8") as fh:
        json.dump(pm, fh, ensure_ascii=False, indent=2); fh.write("\n")

    def copy_pack(clips, pack_dir, bg, spec):
        files = sorted({e["file"] for e in clips})
        for rel in files:
            s = os.path.join(src, rel)
            d = os.path.join(pack_dir, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
        if bg:
            for name in ("bg_day.png", "bg_morning.png", "bg_evening.png",
                         "bg_night.png"):
                shutil.copy2(os.path.join(src, name), os.path.join(pack_dir, name))
        if spec:
            shutil.copy2(os.path.join(src, "APP_SPEC.md"),
                         os.path.join(pack_dir, "APP_SPEC.md"))
        return files

    bfiles = copy_pack(base_clips, base_dir, True, True)
    pfiles = copy_pack(plus_clips, plus_dir, False, False)
    bp, bt = VG.write_verdicts_json(
        base_dir, os.path.join(base_dir, "manifest.json"), pack_id="mikki_base")
    pp, pt = VG.write_verdicts_json(
        plus_dir, os.path.join(plus_dir, "manifest_plus.json"), pack_id="mikki_plus")
    all_files = sorted(set(bfiles) | set(pfiles))
    fside = {f: [] for f in all_files}
    for f in bfiles:
        fside[f].append("base")
    for f in pfiles:
        fside[f].append("plus")
    with open(os.path.join(dst, "split_files.csv"), "w", encoding="utf8",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "pack", "bytes"])
        for f in all_files:
            sz = os.path.getsize(os.path.join(src, f))
            w.writerow([f, "+".join(fside[f]), sz])

    def size_of(root):
        tot = 0; n = 0
        for dp, _, fs in os.walk(root):
            for f in fs:
                tot += os.path.getsize(os.path.join(dp, f)); n += 1
        return tot, n
    btot, bn = size_of(base_dir)
    ptot, pn = size_of(plus_dir)
    summary = {
        "source_pack": os.path.abspath(src),
        "split_root": os.path.abspath(dst),
        "base_manifest": os.path.relpath(os.path.join(base_dir, "manifest.json"),
                                         dst).replace("\\", "/"),
        "plus_manifest": os.path.relpath(os.path.join(plus_dir, "manifest_plus.json"),
                                         dst).replace("\\", "/"),
        "base_entries": len(base_clips),
        "base_enabled": sum(1 for e in base_clips if not e.get("disabled")),
        "plus_entries": len(plus_clips),
        "plus_enabled": sum(1 for e in plus_clips if not e.get("disabled")),
        "base_clip_files": len(bfiles),
        "plus_clip_files": len(pfiles),
        "overlap_files": [f for f in all_files if len(fside[f]) > 1],
        "base_total_bytes": btot, "base_files": bn,
        "plus_total_bytes": ptot, "plus_files": pn,
        "base_mib": round(btot / 1048576.0, 2),
        "plus_mib": round(ptot / 1048576.0, 2),
        "reason_counts": {k: sum(1 for v in reasons.values() if v == k)
                          for k in sorted(set(reasons.values()))},
        "verdicts_base": bp, "verdicts_plus": pp,
        "base_verdict_takes": len(bt), "plus_verdict_takes": len(pt),
    }
    json.dump(summary, open(os.path.join(dst, "split_summary.json"), "w",
                            encoding="utf8"), ensure_ascii=False, indent=2)
    for label, mdir, mname in (("base", base_dir, "manifest.json"),
                               ("plus", plus_dir, "manifest_plus.json")):
        ok = VG.check_manifest(os.path.join(mdir, mname), fail=True)
        if not ok:
            raise SystemExit(f"split verdict gate failed for {label}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Mikki pack v2")
    ap.add_argument("--animal", default="mikki")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reuse-setup", action="store_true")
    ap.add_argument("--skip-media-check", action="store_true")
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--split-out", default=None)
    ap.add_argument("--only-stages", default="")
    ap.add_argument("--update-from", default=None,
                    help="accepted pack dir: copy it, rebuild only --ids, update manifest/split")
    ap.add_argument("--ids", default="", help="comma-separated clip/take ids for --update-from")
    ap.add_argument("--passport", default=None,
                    help="passport JSON override (update mode / tests)")
    ap.add_argument("--library-dir", default=None,
                    help="prompt library dir override (update mode / tests)")
    args = ap.parse_args(argv)

    os.environ["PACK_V2_ANIMAL"] = args.animal
    if args.passport:
        os.environ["PACK_V2_PASSPORT"] = os.path.abspath(args.passport)
    if args.library_dir:
        os.environ["PACK_V2_LIBRARY_DIR"] = os.path.abspath(args.library_dir)
    if args.work_dir:
        os.environ["PACK_V2_WORK_DIR"] = args.work_dir
    else:
        root = os.path.dirname(os.path.dirname(HERE))
        os.environ["PACK_V2_WORK_DIR"] = os.path.join(root, "build",
                                                      "pack_v2_work")
    work = os.environ["PACK_V2_WORK_DIR"]
    os.makedirs(work, exist_ok=True)
    out = os.path.abspath(args.out)
    workers = args.workers or min(8, os.cpu_count() or 4)
    workers = max(1, workers)

    import paths as P
    import manifest
    import setup
    import workers as Wk
    cfg = P.cfg()
    if args.update_from:
        import update_pack
        os.makedirs(out, exist_ok=True)
        update_pack.run_update(args)
        return
    os.makedirs(out, exist_ok=True)
    clips_dir = os.path.join(out, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    print(f"animal={args.animal} out={out} work={work} workers={workers}",
          flush=True)
    # deterministic stage inputs (masks / rects / registration)
    t0 = time.time()
    setup_ready = all(os.path.exists(p) for p in (
        os.path.join(work, "stage5", "rects.json"),
        os.path.join(work, "stage5b", "registration.json"),
        os.path.join(work, "stage6", "rects.json"),
        os.path.join(work, "stage6", "registration.json"))) and \
        os.path.isdir(os.path.join(work, "stage5", "masks")) and \
        os.path.isdir(os.path.join(work, "stage6", "masks"))
    if args.reuse_setup and setup_ready:
        print("setup reused from work dir", flush=True)
    else:
        print("preparing loops masks + registration...", flush=True)
        setup.prepare_loops(workers=min(4, workers))
        print("preparing A1 masks + registration...", flush=True)
        setup.prepare_a1()
        print(f"setup done in {(time.time() - t0):.1f}s", flush=True)

    stems = _pack_stems(cfg)
    only = {s for s in args.only_stages.split(",") if s}
    base_args = {"out": out, "work": work, "animal": args.animal}

    recs = {"base": {}, "base_probe": {}, "loops": {}, "a1": {}, "h16": {},
            "edge": {}}
    if not only or "base" in only or "base_probe" in only:
        recs["base"] = _run_stage("base", Wk.work_base, stems["base_build"],
                                  base_args, work, out, args.resume, workers)
        recs["base_probe"] = _run_stage(
            "base_probe", Wk.work_base, stems["edge_base"],
            dict(base_args, probe_only=True), work, out, args.resume, workers)
    else:
        recs["base"] = _load_results(os.path.join(work, "results", "base.json"))
        recs["base_probe"] = _load_results(
            os.path.join(work, "results", "base_probe.json"))
    if not only or "loops" in only:
        recs["loops"] = _run_stage("loops", Wk.work_loops, stems["loops_build"],
                                   base_args, work, out, args.resume, workers)
    else:
        recs["loops"] = _load_results(os.path.join(work, "results", "loops.json"))
    if not only or "a1" in only:
        recs["a1"] = _run_stage("a1", Wk.work_a1, stems["a1"],
                                base_args, work, out, args.resume, workers)
    else:
        recs["a1"] = _load_results(os.path.join(work, "results", "a1.json"))
    if not only or "h16" in only:
        recs["h16"] = _run_h16(base_args, work, out, args.resume, workers)
    else:
        recs["h16"] = _load_results(os.path.join(work, "results", "h16.json"))
    if not only or "edge" in only:
        edge_args = dict(base_args)
        edge_args["base_recs"] = recs["base_probe"]
        recs["edge"] = _run_stage("edge", Wk.work_edge, stems["edge"],
                                  edge_args, work, out, args.resume, workers)
    else:
        recs["edge"] = _load_results(os.path.join(work, "results", "edge.json"))

    errors = [(stage, s, r.get("error"))
              for stage, d in recs.items()
              for s, r in d.items() if r.get("mode") == "ERR"]
    if errors:
        for e in errors[:20]:
            print("ERROR", e, flush=True)
        raise SystemExit(f"{len(errors)} stage build errors")

    base_recs = dict(recs["base"])
    base_recs.update(recs["base_probe"])
    base_recs.update(recs["h16"])
    for s in stems["edge_base"]:
        if s in recs["edge"]:
            base_recs[s] = recs["edge"][s]
    loops_recs = dict(recs["loops"])
    for s in stems["edge_loops"]:
        if s in recs["edge"]:
            loops_recs[s] = recs["edge"][s]
    a1_recs = recs["a1"]
    h16_recs = recs["h16"]
    edge_recs = recs["edge"]
    all_stems = sorted(set(stems["base_all"]) | set(stems["loops_all"])
                       | set(stems["a1"]))

    man, qa = _write_pack(out, cfg, base_recs, loops_recs, a1_recs,
                          h16_recs, edge_recs, all_stems)
    import graph_gate as GG
    GG.check_manifest(mpath, fail=True)
    bad = _validate(clips_dir, out, qa, man, cfg,
                    media_check=not args.skip_media_check)
    if bad:
        raise SystemExit(f"validation failed: {len(bad)} problem(s)")

    if not args.no_split:
        split_out = args.split_out or (out.rstrip("\\/") + "_split")
        summary = _split_pack(out, split_out, cfg)
        print("SPLIT:", json.dumps({k: summary[k] for k in (
            "base_entries", "base_enabled", "plus_entries", "plus_enabled",
            "base_clip_files", "plus_clip_files", "overlap_files",
            "base_verdict_takes", "plus_verdict_takes")}, ensure_ascii=False),
            flush=True)
    summary = {
        "animal": args.animal,
        "out": out,
        "entries": len(man["clips"]),
        "enabled": sum(1 for e in man["clips"] if not e.get("disabled")),
        "clip_files": len(os.listdir(clips_dir)),
        "qa_summary": man.get("qa_summary"),
        "stages": {k: len(v) for k, v in recs.items()},
    }
    json.dump(summary, open(os.path.join(work, "build_summary.json"), "w",
                            encoding="utf8"), ensure_ascii=False, indent=2)
    print("DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
