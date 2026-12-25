"""Verdict gate (ALLOWLIST) for the e4b_raw_v2 pack builds.

Rule (Pavel, 17 Dec 2026):
  * the prompt library is the single source of verdicts;
  * a take may enter a pack only with library take verdict "годен" or
    "с оговоркой";
  * a take with "брак" or with no verdict fails the build with a clear error
    listing every offending take;
  * until Pavel confirms the old takes that were approved before verdicts
    moved into the library, the gate may accept them from the one-time list
    prompts/library/_legacy_approved.json (each entry carries its source
    file + line).  The legacy list never overrides a library reject.

Every pack output also gets verdicts.json next to its manifest:
  { "_meta": {...}, "takes": { "<take id>": {verdict, reviewer, date, source,
    origin, status} } }
so the Android import can re-check it.

CLI:
  python verdict_gate.py [manifest.json] [--write-verdicts] [--no-fail]
"""
import os
import sys
import json
import glob
import csv
import re
from collections import Counter, defaultdict

import paths as P

ROOT = str(P.REPO_ROOT)
OUT = P.repo_path("out")
WORK = str(P.work_root())
LIB_DIR = P.repo_path(P.cfg()["paths"]["library_dir"])
LEGACY_FILE = P.repo_path("prompts/library/_legacy_approved.json")
PACK = str(P.work_root() / "unused_pack")
MAN = os.path.join(PACK, "manifest.json")
CSV_OUT = os.path.join(WORK, "verdict_crosscheck.csv")

ACCEPT = {"годен", "с оговоркой"}
REJECT = {"брак", "не берём", "не берем", "отклонён", "отклонен", "rejected"}
PHASE_SUFFIXES = ("__morning", "__evening", "__night", "__day")
REVERSED_SRC = {
    "MK-S-65_t1r": "MK-S-65_t1",
    "MK-S-65_t2r": "MK-S-65_t2",
    "MK-S-66_t1r": "MK-S-66_t1",
    "MK-S-66_t2r": "MK-S-66_t2",
}


def norm(p):
    return os.path.normcase(os.path.abspath(p)) if p else ""


def date_of(ts):
    ts = (ts or "").strip()
    return ts[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", ts) else ""


def load_library():
    lib_dir = os.environ.get("PACK_V2_LIBRARY_DIR") or LIB_DIR
    entries = {}
    takes = {}
    for f in sorted(glob.glob(os.path.join(lib_dir, "*.json"))):
        d = json.load(open(f, encoding="utf8"))
        d["_file"] = f
        entries[d["id"]] = d
        for i, t in enumerate(d.get("takes", [])):
            b = os.path.splitext(os.path.basename(t.get("file") or ""))[0]
            if b:
                takes[b] = {"entry": d, "take": t, "index": i, "file": f}
    return entries, takes


def load_legacy():
    # Stage 6c (17 Dec 2026): all legacy takes now carry library verdicts.
    # prompts/library/_legacy_approved.json is archived history only (empty
    # stub); the gate must pass from prompts/library/mikki alone and fail on
    # any take without a library verdict.
    return {}


def entry_take_key(stem):
    """Take id derived from a manifest file stem (alias used by importers)."""
    for suf in PHASE_SUFFIXES:
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def resolve_source_take(stem, takes):
    """Library take key that actually produced this manifest file stem."""
    if stem in takes:
        return stem
    if stem in REVERSED_SRC:
        return REVERSED_SRC[stem]
    for suf in PHASE_SUFFIXES:
        if stem.endswith(suf):
            base = stem[: -len(suf)]
            if base in takes:
                return base
            return REVERSED_SRC.get(base, base)
    return stem


def resolve_verdict_for_take(take_key, takes, legacy):
    """Return dict(verdict, reviewer, date, source, origin, status)."""
    hit = takes.get(take_key)
    if hit:
        t = hit["take"]
        v = (t.get("verdict") or "").strip()
        if v in ACCEPT:
            return {
                "verdict": v,
                "reviewer": t.get("verdict_reviewer") or "Pavel",
                "date": date_of(t.get("verdict_at")),
                "source": t.get("verdict_source")
                or f"prompts/library/mikki/{hit['entry']['id']}.json take {os.path.basename(t.get('file') or '')}",
                "origin": "library",
                "status": "accepted_from_library",
            }
        if v in REJECT or "брак" in v:
            return {
                "verdict": v or "брак",
                "reviewer": t.get("verdict_reviewer") or "Pavel",
                "date": date_of(t.get("verdict_at")),
                "source": t.get("verdict_source")
                or f"prompts/library/mikki/{hit['entry']['id']}.json take {os.path.basename(t.get('file') or '')}",
                "origin": "library",
                "status": "rejected",
            }
        # no valid library verdict -> fall through to legacy list
    # legacy list (one-time, for takes approved before library verdicts)
    lg = legacy.get(take_key)
    if lg:
        v = (lg.get("verdict") or "").strip()
        if v in ACCEPT:
            return {
                "verdict": v,
                "reviewer": lg.get("reviewer") or "Pavel",
                "date": (lg.get("date") or "")[:10],
                "source": lg.get("source") or "",
                "origin": "legacy_approved",
                "status": "accepted_from_legacy",
            }
        if v in REJECT or "брак" in v:
            return {
                "verdict": v,
                "reviewer": lg.get("reviewer") or "Pavel",
                "date": (lg.get("date") or "")[:10],
                "source": lg.get("source") or "",
                "origin": "legacy_approved",
                "status": "rejected",
            }
    return {
        "verdict": "",
        "reviewer": "",
        "date": "",
        "source": "",
        "origin": "none",
        "status": "no_verdict",
    }


def compute_rows(manifest_path=MAN):
    entries, takes = load_library()
    legacy = load_legacy()
    man = json.load(open(manifest_path, encoding="utf8"))
    rows = []
    for e in man["clips"]:
        stem = os.path.splitext(os.path.basename(e["file"]))[0]
        alias_key = entry_take_key(stem)
        src_take = resolve_source_take(stem, takes)
        rec = resolve_verdict_for_take(src_take, takes, legacy)
        ok = rec["verdict"] in ACCEPT and rec["status"] in (
            "accepted_from_library", "accepted_from_legacy")
        rows.append({
            "clip": e["id"],
            "file": e["file"],
            "stem": stem,
            "take_key": src_take,
            "alias_key": alias_key,
            "source_take": src_take,
            "phase": e.get("phase"),
            "kind": e.get("kind"),
            "family": e.get("family"),
            "disabled": bool(e.get("disabled")),
            "enabled": not bool(e.get("disabled")),
            "verdict": rec["verdict"],
            "reviewer": rec["reviewer"],
            "date": rec["date"],
            "source": rec["source"],
            "origin": rec["origin"],
            "status": rec["status"],
            "ok": ok,
        })
    return rows


def write_csv(rows, path=CSV_OUT):
    cols = ["clip", "stem", "take_key", "source_take", "phase", "kind", "family",
            "file", "enabled", "disabled", "verdict", "reviewer", "date",
            "origin", "status", "source", "ok"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    return path


def write_verdicts_json(pack_dir, manifest_path=None, pack_id=None, extra_meta=None):
    """Write verdicts.json next to the pack manifest."""
    manifest_path = manifest_path or os.path.join(pack_dir, "manifest.json")
    rows = compute_rows(manifest_path)
    man = json.load(open(manifest_path, encoding="utf8"))
    pack_id = pack_id or man.get("id") or os.path.basename(pack_dir)
    takes = {}
    order = {"accepted_from_library": 4, "accepted_from_legacy": 3,
             "rejected": 2, "no_verdict": 1}
    def put(key, r):
        rec = takes.get(key)
        if rec is None or order.get(r["status"], 0) > order.get(rec.get("status"), 0):
            takes[key] = {
                "verdict": r["verdict"],
                "reviewer": r["reviewer"],
                "date": r["date"],
                "source": r["source"],
                "origin": r["origin"],
                "status": r["status"],
            }
    # canonical take ids first (prefer enabled/accepted records over disabled)
    for r in sorted(rows, key=lambda x: (not x["enabled"], order.get(x["status"], 0))):
        put(r["take_key"], r)
    # alias keys derived from the file stem (phase suffix stripped)
    for r in sorted(rows, key=lambda x: (not x["enabled"], order.get(x["status"], 0))):
        if r["alias_key"] != r["take_key"]:
            put(r["alias_key"], r)
    meta = {
        "pack": pack_id,
        "generated": "2026-12-17",
        "accept": sorted(ACCEPT),
        "source_of_truth": "prompts/library/mikki (library only; "
                           "_legacy_approved.json archived/empty at Stage 6c)",
        "legacy_list": "archived history only (build/_to_delete/stage6c_backup/_legacy_approved.json)",
        "note": ("Enabled manifest clips must have a take verdict in "
                 "'accept'. Disabled manifest entries are not required to have "
                 "an accepted verdict; 'no_verdict' entries are disabled."),
    }
    if extra_meta:
        meta.update(extra_meta)
    out = {"_meta": meta, "takes": takes}
    p = os.path.join(pack_dir, "verdicts.json")
    with open(p, "w", encoding="utf8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return p, takes


def check_manifest(manifest_path=MAN, fail=True, csv_path=None, write_verdicts=False,
                   pack_dir=None):
    rows = compute_rows(manifest_path)
    if csv_path:
        write_csv(rows, csv_path)
    enabled = [r for r in rows if r["enabled"]]
    bad_rejected = [r for r in enabled if r["status"] == "rejected"]
    bad_missing = [r for r in enabled if r["status"] == "no_verdict"]
    bad = bad_rejected + bad_missing
    legacy_used = sorted({r["source_take"] for r in enabled
                          if r["status"] == "accepted_from_legacy"})
    print("VERDICT GATE: %d enabled clips, %d disabled; library-accepted %d, "
          "legacy-approved %d" % (
              len(enabled), len(rows) - len(enabled),
              sum(1 for r in enabled if r["status"] == "accepted_from_library"),
              sum(1 for r in enabled if r["status"] == "accepted_from_legacy")))
    if legacy_used:
        print("  legacy-approved takes (%d): %s" % (
            len(legacy_used), ", ".join(legacy_used)))
    if bad:
        print("VERDICT GATE FAIL (allowlist): %d enabled clip(s) use a rejected "
              "or unapproved take" % len(bad))
        by_take = defaultdict(list)
        for r in bad:
            by_take[(r["source_take"], r["status"], r["verdict"])].append(r["clip"])
        for (take, status, verdict), clips in sorted(by_take.items()):
            print("  TAKE %s: %s (verdict=%r) in %d clip(s): %s" % (
                take, status, verdict, len(clips), ", ".join(clips)))
        if fail:
            raise SystemExit(1)
        ok = False
    else:
        print("VERDICT GATE PASS (allowlist): every enabled clip has an "
              "accepted take verdict (library or legacy-approved)")
        ok = True
    if write_verdicts:
        pdir = pack_dir or os.path.dirname(os.path.abspath(manifest_path))
        p, _ = write_verdicts_json(pdir, manifest_path)
        print("wrote", p)
    return ok


def apply_disabled(man, disabled_path=None):
    """Make disabled.json authoritative for a manifest (in memory)."""
    disabled_path = disabled_path or P.repo_path(P.cfg()["paths"]["base"]["disabled"])
    disabled = json.load(open(disabled_path, encoding="utf8")) if os.path.exists(disabled_path) else {}
    n = 0
    for e in man["clips"]:
        if e["id"] in disabled:
            e["disabled"] = True
            e["disabledReason"] = disabled[e["id"]]
            e.pop("avoidNext", None)
            n += 1
        else:
            e.pop("disabled", None)
            e.pop("disabledReason", None)
    return n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    fail = "--no-fail" not in argv
    write_v = "--write-verdicts" in argv
    argv = [a for a in argv if not a.startswith("--")]
    mpath = argv[0] if argv else MAN
    rows = compute_rows(mpath)
    print(Counter(r["status"] for r in rows))
    check_manifest(mpath, fail=fail, write_verdicts=write_v)


if __name__ == "__main__":
    main()
