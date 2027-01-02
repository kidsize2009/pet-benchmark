"""Which checks still hold for which clip. A check is valid for ONE file: when the file changes, every check of it is open again.

Why: on 1 Jan 2027 a repaired clip left behind an old window silhouette, an old album picture, old test references and old
morning and evening copies. Each of them was found later, by somebody else. Nobody has to remember this list any more.

    python scripts/qa/ledger.py --animal mikki status <pack> [<second half>] [--ids A,B]     open work; exit 1 while there is any
    python scripts/qa/ledger.py --animal mikki mark gate,sheet <pack> ... --ids A,B --by claude [--note "..."]
    python scripts/qa/ledger.py --animal mikki mark window <pack> ... --ids A --by claude --na     this check does not apply

Steps, in this order:
  clean    the room is the plate (clean_take.py)                                    tool
  gate     clip_gate.py is green                                                    tool
  sheet    both sheets of clip_review.py were opened at full size                   Claude
  joins    first and last frame against every neighbour in this light               tool + Claude
  verdict  Pavel has seen THIS file (preview page or phone)                         Pavel
  sun      sun track made from the mask of this file (day clips)                    tool
  window   window silhouette made from this file, looked at in rain, snow, dusk     tool + Claude
  album    the card picture was cut from this file                                  tool + Claude
The ledger lives in animals/<id>/ledger.json and goes into git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
STEPS = ("clean", "gate", "sheet", "joins", "verdict", "sun", "window", "album")
DAY_ONLY = ("sun", "window")                     # the phone draws every other light from the day file


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def clips(packs, ids):
    wanted, seen = set(filter(None, (ids or "").split(","))), set()
    for folder in map(Path, packs):
        for name in ("manifest.json", "manifest_plus.json"):
            if not (folder / name).exists():
                continue
            for c in json.loads((folder / name).read_text(encoding="utf-8"))["clips"]:
                if c["file"] in seen:                        # bedtime plays the evening file: one file, one line
                    continue
                if not c.get("disabled") and (not wanted or c["id"] in wanted or c["id"].split("__")[0] in wanted):
                    seen.add(c["file"])
                    yield c, folder / c["file"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--animal", required=True)
    sub = ap.add_subparsers(dest="do", required=True)
    for name in ("status", "mark"):
        p = sub.add_parser(name)
        if name == "mark":
            p.add_argument("steps")
            p.add_argument("--by", required=True)
            p.add_argument("--note", default="")
            p.add_argument("--na", action="store_true")
        p.add_argument("packs", nargs="+")
        p.add_argument("--ids")
    a = ap.parse_args(argv)
    path = ROOT / "animals" / a.animal / "ledger.json"
    book = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"clips": {}}
    cache, todo, fine, files = {}, [], 0, list(clips(a.packs, a.ids))
    if not files:
        raise SystemExit("no such clips in the manifest")
    if a.do == "mark":
        steps = a.steps.split(",")
        if set(steps) - set(STEPS):
            raise SystemExit(f"steps are {', '.join(STEPS)}")
        if "verdict" in steps and a.by.lower() not in ("pavel", "павел"):
            raise SystemExit("the verdict is Pavel's")
    for clip, file in files:
        now = cache.setdefault(file, sha(file))
        entry = book["clips"].setdefault(clip["id"], {})
        if a.do == "mark":
            for s in steps:
                entry[s] = {"sha": now, "by": a.by, "date": date.today().isoformat(), **({"na": True} if a.na else {}), **({"note": a.note} if a.note else {})}
            continue
        need = [s for s in STEPS if not (s in DAY_ONLY and clip["phase"] != "day")]
        never = [s for s in need if s not in entry]
        old = [s for s in need if s in entry and entry[s]["sha"] != now]
        if never or old:
            todo.append((clip["id"], old, never))
        else:
            fine += 1
    if a.do == "mark":
        lines = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}" for k, v in sorted(book["clips"].items())]
        path.write_text('{"clips": {\n' + ",\n".join(lines) + "\n}}\n", encoding="utf-8")      # one line per file: readable in a diff
        print(f"{len(files)} clips: {a.steps} by {a.by}")
        return 0
    for cid, old, never in todo:
        print(cid, *(["| changed since:", ", ".join(old)] if old else []), *(["| never done:", ", ".join(never)] if never else []))
    open_ = Counter(s for _, old, never in todo for s in old + never)
    print(f"{fine} clips are complete, {len(todo)} are not", dict(open_) if open_ else "")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
