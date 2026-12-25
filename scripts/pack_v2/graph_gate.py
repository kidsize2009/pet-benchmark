"""Manifest graph gate (APP_SPEC.md "Graph safety and disabled clips").

Checked on the enabled graph, avoidNext respected, per phase:
  * every enabled clip has at least one allowed successor;
  * every ordinary clip is reachable from the phase's main idle (idle_standing)
    and can return to it;
  * hiddenOnly, place and night clips use the documented hidden / surprise /
    night cut paths: they may be entered from and left to the phase main idle;
  * no dead ends, no unreachable clips, no islands.
"""
import json
import os
from collections import defaultdict

import paths as P


def _main_idle(entries):
    mains = [e for e in entries
             if not e.get("disabled") and e.get("kind") == "idle"
             and (e.get("family") == "idle_standing" or e.get("poseStart") == "standing")]
    mains.sort(key=lambda e: (e.get("family") != "idle_standing", e.get("id", "")))
    return mains[0]["id"] if mains else None


def check(manifest, fail=False):
    clips = manifest.get("clips") or []
    enabled = [e for e in clips if not e.get("disabled")]
    by_id = {e["id"]: e for e in enabled}
    phases = defaultdict(list)
    for e in enabled:
        phases[e.get("phase") or "day"].append(e)
    report = {"phases": {}, "dead_ends": [], "unreachable": [], "no_return": [],
              "islands": [], "ok": True}
    for phase, entries in sorted(phases.items()):
        ids = [e["id"] for e in entries]
        main = _main_idle(entries)
        cut = set()
        for e in entries:
            if e.get("hiddenOnly") or e.get("place") or phase == "night":
                cut.add(e["id"])
        adj = defaultdict(set)
        radj = defaultdict(set)
        for a in entries:
            avoid = set(a.get("avoidNext") or [])
            for b in entries:
                if b["id"] == a["id"] and a.get("kind") != "idle":
                    continue
                if b["id"] in avoid:
                    continue
                if b.get("poseStart") == a.get("poseEnd"):
                    adj[a["id"]].add(b["id"])
                    radj[b["id"]].add(a["id"])
        if main:
            for cid in cut:
                if cid == main:
                    continue
                adj[main].add(cid)
                radj[cid].add(main)
                adj[cid].add(main)
                radj[main].add(cid)
        dead = [i for i in ids if not adj[i]]
        if main:
            reach = set()
            stack = [main]
            while stack:
                x = stack.pop()
                if x in reach:
                    continue
                reach.add(x)
                stack.extend(adj[x] - reach)
            back = set()
            stack = [main]
            while stack:
                x = stack.pop()
                if x in back:
                    continue
                back.add(x)
                stack.extend(radj[x] - back)
        else:
            reach = set(ids)
            back = set(ids)
        unreachable = [i for i in ids if i not in reach]
        no_return = [i for i in ids if i not in back]
        islands = sorted(set(dead) | set(unreachable) | set(no_return))
        for i in dead:
            report["dead_ends"].append({"phase": phase, "id": i})
        for i in unreachable:
            report["unreachable"].append({"phase": phase, "id": i})
        for i in no_return:
            report["no_return"].append({"phase": phase, "id": i})
        for i in islands:
            report["islands"].append({"phase": phase, "id": i})
        report["phases"][phase] = {
            "enabled": len(ids), "main_idle": main, "edges": sum(len(v) for v in adj.values()),
            "dead_ends": len(dead), "unreachable": len(unreachable),
            "no_return": len(no_return), "islands": len(islands),
        }
        if islands:
            report["ok"] = False
    if fail and not report["ok"]:
        print("GRAPH GATE FAIL: %d dead ends, %d unreachable, %d cannot return, %d islands" % (
            len(report["dead_ends"]), len(report["unreachable"]),
            len(report["no_return"]), len(report["islands"])))
        for key in ("dead_ends", "unreachable", "no_return"):
            for row in report[key][:12]:
                print("  %s: %s" % (key, row))
        raise SystemExit(1)
    return report


def check_manifest(manifest_path, fail=True):
    man = json.load(open(manifest_path, encoding="utf8"))
    rep = check(man, fail=fail)
    print("GRAPH GATE: %d enabled clips in %d phases; dead ends %d, unreachable %d, "
          "cannot return %d -> %s" % (
              sum(p["enabled"] for p in rep["phases"].values()), len(rep["phases"]),
              len(rep["dead_ends"]), len(rep["unreachable"]),
              len(rep["no_return"]), "PASS" if rep["ok"] else "FAIL"))
    return rep


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else str(
        P.work_root() / "unused_pack" / "manifest.json")
    check_manifest(path, fail="--no-fail" not in sys.argv)
