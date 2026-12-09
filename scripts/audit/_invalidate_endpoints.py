import json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "out", "audit", "colourfix1")
PARTIAL = os.path.join(OUT, "partial")
END = os.path.join(OUT, "endpoints")
needles = [x.strip() for x in sys.argv[1].split(",") if x.strip()]
removed = 0
for name in os.listdir(PARTIAL):
    if not name.endswith(".json") or name.startswith("PROF"):
        continue
    rec = json.load(open(os.path.join(PARTIAL, name), encoding="utf8"))
    if not any(n in rec["display_id"] for n in needles):
        continue
    sid = name[:-5]
    for suffix in ("_first.bin", "_last.bin", "_first_mask.png", "_last_mask.png"):
        p = os.path.join(END, sid + suffix)
        if os.path.exists(p):
            os.remove(p)
            removed += 1
print("removed", removed, "endpoint files")
