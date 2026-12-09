import glob, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORK = os.path.join(ROOT, "out", "exp", "_work", "colourfix1")
OUT = os.path.join(ROOT, "out", "exp", "colourfix1", "build.json")
clips = {}
for p in sorted(glob.glob(os.path.join(WORK, "*.json"))):
    rec = json.load(open(p, encoding="utf8"))
    clips[rec["stem"]] = rec
doc = {
    "clips": clips,
    "clip_count": len(clips),
    "note": "Consolidated from the per-clip markers in out/exp/_work/colourfix1.",
}
with open(OUT, "w", encoding="utf8") as fh:
    json.dump(doc, fh, indent=2)
print("wrote", OUT, "clips", len(clips))
