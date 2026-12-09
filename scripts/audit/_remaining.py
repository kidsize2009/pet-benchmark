import json, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
meta = json.load(open(os.path.join(ROOT, "out", "audit", "colour", "clips_input.json"), encoding="utf8"))["clips"]
done = set(os.path.basename(p)[:-5] for p in os.listdir(os.path.join(ROOT, "out", "exp", "_work", "colourfix1")) if p.endswith(".json"))
stems = []
for c in meta:
    s = c["stem"]
    if re.search(r"__(morning|evening|night)$", s):
        continue
    if c["phase"] not in ("day", "night"):
        continue
    if c["phase"] == "night" and s not in ("MK-S-05", "MK-S-12"):
        continue
    if s in done:
        continue
    if not os.path.exists(os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2", "clips", s + ".mp4")):
        continue
    stems.append(s)
stems = sorted(set(stems))
print("remaining", len(stems))
for i in range(3):
    chunk = stems[i::3]
    print("CHUNK", i, len(chunk), ",".join(chunk))
