import json, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BEFORE = os.path.join(ROOT, "out", "audit", "colour")
AFTER = os.path.join(ROOT, "out", "audit", "colourfix1")
PHASES = ["day", "morning", "evening", "night"]
ZONES = ["wall_left", "wall_right", "window", "door", "armchair_plaid", "cushion_ring", "rug", "floor"]


def load(path):
    return json.load(open(path, encoding="utf8"))


def stat(recs, key):
    vals = []
    for r in recs:
        vs = [z[key] for z in r["zones"].values() if z.get("valid") and z.get(key) is not None]
        if vs:
            vals.append(max(vs))
    return vals


b = load(os.path.join(BEFORE, "index.json"))
a = load(os.path.join(AFTER, "index.json"))
bc = {c["file"]: c for c in b["clips_data"]}
ac = {c["file"]: c for c in a["clips_data"]}
common = sorted(set(bc) & set(ac))

out = {"counts": {}, "phase": {}}
for ph in PHASES:
    rows_b = [bc[f] for f in common if bc[f]["phase"] == ph]
    rows_a = [ac[f] for f in common if ac[f]["phase"] == ph]
    d = {}
    for key in ("tint", "drift", "seam"):
        vb, va = stat(rows_b, key), stat(rows_a, key)
        d[key] = {"before_median": round(float(np.median(vb)), 3) if vb else None,
                  "after_median": round(float(np.median(va)), 3) if va else None}
    d["clips"] = len(rows_a)
    out["phase"][ph] = d

for key in ("tint", "drift", "flicker", "seam", "colour_tag"):
    out["counts"][key] = {
        "before": sum(1 for f in common if bc[f]["flags"][key]),
        "after": sum(1 for f in common if ac[f]["flags"][key]),
    }
out["counts"]["clips_before"] = len(common)
out["counts"]["clips_after"] = len(common)

# zone medians
out["zone_tint"] = {}
for ph in PHASES:
    out["zone_tint"][ph] = {}
    for z in ZONES:
        vb = [bc[f]["zones"][z]["tint"] for f in common if bc[f]["phase"] == ph
              and bc[f]["zones"][z].get("valid") and bc[f]["zones"][z].get("tint") is not None]
        va = [ac[f]["zones"][z]["tint"] for f in common if ac[f]["phase"] == ph
              and ac[f]["zones"][z].get("valid") and ac[f]["zones"][z].get("tint") is not None]
        out["zone_tint"][ph][z] = {
            "before": round(float(np.median(vb)), 3) if vb else None,
            "after": round(float(np.median(va)), 3) if va else None,
        }

# worst clips after
worst = sorted(a["clips_data"], key=lambda r: -r["score"])[:10]
out["worst_after_clips"] = [
    {"clip": r["display_id"], "phase": r["phase"], "score": r["score"],
     "metric": r["worst_metric"], "zone": r["worst_zone"], "flags": [k for k, v in r["flags"].items() if v]}
    for r in worst
]

# night window seam and tint
out["night_window"] = {}
for cid in ("MK-S-05__night", "MK-S-12__night"):
    d = {}
    for label, base in (("before", BEFORE), ("after", AFTER)):
        p = os.path.join(base, "partial", cid + ".json")
        if os.path.exists(p):
            r = load(p)
            z = r["zones"]["window"]
            d[label] = {"seam": z.get("seam"), "tint": z.get("tint"), "drift": z.get("drift")}
    out["night_window"][cid] = d

# surprise first-frame MAE vs plate
from PIL import Image
plate = np.asarray(Image.open(os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2", "bg_day.png")).convert("RGB")).astype(np.float32)
d = {}
for label, base in (("before", BEFORE), ("after", AFTER)):
    p = os.path.join(base, "endpoints", "MK-R-09_first.bin")
    if os.path.exists(p):
        fr = np.fromfile(p, np.uint8).reshape(1280, 720, 3).astype(np.float32)
        d[label] = {"mae": round(float(np.abs(fr - plate).mean()), 3)}
out["surprise"] = load(os.path.join(AFTER, "compare.json"))["review"]["surprise"]

with open(os.path.join(AFTER, "report_numbers.json"), "w", encoding="utf8") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
