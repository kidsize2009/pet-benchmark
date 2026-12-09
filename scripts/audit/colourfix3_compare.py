#!/usr/bin/env python
"""Compare colourfix1/2/3 audit metrics and decoded gates."""
import csv
import json
import os
import sys

import numpy as np

import colourfix3_common as C3

ROOT = C3.ROOT
AUD = {k: os.path.join(ROOT, "out", "audit", k) for k in ("colourfix1", "colourfix2", "colourfix3")}


def load_idx(name):
    with open(os.path.join(AUD[name], "index.json"), encoding="utf8") as fh:
        idx = json.load(fh)
    recs = {r["display_id"]: r for r in idx["clips_data"]}
    for r in recs.values():
        vals = [z for z in r["zones"].values() if z.get("valid")]
        r["_tint"] = max((z["tint"] for z in vals), default=0.0)
        r["_flicker"] = max((z["flicker"] for z in vals), default=0.0)
        r["_drift"] = max((z["drift"] for z in vals), default=0.0)
        r["_seam"] = max((z["seam"] for z in vals), default=0.0)
    return idx, recs


def load_pairs(name):
    path = os.path.join(AUD[name], "pairs.csv")
    rows = []
    with open(path, newline="", encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            rows.append(float(r["step"]))
    return np.asarray(rows, np.float32)


def load_gate(path):
    with open(path, encoding="utf8") as fh:
        d = json.load(fh)
    return d


def dist(vals):
    vals = np.asarray(vals, np.float32)
    return {
        "n": int(len(vals)),
        "median": round(float(np.median(vals)), 4),
        "p90": round(float(np.percentile(vals, 90)), 4),
        "max": round(float(np.max(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
    }


def summarize(name, recs, pairs, gate):
    return {
        "clips": len(recs),
        "tint": dist([r["_tint"] for r in recs.values()]),
        "flicker": dist([r["_flicker"] for r in recs.values()]),
        "drift": dist([r["_drift"] for r in recs.values()]),
        "seam": dist([r["_seam"] for r in recs.values()]),
        "gate": None if gate is None else {
            k: gate["summary"][k] for k in
            ("gate_median", "gate_p90", "gate_max", "gate_le_055", "wrap_max")},
        "pairs": dist(pairs),
        "flags": {
            "tint_gt15": sum(1 for r in recs.values() if r["_tint"] > 1.5),
            "flicker_gt10": sum(1 for r in recs.values() if r["_flicker"] > 1.0),
            "drift_gt15": sum(1 for r in recs.values() if r["_drift"] > 1.5),
            "seam_gt10": sum(1 for r in recs.values() if r["_seam"] > 1.0),
            "pair_gt10": int((pairs > 1.0).sum()),
        },
    }


def main():
    data = {}
    recsets = {}
    for name in AUD:
        idx, recs = load_idx(name)
        recsets[name] = recs
        pairs = load_pairs(name)
        gate_path = os.path.join(ROOT, "out", "exp", "_work", "colourfix3", f"gate_{name}.json")
        gate = load_gate(gate_path) if os.path.exists(gate_path) else None
        data[name] = summarize(name, recs, pairs, gate)
        data[name]["pair_total"] = len(pairs)

    common = sorted(set(recsets["colourfix2"]) & set(recsets["colourfix3"]))
    regress = {}
    for key in ("_tint", "_flicker", "_drift", "_seam"):
        worse = []
        for cid in common:
            d = recsets["colourfix3"][cid][key] - recsets["colourfix2"][cid][key]
            worse.append((d, cid))
        worse.sort(reverse=True)
        regress[key] = {
            "max_delta": round(float(worse[0][0]), 4),
            "max_clip": worse[0][1],
            "gt_0.1": [c for d, c in worse if d > 0.1][:20],
            "count_gt_0.1": sum(1 for d, _ in worse if d > 0.1),
        }

    g2 = load_gate(os.path.join(ROOT, "out", "exp", "_work", "colourfix3", "gate_colourfix2.json"))
    g3 = load_gate(os.path.join(ROOT, "out", "exp", "_work", "colourfix3", "gate_colourfix3.json"))
    gate_reg = []
    for cid in sorted(set(g2["clips"]) & set(g3["clips"])):
        gate_reg.append((g3["clips"][cid]["gate"] - g2["clips"][cid]["gate"], cid))
    gate_reg.sort(reverse=True)
    data["gate_regression"] = {
        "max_delta": round(float(gate_reg[0][0]), 4),
        "max_clip": gate_reg[0][1],
        "count_gt_0.1": sum(1 for d, _ in gate_reg if d > 0.1),
        "gt_0.1": [c for d, c in gate_reg if d > 0.1],
    }
    data["regression_vs_colourfix2"] = regress
    data["common_clips"] = len(common)
    out = os.path.join(ROOT, "out", "exp", "_work", "colourfix3", "compare.json")
    C3.save_json(out, data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
