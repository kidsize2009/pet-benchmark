"""5-fold cross-validation threshold calibration for check_takes.py (B2).

Thresholds are chosen on 4 folds, evaluated on the held-out fold; reported
numbers are pooled out-of-fold (not the same takes used to choose thresholds).
Final deployment thresholds are then fitted on all rated takes with the same
rule. Reads build/stage0_part2/check_calib/all_metrics.json.
"""
import copy
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import check_takes as CT  # noqa: E402

METRICS = os.path.join(ROOT, "build", "stage0_part2", "check_calib", "all_metrics.json")
OUT = os.path.join(ROOT, "build", "stage0_part2", "check_calib", "cv_report.json")
CHECKS = ["framing", "ends", "snaps", "size", "night", "character", "extras"]
# accepted-FP budget per check during threshold selection on training folds
BUDGET = {"framing": 0.10, "ends": 0.02, "snaps": 0.10, "size": 0.05,
          "night": 0.0, "character": 0.0, "extras": 0.06}
GRID = [round(0.60 + 0.05 * i, 2) for i in range(25)]  # 0.60 .. 1.80


def scores(m, sim):
    f = m["framing"]; t = CT.DEFAULT_THRESHOLDS["framing"]
    framing = max(
        f["room_mae_after"] / t["mae"], f["shift_err_px"] / t["shift"],
        f["scale_err_pct"] / t["scale_pct"], f["room_move"] / t["room_move"])
    e = m["ends"]; te = CT.DEFAULT_THRESHOLDS["ends"]
    ep = []
    if "start_mae" in e:
        ep.append(e["start_mae"] / te["start_soft"])
    if "end_mae" in e:
        ep.append(e["end_mae"] / te["end_soft"])
    if "seam_mae" in e:
        ep.append(e["seam_mae"] / te["seam_soft"])
    ends = max(ep) if ep else 0.0
    s = m["snaps"]; ts = CT.DEFAULT_THRESHOLDS["snaps"]
    maxdiff = max(s["diffs"]) if s["diffs"] else 0.0
    sp = [s["tail_share"] / ts["tail_share"], s["tail_ratio"] / ts["tail_ratio"]]
    if s["jerk_count"] > 0:
        sp.append(s["jerk_max_ratio"] / ts["jerk_ratio"])
        sp.append(s["jerk_max_abs"] / ts["jerk_abs"])
    if s["motion_total"] > ts["motion_min"]:
        sp.append(maxdiff / ts["maxdiff"])
    snaps = max(sp)
    z = m["size"]; tz = CT.DEFAULT_THRESHOLDS["size"]
    zp = []
    if z.get("size_ratio_pct") is not None:
        zp.append(abs(z["size_ratio_pct"]) / tz["head_soft_pct"])
    gb = max([v for v in (z.get("head_growth_pct"), z.get("area_growth_pct"))
              if v is not None] or [0.0])
    zp.append(gb / tz["growth_soft_pct"])
    size = max(zp)
    n = m["night"]
    night = (n["luma_delta"] / 14.0) if n.get("luma_delta") is not None else 0.0
    if sim is None:
        character = 0.0
    else:
        character = (1.0 - sim) / 0.30
    x = m["extras"]; tx = CT.DEFAULT_THRESHOLDS["extras"]
    extras = max(x.get("object_area", 0) / tx["object_area_soft"],
                 x.get("object_change", 0) / tx["object_change_soft"],
                 2.0 if x.get("breath_hint") else 0.0,
                 2.0 if x.get("tag_text_hint") else 0.0)
    return {"framing": framing, "ends": ends, "snaps": snaps, "size": size,
            "night": night, "character": character, "extras": extras}


def choose(score_rows, labels, check, budget):
    neg = sum(1 for y in labels if not y)
    best = None
    for thr in GRID:
        preds = [s[check] >= thr for s in score_rows]
        tp = sum(1 for p, y in zip(preds, labels) if p and y)
        fp = sum(1 for p, y in zip(preds, labels) if p and not y)
        if fp / max(neg, 1) <= budget:
            # among thresholds with the same train recall prefer the one closest
            # to the nominal (measured) threshold 1.0, then fewer false flags
            key = (tp, -abs(thr - 1.0), -fp, thr)
            if best is None or key > best[0]:
                best = (key, thr)
    return best[1] if best else max(GRID)


def refs_sim(rows, ref_rows, self_exclude=True):
    ref = {r["job"]["take"]: r["metrics"]["character"]["embedding"]
           for r in ref_rows if r["metrics"]["character"].get("embedding")}
    out = []
    for r in rows:
        emb = r["metrics"]["character"].get("embedding")
        ex = r["job"]["take"] if (self_exclude and r["job"]["label"] == "accepted") else None
        s = CT.similarity_to_ref(emb, ref, exclude=ex)
        out.append(s["mean"] if s else None)
    return out


def main():
    data = json.load(open(METRICS, encoding="utf8"))
    data = [r for r in data if r["metrics"]]
    random.seed(20261225)
    # stratified 5-fold assignment by take name hash-ish deterministic
    folds = {0: [], 1: [], 2: [], 3: [], 4: []}
    for label in ("accepted", "rejected"):
        rows = [r for r in data if r["job"]["label"] == label]
        rows.sort(key=lambda r: r["job"]["take"])
        random.shuffle(rows)
        for i, r in enumerate(rows):
            folds[i % 5].append(r)
    oof = []
    fold_thresholds = []
    for k in range(5):
        test = folds[k]
        train = [r for j in range(5) if j != k for r in folds[j]]
        sims = {}
        train_sims = refs_sim(train, train, self_exclude=True)
        test_sims = refs_sim(test, train, self_exclude=False)
        for r, s in zip(train, train_sims):
            sims[id(r)] = s
        for r, s in zip(test, test_sims):
            sims[id(r)] = s
        tr_scores = [scores(r["metrics"], sims[id(r)]) for r in train]
        tr_labels = [r["job"]["label"] == "rejected" for r in train]
        chosen = {c: choose(tr_scores, tr_labels, c, BUDGET[c]) for c in CHECKS}
        fold_thresholds.append(chosen)
        for r in test:
            sc = scores(r["metrics"], sims[id(r)])
            flags = {c: sc[c] >= chosen[c] for c in CHECKS}
            color = "red" if False else ("yellow" if any(flags.values()) else "green")
            oof.append({"take": r["job"]["take"], "true": r["job"]["label"],
                        "fold": k, "flags": flags, "color": color,
                        "scores": sc, "sim": sims[id(r)]})
    # pooled metrics per check and overall
    acc = [x for x in oof if x["true"] == "accepted"]
    rej = [x for x in oof if x["true"] == "rejected"]
    per_check = {}
    for c in CHECKS:
        per_check[c] = {
            "rejected_found": sum(1 for x in rej if x["flags"][c]),
            "rejected_total": len(rej),
            "accepted_flagged": sum(1 for x in acc if x["flags"][c]),
            "accepted_total": len(acc),
            "accepted_flagged_pct": round(100 * sum(1 for x in acc if x["flags"][c]) / max(1, len(acc)), 1),
        }
    overall = {
        "rejected_flagged": sum(1 for x in rej if x["color"] != "green"),
        "rejected_total": len(rej),
        "rejected_pct": round(100 * sum(1 for x in rej if x["color"] != "green") / max(1, len(rej)), 1),
        "accepted_flagged": sum(1 for x in acc if x["color"] != "green"),
        "accepted_total": len(acc),
        "accepted_flagged_pct": round(100 * sum(1 for x in acc if x["color"] != "green") / max(1, len(acc)), 1),
    }
    # full-data selection with same rule (deployment thresholds)
    all_sims = refs_sim(data, data, self_exclude=True)
    all_scores = [scores(r["metrics"], s) for r, s in zip(data, all_sims)]
    all_labels = [r["job"]["label"] == "rejected" for r in data]
    final = {c: choose(all_scores, all_labels, c, BUDGET[c]) for c in CHECKS}
    out = {"method": "5-fold stratified CV, thresholds chosen on 4 folds and evaluated on the held-out fold; pooled out-of-fold numbers",
           "budget_per_check": BUDGET, "grid": [min(GRID), max(GRID)],
           "fold_thresholds": fold_thresholds, "oof": per_check, "overall": overall,
           "final_threshold_factors": final,
           "final_details": {"accepted": len(acc), "rejected": len(rej),
                             "oof_accepted_flagged": [x["take"] for x in acc if x["color"] != "green"],
                             "oof_rejected_missed": [x["take"] for x in rej if x["color"] == "green"]}}
    json.dump(out, open(OUT, "w", encoding="utf8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("budget_per_check", "oof", "overall",
                                          "final_threshold_factors")}, ensure_ascii=False, indent=2))
    print("OOF accepted flagged:", len([x for x in acc if x["color"] != "green"]))
    print("OOF rejected missed:", [x["take"] for x in rej if x["color"] == "green"])


if __name__ == "__main__":
    main()
