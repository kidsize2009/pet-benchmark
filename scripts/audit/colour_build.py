#!/usr/bin/env python
"""Assemble the colour audit: CSV/JSON/HTML/report from the per-clip partials."""
import csv
import glob
import html
import json
import os
import re
import statistics

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PACK = os.environ.get("AUDIT_PACK") or r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
OUT = os.environ.get("AUDIT_OUT") or os.path.join(ROOT, "out", "audit", "colour")
PARTIAL = os.path.join(OUT, "partial")
END = os.path.join(OUT, "endpoints")
REPORT = os.environ.get("AUDIT_REPORT") or r"C:\MyProjects\_reports\pet-benchmark-colour-audit.md"
W, H = 720, 1280
ZONE_ORDER = ["wall_left", "wall_right", "window", "door", "armchair_plaid", "cushion_ring", "rug", "floor"]
THRESH = {"tint": 1.5, "drift": 1.5, "flicker": 1.0, "seam": 1.0, "pair": 1.0}


def sid_of(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_records():
    recs = []
    for path in glob.glob(os.path.join(PARTIAL, "*.json")):
        if os.path.basename(path).startswith("PROF"):
            continue
        recs.append(json.load(open(path, encoding="utf8")))
    recs.sort(key=lambda r: r["display_id"])
    return recs


def hue_word(v):
    r, g, b = v
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    mx = max(abs(r), abs(g), abs(b))
    if b < min(r, g) - 0.5:
        return "warmer"
    if b > max(r, g) + 0.5:
        return "cooler/bluer"
    if g > max(r, b) + 0.5:
        return "greener"
    if g < min(r, b) - 0.5:
        return "less green"
    if abs(luma) > 0.7 * mx:
        return "darker" if luma < 0 else "brighter"
    return "colour-shifted"


def describe(rec):
    zone = rec.get("worst_zone")
    z = rec["zones"].get(zone, {})
    metric = rec.get("worst_metric")
    name = zone.replace("_", " ") if zone else "clip"
    if metric == "tint" and z.get("tint_vec"):
        return f"{name} {hue_word(z['tint_vec'])} by {z['tint']:.1f} vs {rec['phase']} plate"
    if metric == "drift":
        zi = ZONE_ORDER.index(zone)
        s = np.asarray(rec["series"])[:, zi, :4]
        k = max(1, len(s) // 10)
        luma = s[:, 3]
        lr = float(luma.max() - luma.min())
        if lr >= 0.5:
            lo = int(luma.argmin())
            mid = lo if abs(luma[0] - luma[-1]) < 0.35 * lr else None
            if mid is not None and 0 < mid < len(s) - 1:
                return f"{name} dips darker by {lr:.1f} mid-clip"
            word = "darker" if luma[-k:].mean() < luma[:k].mean() else "brighter"
            return f"{name} drifts {word} by {lr:.1f} across the clip"
        ch = int(np.argmax(s[:, :3].max(axis=0) - s[:, :3].min(axis=0)))
        rng = float(s[:, ch].max() - s[:, ch].min())
        cname = ("red", "green", "blue")[ch]
        return f"{name} drifts in {cname} by {rng:.1f} across the clip"
    if metric == "seam":
        if (z.get("seam_last") or 0) >= (z.get("seam_first") or 0):
            where = "last"
        else:
            where = "first"
        vec = None
        # Canon means are stored per endpoint; use the residual to the clip endpoint.
        return f"{where} frame vs pose canon off by {z.get('seam', 0):.1f} in {name}"
    if rec["flags"]["flicker"]:
        fz = max((v for v in rec["zones"].values() if v.get("valid")), key=lambda v: v["flicker"])
        return f"{name} flickers (p95 {fz['flicker']:.1f})"
    return f"{name} colour-shifted"


def phase_baselines(recs):
    out = {}
    for phase in ("day", "morning", "evening", "night"):
        rows = [r for r in recs if r["phase"] == phase]
        po = {}
        for z in ZONE_ORDER:
            vals = [r["zones"][z] for r in rows if r["zones"][z]["valid"]]
            if not vals:
                continue
            po[z] = {
                "tint_median": round(float(np.median([v["tint"] for v in vals])), 3),
                "drift_median": round(float(np.median([v["drift"] for v in vals])), 3),
                "flicker_median": round(float(np.median([v["flicker"] for v in vals])), 3),
                "seam_median": round(float(np.median([v["seam"] for v in vals])), 3),
            }
        out[phase] = po
    return out


def load_endpoint(sid, which, cache):
    key = (sid, which)
    if key not in cache:
        frame = np.fromfile(os.path.join(END, sid + "_" + which + ".bin"), np.uint8).reshape(H, W, 3)
        mask = np.asarray(Image.open(os.path.join(END, sid + "_" + which + "_mask.png")).convert("L")) > 127
        cache[key] = (frame, mask)
    return cache[key]


def build_pairs(recs):
    by_file = {r["file"]: r for r in recs}
    zones = {}
    areas = {}
    for z in ZONE_ORDER:
        m = np.asarray(Image.open(os.path.join(OUT, f"zone_{z}.png")).convert("L")) > 127
        zones[z] = m
        areas[z] = int(m.sum())
    manifest = json.load(open(os.path.join(PACK, "manifest.json"), encoding="utf8"))
    pairs = []
    for phase in ("day", "morning", "evening", "bedtime", "night"):
        group = [c for c in manifest["clips"] if c["phase"] == phase]
        print(f"  pairs phase {phase}: {len(group)} entries", flush=True)
        cache = {}
        for a in group:
            for b in group:
                if a["poseEnd"] != b["poseStart"] or a["file"] == b["file"]:
                    continue
                ra = by_file.get(a["file"])
                rb = by_file.get(b["file"])
                if not ra or not rb:
                    continue
                sa = sid_of(ra["display_id"])
                sb = sid_of(rb["display_id"])
                fa, ma = load_endpoint(sa, "last", cache)
                fb, mb = load_endpoint(sb, "first", cache)
                blocked = ma | mb
                best = {"step": -1.0}
                for z in ZONE_ORDER:
                    common = zones[z] & ~blocked
                    cnt = int(common.sum())
                    if cnt < max(2000, 0.08 * areas[z]):
                        continue
                    va = fa[common].mean(axis=0)
                    vb = fb[common].mean(axis=0)
                    d = vb - va
                    step = float(np.abs(d).max())
                    if step > best["step"]:
                        best = {
                            "step": step,
                            "zone": z,
                            "dr": float(d[0]),
                            "dg": float(d[1]),
                            "db": float(d[2]),
                            "dl": float(0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2]),
                            "pixels": cnt,
                        }
                if best["step"] < 0:
                    continue
                pairs.append({
                    "phase": phase,
                    "a_id": a["id"],
                    "a_file": a["file"],
                    "b_id": b["id"],
                    "b_file": b["file"],
                    "pose": a["poseEnd"],
                    "step": round(best["step"], 4),
                    "zone": best["zone"],
                    "dr": round(best["dr"], 3),
                    "dg": round(best["dg"], 3),
                    "db": round(best["db"], 3),
                    "dl": round(best["dl"], 3),
                    "pixels": best["pixels"],
                })
    pairs.sort(key=lambda p: -p["step"])
    return pairs


def sparkline(rec, zone):
    zi = ZONE_ORDER.index(zone)
    z = rec["zones"][zone]
    if not z["valid"]:
        return '<div class="spark bad">occluded</div>'
    s = np.asarray(rec["series"])[:, zi, :4]
    ref = z["ref"]
    vals = np.vstack([s[:, :3], np.asarray(ref, np.float32)[None, :]])
    lo = float(vals.min()) - 0.5
    hi = float(vals.max()) + 0.5
    span = max(hi - lo, 0.5)
    n = len(s)

    def poly(col):
        pts = []
        for i, v in enumerate(s[:, col]):
            x = 3 + (i / max(1, n - 1)) * 124
            y = 37 - ((float(v) - lo) / span) * 31
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    refs = []
    for c, color in enumerate(("#e5484d", "#30a46c", "#0091ff")):
        y = 37 - ((float(ref[c]) - lo) / span) * 31
        refs.append(f'<line x1="3" x2="127" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width=".6" opacity=".35"/>')
    lines = []
    for c, color in enumerate(("#e5484d", "#30a46c", "#0091ff")):
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.2" points="{poly(c)}"/>')
    lpts = []
    for i, v in enumerate(s[:, 3]):
        x = 3 + (i / max(1, n - 1)) * 124
        y = 37 - ((float(v) - lo) / span) * 31
        lpts.append(f"{x:.1f},{y:.1f}")
    return (
        f'<div class="spark"><svg viewBox="0 0 130 40" preserveAspectRatio="none">'
        + "".join(refs) + f'<polyline fill="none" stroke="#6b7280" stroke-width=".8" stroke-dasharray="2 2" points="{" ".join(lpts)}"/>'
        + "".join(lines) + "</svg></div>"
    )


def flag_badges(rec):
    b = []
    for key, label in (("tint", "tint"), ("drift", "drift"), ("flicker", "flicker"), ("seam", "seam")):
        if rec["flags"][key]:
            b.append(f'<span class="badge {key}">{label}</span>')
    if rec["flags"]["colour_tag"]:
        b.append('<span class="badge tag">tag</span>')
    return "".join(b)


def write_html(recs, pairs, baselines):
    recs_sorted = sorted(recs, key=lambda r: -r["score"])
    rows = []
    for rank, r in enumerate(recs_sorted, 1):
        sid = sid_of(r["display_id"])
        z = r["zones"].get(r["worst_zone"], {})
        phase = r["phase"]
        orphan = "" if r["in_manifest"] else ' <span class="badge orphan">not in manifest</span>'
        charts = []
        for zone in ZONE_ORDER:
            zz = r["zones"][zone]
            if zz["valid"]:
                meta = f'tint {zz["tint"]:.1f} · drift {zz["drift"]:.1f} · seam {zz["seam"]:.1f}'
            else:
                meta = "occluded"
            charts.append(
                f'<div class="zc"><div class="zl">{zone.replace("_", " ")}</div>'
                f'{sparkline(r, zone)}<div class="zm">{meta}</div></div>'
            )
        score_cls = "s10" if r["score"] >= 10 else "s7" if r["score"] >= 7 else "s5" if r["score"] >= 5 else ""
        rows.append(
            f'<tr id="c{rank}">'
            f'<td class="rank">{rank}</td>'
            f'<td class="clip"><b>{html.escape(r["display_id"])}</b>{orphan}<br>'
            f'<span class="muted">{phase} · {html.escape(str(r["poseStart"]))} → {html.escape(str(r["poseEnd"]))} · {r["frames"]}f</span><br>'
            f'<span class="muted">{html.escape(r["file"])}</span></td>'
            f'<td class="score {score_cls}">{r["score"]:.2f}<br><span class="muted">{r["worst_metric"] or "-"} · {r["worst_zone"] or "-"}</span><br>{flag_badges(r)}</td>'
            f'<td class="desc">{html.escape(describe(r))}<br><span class="muted">worst frame {r["worst_frame"]} · dog px {r["dog_px_mean"]:.0f}</span></td>'
            f'<td class="thumbs">'
            f'<figure><img loading="lazy" src="thumbs/{sid}_ref.jpg" width="90" height="160"><figcaption>reference</figcaption></figure>'
            f'<figure><img loading="lazy" src="thumbs/{sid}_worst.jpg" width="90" height="160"><figcaption>worst</figcaption></figure>'
            f'<figure><img loading="lazy" src="thumbs/{sid}_diff.jpg" width="90" height="160"><figcaption>diff ×8</figcaption></figure>'
            f'</td>'
            f'<td class="charts"><div class="zgrid">{"".join(charts)}</div></td>'
            f'</tr>'
        )
    pair_rows = []
    for i, p in enumerate(pairs[:30], 1):
        pair_rows.append(
            f'<tr><td>{i}</td><td>{html.escape(p["phase"])}</td><td>{html.escape(p["a_id"])}</td>'
            f'<td>{html.escape(p["b_id"])}</td><td>{html.escape(p["pose"])}</td>'
            f'<td>{html.escape(p["zone"])}</td><td class="score">{p["step"]:.2f}</td>'
            f'<td>{p["dr"]:+.2f} / {p["dg"]:+.2f} / {p["db"]:+.2f} (L {p["dl"]:+.2f})</td>'
            f'<td>{p["pixels"]}</td></tr>'
        )
    counts = {
        "tint": sum(1 for r in recs if r["flags"]["tint"]),
        "drift": sum(1 for r in recs if r["flags"]["drift"]),
        "flicker": sum(1 for r in recs if r["flags"]["flicker"]),
        "seam": sum(1 for r in recs if r["flags"]["seam"]),
        "tag": sum(1 for r in recs if r["flags"]["colour_tag"]),
        "pair": sum(1 for p in pairs if p["step"] > THRESH["pair"]),
    }
    baseline_rows = []
    for phase, po in baselines.items():
        for zone, v in po.items():
            baseline_rows.append(
                f'<tr><td>{phase}</td><td>{zone}</td><td>{v["tint_median"]:.2f}</td>'
                f'<td>{v["drift_median"]:.2f}</td><td>{v["seam_median"]:.2f}</td><td>{v["flicker_median"]:.2f}</td></tr>'
            )
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Mikki pack colour audit</title>
<style>
:root {{ color-scheme: dark; }}
body {{ font: 13px/1.35 Segoe UI, Arial, sans-serif; background:#121417; color:#e6e8eb; margin:0; padding:18px; }}
h1 {{ font-size:20px; margin:0 0 6px; }} h2 {{ font-size:16px; margin:26px 0 8px; }}
a {{ color:#7cc4ff; }}
.muted {{ color:#9aa4af; font-size:11px; }}
.summary {{ display:flex; gap:10px; flex-wrap:wrap; margin:10px 0 14px; }}
.card {{ background:#1b1f24; border:1px solid #2a3038; border-radius:8px; padding:10px 14px; min-width:120px; }}
.card b {{ font-size:20px; display:block; }}
table {{ border-collapse:collapse; width:100%; }}
th, td {{ border-bottom:1px solid #262b32; padding:7px 8px; vertical-align:top; }}
th {{ position:sticky; top:0; background:#171b20; z-index:2; text-align:left; font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:#9aa4af; }}
tr:hover td {{ background:#171b20; }}
.rank {{ color:#6b7280; width:36px; }}
.clip {{ min-width:190px; }}
.score {{ font-size:18px; font-weight:600; white-space:nowrap; }}
.s10 {{ color:#ff6369; }} .s7 {{ color:#ffb224; }} .s5 {{ color:#f5d90a; }}
.badge {{ display:inline-block; font-size:10px; padding:1px 5px; border-radius:4px; margin:1px 2px 1px 0; background:#2a3038; color:#c9d1d9; }}
.badge.tint {{ background:#4a1d20; color:#ffb4b8; }} .badge.drift {{ background:#4a3414; color:#ffd18a; }}
.badge.seam {{ background:#2f2450; color:#cfc0ff; }} .badge.flicker {{ background:#123a4a; color:#9de3ff; }}
.badge.tag {{ background:#3a3a3a; color:#ddd; }} .badge.orphan {{ background:#3a2a12; color:#ffcf8a; }}
.thumbs {{ white-space:nowrap; }} .thumbs figure {{ display:inline-block; margin:0 4px 0 0; text-align:center; }}
.thumbs img {{ border-radius:4px; border:1px solid #2a3038; }}
.thumbs figcaption {{ font-size:10px; color:#9aa4af; }}
.charts {{ min-width:560px; }}
.zgrid {{ display:grid; grid-template-columns:repeat(4, 132px); gap:4px; }}
.zc {{ background:#171b20; border:1px solid #232830; border-radius:4px; padding:2px 3px; }}
.zl {{ font-size:10px; color:#9aa4af; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.spark svg {{ width:130px; height:40px; display:block; }}
.spark.bad {{ height:40px; color:#6b7280; font-size:10px; padding-top:14px; }}
.zm {{ font-size:9px; color:#7d8791; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.pairs td {{ font-size:11px; }}
details {{ margin-top:26px; }}
summary {{ cursor:pointer; color:#9aa4af; }}
</style></head><body>
<h1>Mikki pack colour audit</h1>
<div class="muted">250 clip files, full duration, 720×1280, decoded as the phone would: limited/tv range, BT.709, full-range RGB. Dog excluded per frame (plate residual + motion + shadow, dilated) and unioned over the clip. Zones defined once; see <a href="zones_overlay.png">zones_overlay.png</a>.
Score = max over zones of tint, drift, seam (out of 255). Timestamps are source frame indices.</div>
<div class="summary">
<div class="card"><b>{counts['tint']}</b>tint &gt; {THRESH['tint']}</div>
<div class="card"><b>{counts['drift']}</b>drift &gt; {THRESH['drift']}</div>
<div class="card"><b>{counts['flicker']}</b>flicker p95 &gt; {THRESH['flicker']}</div>
<div class="card"><b>{counts['seam']}</b>seam &gt; {THRESH['seam']}</div>
<div class="card"><b>{counts['tag']}</b>bad/missing tags</div>
<div class="card"><b>{counts['pair']}</b>pairs &gt; {THRESH['pair']} ({len(pairs)} total)</div>
</div>
<div class="muted">All clips exceed the tint and seam thresholds against their phase PNG. A BT.601 decode of the same walls is ~1–2 levels from the plate, so the pack appears to carry BT.601 coefficients under BT.709 tags; the phone path measured here is BT.709. See the report for the matrix diagnostic.</div>
<h2>Clips ({len(recs_sorted)}) — worst first</h2>
<table><thead><tr><th>#</th><th>clip</th><th>score / flags</th><th>problem</th><th>reference / worst / diff ×8</th><th>zone time series (R,G,B, luma dashed; plate line faint)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>30 worst clip→clip transitions</h2>
<table class="pairs"><thead><tr><th>#</th><th>phase</th><th>A (end)</th><th>B (start)</th><th>pose</th><th>worst zone</th><th>step</th><th>B−A ΔRGB (ΔL)</th><th>common px</th></tr></thead>
<tbody>{''.join(pair_rows)}</tbody></table>
<h2>Phase / zone baseline (median of valid clips)</h2>
<table><thead><tr><th>phase</th><th>zone</th><th>tint</th><th>drift</th><th>seam</th><th>flicker</th></tr></thead><tbody>{''.join(baseline_rows)}</tbody></table>
<details><summary>Files</summary>
<p><a href="clips.csv">clips.csv</a> · <a href="pairs.csv">pairs.csv</a> · <a href="index.json">index.json</a> · <a href="series.json">series.json</a> · <a href="zones.json">zones.json</a></p>
</details>
</body></html>"""
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf8") as fh:
        fh.write(doc)


def main():
    print("load_records", flush=True)
    recs = load_records()
    print(f"loaded {len(recs)} records", flush=True)
    zones = json.load(open(os.path.join(OUT, "zones.json"), encoding="utf8"))
    print("baselines", flush=True)
    baselines = phase_baselines(recs)
    print("pairs", flush=True)
    pairs = build_pairs(recs)
    print(f"pairs {len(pairs)}", flush=True)
    pair_counts = sum(1 for p in pairs if p["step"] > THRESH["pair"])

    # series.json
    series = {r["display_id"]: r.get("series", []) for r in recs}
    with open(os.path.join(OUT, "series.json"), "w", encoding="utf8") as fh:
        json.dump(series, fh, separators=(",", ":"))

    # clips.csv
    with open(os.path.join(OUT, "clips.csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        head = ["clip", "file", "phase", "in_manifest", "score", "worst_metric", "worst_zone",
                "worst_frame", "tint", "drift", "flicker", "seam", "flags", "tag_flags"]
        for z in ZONE_ORDER:
            head += [f"{z}_valid", f"{z}_pixels", f"{z}_tint", f"{z}_drift", f"{z}_flicker", f"{z}_seam"]
        w.writerow(head)
        for r in sorted(recs, key=lambda x: -x["score"]):
            row = [r["display_id"], r["file"], r["phase"], r["in_manifest"], r["score"],
                   r["worst_metric"], r["worst_zone"], r["worst_frame"],
                   max((z["tint"] for z in r["zones"].values() if z["valid"]), default=""),
                   max((z["drift"] for z in r["zones"].values() if z["valid"]), default=""),
                   max((z["flicker"] for z in r["zones"].values() if z["valid"]), default=""),
                   max((z["seam"] for z in r["zones"].values() if z["valid"]), default=""),
                   ";".join(k for k, v in r["flags"].items() if v and k != "colour_tag"),
                   ";".join(r["colour_tag_flags"])]
            for z in ZONE_ORDER:
                zz = r["zones"][z]
                row += [zz["valid"], zz.get("pixels", 0), zz.get("tint", ""), zz.get("drift", ""), zz.get("flicker", ""), zz.get("seam", "")]
            w.writerow(row)

    # pairs.csv
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "phase", "a_id", "a_file", "b_id", "b_file", "pose", "worst_zone",
                    "step", "dr", "dg", "db", "dluma", "common_pixels"])
        for i, p in enumerate(pairs, 1):
            w.writerow([i, p["phase"], p["a_id"], p["a_file"], p["b_id"], p["b_file"], p["pose"],
                        p["zone"], p["step"], p["dr"], p["dg"], p["db"], p["dl"], p["pixels"]])

    # summary JSON
    counts = {}
    for key in ("tint", "drift", "flicker", "seam", "colour_tag"):
        counts[key] = sum(1 for r in recs if r["flags"][key])
    counts["pair_step"] = pair_counts
    index = {
        "pack": PACK,
        "method": "tv/BT.709 decode; phase plate reference; pose canon seam; per-frame dog mask union",
        "thresholds": THRESH,
        "counts": counts,
        "clips": len(recs),
        "frames": sum(r["frames"] for r in recs),
        "phases": {p: sum(1 for r in recs if r["phase"] == p) for p in ("day", "morning", "evening", "night")},
        "in_manifest": sum(1 for r in recs if r["in_manifest"]),
        "orphans": sum(1 for r in recs if not r["in_manifest"]),
        "zones": zones["zones"],
        "phase_baselines": baselines,
        "clips_data": [{k: v for k, v in r.items() if k != "series"} for r in sorted(recs, key=lambda x: -x["score"])],
        "pairs_total": len(pairs),
        "pairs": pairs[:30],
        "files": {"clips_csv": "clips.csv", "pairs_csv": "pairs.csv", "series_json": "series.json",
                  "html": "index.html", "overlay": "zones_overlay.png"},
    }
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf8") as fh:
        json.dump(index, fh, indent=2)
    with open(os.path.join(OUT, "pairs_top30.json"), "w", encoding="utf8") as fh:
        json.dump(pairs[:30], fh, indent=2)

    write_html(recs, pairs, baselines)
    print(json.dumps({"clips": len(recs), "pairs": len(pairs), "pair_gt1": pair_counts,
                      "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
