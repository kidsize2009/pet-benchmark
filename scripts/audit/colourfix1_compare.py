#!/usr/bin/env python
"""Compare the shipped colour audit with the colourfix1 audit.

Writes out/audit/colourfix1/compare.json, a review page with before/after
side-by-side crops for the ten worst former pairs and the empty-room
plate -> video start moment, and prints the summary tables.
"""
import csv
import html
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BEFORE = os.path.join(ROOT, "out", "audit", "colour")
AFTER = os.path.join(ROOT, "out", "audit", "colourfix1")
REVIEW = os.path.join(AFTER, "review")
W, H = 720, 1280
ZONE_ORDER = ["wall_left", "wall_right", "window", "door", "armchair_plaid", "cushion_ring", "rug", "floor"]
PHASES = ["day", "morning", "evening", "night"]
CROP = (55, 735, 610, 1015)  # armchair + plaid zone bbox


def load_json(path):
    with open(path, encoding="utf8") as fh:
        return json.load(fh)


def clip_max_tint(rec):
    vals = [z["tint"] for z in rec["zones"].values() if z.get("valid") and z.get("tint") is not None]
    return max(vals) if vals else None


def clip_max_flicker(rec):
    vals = [(z, zz["flicker"]) for z, zz in rec["zones"].items() if zz.get("valid") and zz.get("flicker") is not None]
    return max(vals, key=lambda kv: kv[1]) if vals else (None, None)


def sid_of(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_pairs(path):
    rows = []
    with open(path, encoding="utf8", newline="") as fh:
        for row in csv.DictReader(fh):
            row["step"] = float(row["step"])
            rows.append(row)
    return rows


def endpoint(side, which, sid):
    p = os.path.join(side, "endpoints", sid + "_" + which + ".bin")
    m = os.path.join(side, "endpoints", sid + "_" + which + "_mask.png")
    if not os.path.exists(p):
        return None
    frame = np.fromfile(p, np.uint8).reshape(H, W, 3)
    mask = None
    if os.path.exists(m):
        mask = np.asarray(Image.open(m).convert("L")) > 127
    return frame, mask


def crop_img(frame, box, size=(276, 140)):
    x0, y0, x1, y1 = box
    return Image.fromarray(frame[y0:y1, x0:x1]).resize(size, Image.LANCZOS)


def text_panel(w, h, lines, bg=(20, 22, 26)):
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("segoeui.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    y = 4
    for line in lines:
        d.text((4, y), line, fill=(230, 232, 235), font=font)
        y += 16
    return img


def build_review(before, after, pairs_before, pairs_after, file_to_sid):
    os.makedirs(REVIEW, exist_ok=True)
    top = pairs_before[:10]
    cards = []
    for i, p in enumerate(top, 1):
        a_sid = file_to_sid.get(p["a_file"])
        b_sid = file_to_sid.get(p["b_file"])
        if not a_sid or not b_sid:
            continue
        before_a = endpoint(BEFORE, "last", a_sid)
        before_b = endpoint(BEFORE, "first", b_sid)
        after_a = endpoint(AFTER, "last", a_sid)
        after_b = endpoint(AFTER, "first", b_sid)
        if not (before_a and before_b and after_a and after_b):
            continue
        ca = crop_img(before_a[0], CROP)
        cb = crop_img(before_b[0], CROP)
        aa = crop_img(after_a[0], CROP)
        ab = crop_img(after_b[0], CROP)
        w, h = ca.size
        gap = 8
        row1 = Image.new("RGB", (w * 2 + gap, h + 34), (16, 18, 21))
        row1.paste(ca, (0, 34))
        row1.paste(cb, (w + gap, 34))
        d = ImageDraw.Draw(row1)
        d.text((4, 4), f"BEFORE  {p['a_id']} -> {p['b_id']}  step {p['step']:.2f}  {p['worst_zone']}", fill=(255, 120, 120))
        row2 = Image.new("RGB", (w * 2 + gap, h + 34), (16, 18, 21))
        row2.paste(aa, (0, 34))
        row2.paste(ab, (w + gap, 34))
        d2 = ImageDraw.Draw(row2)
        after_step = None
        for q in pairs_after:
            if q["a_file"] == p["a_file"] and q["b_file"] == p["b_file"]:
                after_step = q["step"]
                break
        d2.text((4, 4), f"AFTER   {p['a_id']} -> {p['b_id']}  step {after_step if after_step is not None else float('nan'):.2f}", fill=(120, 230, 140))
        card = Image.new("RGB", (w * 2 + gap, (h + 34) * 2 + 6), (10, 11, 13))
        card.paste(row1, (0, 0))
        card.paste(row2, (0, h + 34 + 6))
        name = f"pair_{i:02d}.jpg"
        card.save(os.path.join(REVIEW, name), quality=88)
        cards.append({
            "rank": i, "before": p, "after_step": after_step,
            "a_id": p["a_id"], "b_id": p["b_id"], "img": "review/" + name,
            "dr": float(p["dr"]), "dg": float(p["dg"]), "db": float(p["db"]), "zone": p["worst_zone"],
        })

    # surprise: empty-room plate -> first video frame
    surprise_clip = "MK-R-09"
    sid = file_to_sid.get("clips/" + surprise_clip + ".mp4")
    # use the fixed pack plate (same pixels as the shipped one)
    plate = np.asarray(Image.open(os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2", "bg_day.png")).convert("RGB"))
    b = endpoint(BEFORE, "first", sid)
    a = endpoint(AFTER, "first", sid)
    panels = []
    for frame, label in [(plate, "PNG bg_day (engine plate)"), (b[0] if b else None, "BEFORE video frame 0"), (a[0] if a else None, "AFTER video frame 0")]:
        if frame is None:
            continue
        im = Image.fromarray(frame).resize((216, 384), Image.LANCZOS)
        canv = Image.new("RGB", (216, 384 + 22), (16, 18, 21))
        canv.paste(im, (0, 22))
        ImageDraw.Draw(canv).text((4, 4), label, fill=(230, 232, 235))
        panels.append(canv)
    if panels:
        gap = 8
        strip = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), panels[0].height), (10, 11, 13))
        x = 0
        for p in panels:
            strip.paste(p, (x, 0))
            x += p.width + gap
        strip.save(os.path.join(REVIEW, "surprise.jpg"), quality=88)

    def zone_delta(frame, plate):
        if frame is None:
            return None
        out = {}
        for z in ZONE_ORDER:
            m = np.asarray(Image.open(os.path.join(AFTER, "zone_" + z + ".png")).convert("L")) > 127
            out[z] = [round(float(v), 3) for v in (frame[m].mean(0) - plate[m].mean(0))]
        return out

    surprise = {
        "clip": surprise_clip,
        "before": zone_delta(b[0] if b else None, plate.astype(np.float32)),
        "after": zone_delta(a[0] if a else None, plate.astype(np.float32)),
        "image": "review/surprise.jpg" if panels else None,
    }

    cards_html = "".join(
        f'<div class="card"><h3>#{c["rank"]} {html.escape(c["a_id"])} -&gt; {html.escape(c["b_id"])}</h3>'
        f'<div class="muted">{html.escape(c["zone"])} · before step {c["before"]["step"]:.2f} · '
        f'after step {c["after_step"] if c["after_step"] is not None else float("nan"):.2f} · '
        f'ΔRGB {c["dr"]:+.2f}/{c["dg"]:+.2f}/{c["db"]:+.2f}</div>'
        f'<img src="{c["img"]}" width="560"></div>'
        for c in cards)

    surprise_html = ""
    if surprise["image"]:
        surprise_html = (
            f'<h2>Empty-room surprise: PNG plate vs video frame 0 ({surprise["clip"]})</h2>'
            f'<img src="{surprise["image"]}" width="700">'
            f'<pre>{html.escape(json.dumps({"before": surprise["before"], "after": surprise["after"]}, indent=1))}</pre>'
        )

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>colourfix1 review</title>
<style>body{{font:13px/1.4 Segoe UI,Arial,sans-serif;background:#121417;color:#e6e8eb;margin:0;padding:18px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} h3{{font-size:13px;margin:0 0 4px}}
.muted{{color:#9aa4af;font-size:11px}} .card{{background:#1b1f24;border:1px solid #2a3038;border-radius:8px;padding:10px;margin:10px 0;max-width:620px}}
img{{border-radius:4px;border:1px solid #2a3038}}
</style></head><body>
<h1>colourfix1 review</h1>
<div class="muted">Before = shipped pack decoded honouring its BT.709 tags (which carried BT.601 coefficients). After = colourfix1 pack, all clips true BT.709 with matching coefficients. Crops are the armchair+plaid zone.</div>
{surprise_html}
<h2>Ten worst former clip-to-clip pairs</h2>
{cards_html}
</body></html>"""
    with open(os.path.join(AFTER, "review.html"), "w", encoding="utf8") as fh:
        fh.write(doc)
    return {"pairs": cards, "surprise": surprise, "html": os.path.join(AFTER, "review.html")}


def main():
    before_index = load_json(os.path.join(BEFORE, "index.json"))
    after_index = load_json(os.path.join(AFTER, "index.json"))
    before_clips = {c["file"]: c for c in before_index["clips_data"]}
    after_clips = {c["file"]: c for c in after_index["clips_data"]}
    common = sorted(set(before_clips) & set(after_clips))

    # file -> endpoint sid (display_id)
    file_to_sid = {}
    for side in (BEFORE, AFTER):
        data = load_json(os.path.join(side, "clips_input.json"))
        for c in data["clips"]:
            file_to_sid[c["file"]] = sid_of(c["display_id"])

    tint = {}
    for phase in PHASES:
        b = [clip_max_tint(before_clips[f]) for f in common if before_clips[f]["phase"] == phase]
        a = [clip_max_tint(after_clips[f]) for f in common if after_clips[f]["phase"] == phase]
        b = [v for v in b if v is not None]
        a = [v for v in a if v is not None]
        tint[phase] = {
            "before": round(float(np.median(b)), 3) if b else None,
            "after": round(float(np.median(a)), 3) if a else None,
            "clips": len(a),
        }
    zone_tint = {}
    for phase in PHASES:
        zone_tint[phase] = {}
        for z in ZONE_ORDER:
            b = [before_clips[f]["zones"][z]["tint"] for f in common
                 if before_clips[f]["phase"] == phase and before_clips[f]["zones"][z].get("valid") and before_clips[f]["zones"][z].get("tint") is not None]
            a = [after_clips[f]["zones"][z]["tint"] for f in common
                 if after_clips[f]["phase"] == phase and after_clips[f]["zones"][z].get("valid") and after_clips[f]["zones"][z].get("tint") is not None]
            zone_tint[phase][z] = {
                "before": round(float(np.median(b)), 3) if b else None,
                "after": round(float(np.median(a)), 3) if a else None,
            }

    pairs_before = load_pairs(os.path.join(BEFORE, "pairs.csv"))
    pairs_after = load_pairs(os.path.join(AFTER, "pairs.csv"))
    pairs_after_by_key = {(p["a_file"], p["b_file"]): p for p in pairs_after}
    former_top = pairs_before[:10]
    after_steps = []
    for p in former_top:
        q = pairs_after_by_key.get((p["a_file"], p["b_file"]))
        after_steps.append({"pair": f'{p["a_id"]} -> {p["b_id"]}', "before": p["step"],
                            "after": q["step"] if q else None})
    worst_after = pairs_after[:10]

    flick = {}
    for label, clips in (("before", before_clips), ("after", after_clips)):
        rows = []
        for f in common:
            z, val = clip_max_flicker(clips[f])
            if val is not None and val > 1.0:
                rows.append({"clip": clips[f]["display_id"], "zone": z, "p95": round(float(val), 3)})
        rows.sort(key=lambda r: -r["p95"])
        flick[label] = rows

    review = build_review(BEFORE, AFTER, pairs_before, pairs_after, file_to_sid)
    result = {
        "common_clips": len(common),
        "tint_median_max_over_zones": tint,
        "zone_tint_median": zone_tint,
        "pairs": {
            "before_total": len(pairs_before),
            "after_total": len(pairs_after),
            "before_gt1": sum(1 for p in pairs_before if p["step"] > 1.0),
            "after_gt1": sum(1 for p in pairs_after if p["step"] > 1.0),
            "before_mean": round(float(np.mean([p["step"] for p in pairs_before])), 3),
            "after_mean": round(float(np.mean([p["step"] for p in pairs_after])), 3),
            "before_max": round(float(max(p["step"] for p in pairs_before)), 3),
            "after_max": round(float(max(p["step"] for p in pairs_after)), 3),
            "after_gt1_by_phase": {
                ph: sum(1 for p in pairs_after if p["phase"] == ph and p["step"] > 1.0)
                for ph in PHASES
            },
            "former_top10": after_steps,
            "worst_after": worst_after[:10],
            "worst_before": pairs_before[:10],
        },
        "flicker": flick,
        "review": review,
    }
    with open(os.path.join(AFTER, "compare.json"), "w", encoding="utf8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({
        "common_clips": len(common),
        "tint": tint,
        "pairs": result["pairs"],
        "flicker_before": len(flick["before"]),
        "flicker_after": len(flick["after"]),
        "review": review["html"],
    }, indent=2))


if __name__ == "__main__":
    main()
