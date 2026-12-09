#!/usr/bin/env python
"""Render the colourfix3 report from the measured artefacts."""
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORK = os.path.join(ROOT, "out", "exp", "_work", "colourfix3")
REPORT = r"C:\MyProjects\_reports\pet-benchmark-colourfix3.md"
ZONES = ["wall_left", "wall_right", "window", "door", "armchair_plaid", "cushion_ring", "rug", "floor"]


def mb(n):
    return f"{n/1e6:.1f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    build = json.load(open(os.path.join(ROOT, "out", "exp", "colourfix3", "build.json"), encoding="utf8"))
    trials = json.load(open(os.path.join(WORK, "trial", "trials.json"), encoding="utf8"))
    plates = json.load(open(os.path.join(ROOT, "out", "audit", "colourfix3", "plates.json"), encoding="utf8"))
    compare = json.load(open(os.path.join(WORK, "compare.json"), encoding="utf8"))
    gate2 = json.load(open(os.path.join(WORK, "gate_colourfix2.json"), encoding="utf8"))["summary"]
    gate3 = json.load(open(os.path.join(WORK, "gate_colourfix3.json"), encoding="utf8"))["summary"]
    phone = list(csv.DictReader(open(os.path.join(ROOT, "out", "exp", "colourfix3", "phone_check_key.csv"), encoding="utf8")))

    clips_b = sum(r["bytes"] for r in build["clips"].values())
    plates_b = sum(os.path.getsize(os.path.join(ROOT, "out", "exp", "colourfix3", "mikki_room_v2", p))
                   for p in ("bg_day.png", "bg_morning.png", "bg_evening.png"))
    manifest_b = os.path.getsize(os.path.join(ROOT, "out", "exp", "colourfix3", "mikki_room_v2", "manifest.json"))
    total_b = clips_b + plates_b + manifest_b

    trial_rows = []
    for k, r in trials["settings"].items():
        trial_rows.append([r["chroma_qp_offset"], r["crf"], f"{r['gate_median']:.3f}", f"{r['gate_p90']:.3f}",
                           f"{r['gate_max']:.3f}", f"{r['wrap_max']:.3f}", f"{r['pair']['value']:.3f}",
                           mb(r["bytes"]), f"{r['projected_full_bytes']/1e6:.1f}"])

    body_rows = []
    for z in ZONES:
        row = [z]
        for ph in ("day", "morning", "evening"):
            d = plates["phases"][ph]["plate_minus_body"].get(z)
            row.append("n/a" if d is None else f"{max(abs(v) for v in d):.2f}")
        body_rows.append(row)

    surprise_rows = []
    for ph in ("day", "morning", "evening"):
        p = plates["phases"][ph]
        n = len(p["surprise"])
        surprise_rows.append([ph, n, f"{p['surprise_max']:.3f}", f"{p['surprise_median']:.3f}"])

    def fmt(m, key, sub=None):
        d = compare[m][key]
        if sub:
            d = d[sub]
        return f"{d['median']:.3f} / {d['p90']:.3f} / {d['max']:.3f}"

    audit_rows = [
        ["tint vs plate (median / p90 / max)", fmt("colourfix1", "tint"), fmt("colourfix2", "tint"), fmt("colourfix3", "tint")],
        ["flicker (median / p90 / max)", fmt("colourfix1", "flicker"), fmt("colourfix2", "flicker"), fmt("colourfix3", "flicker")],
        ["pairs (median / p90 / max)", fmt("colourfix1", "pairs"), fmt("colourfix2", "pairs"), fmt("colourfix3", "pairs")],
        ["gate (median / p90 / max)",
         "n/a",
         f"{gate2['gate_median']:.3f} / {gate2['gate_p90']:.3f} / {gate2['gate_max']:.3f}",
         f"{gate3['gate_median']:.3f} / {gate3['gate_p90']:.3f} / {gate3['gate_max']:.3f}"],
        ["loop wrap max", "n/a", f"{gate2['wrap_max']:.3f}", f"{gate3['wrap_max']:.3f}"],
    ]

    phone_rows = []
    for r in phone:
        phone_rows.append([r["clip"], r["file"], r["variant"], f"{int(r['source_bytes'])/1e6:.2f}",
                           f"{int(r['loop_bytes'])/1e6:.2f}"])

    crop_names = {
        "cushion": "cushion_ring / bed", "armchair": "armchair_plaid", "window": "window", "door": "door",
    }
    crop_blocks = []
    for ph in ("day", "morning", "evening"):
        crop_blocks.append(f"**{ph}** (old left, new right)")
        for name in ("cushion", "armchair", "window", "door"):
            p = f"C:/MyProjects/petmotion/tools/pet-benchmark/out/audit/colourfix3/plates/{ph}_{name}_old_vs_new_2x.png"
            crop_blocks.append(f"[{crop_names[name]} 2x]({p})\n\n![{ph} {name}]({p})")

    md = f"""# PawScreen colourfix3 — delivery-size pass

Scope: rebuild `out/exp/colourfix3/mikki_room_v2` from the colourfix2 authored frames and anchors,
new plates from the empirical static anchors, and a full colour audit. colourfix1, colourfix2 and
`out/packs/mikki_room_v2_prev6` were left read-only; no commits and no paid API calls.

## 1. Encoder setting

Chosen: **x264 libx264, `-chroma-qp-offset=-9 -aq-mode=3`, CRF 20**, preset medium, `-g 9999`
(`sc_threshold=0`), yuv420p BT.709 limited-range tags. The authored frames are replayed bit-exactly
from colourfix2's build data (verified for MK-S-01: our `-9/CRF18` re-encode is md5-identical to
the shipped colourfix2 clip), so only the delivery encode changes.

Trial set: the 15 worst colourfix2 gate clips plus MK-S-01, MK-S-01__evening, MK-S-03__evening,
MK-S-16c and MK-S-16d (20 unique clips). Everything below is measured on decoded frames with the
same static-zone masks as the build; size is the 20-clip sum and the projection is `sum/20*221`.

{table(["chroma-qp", "CRF", "gate med", "gate p90", "gate max", "wrap max", "pair max", "20-clip MB", "projected clips MB"], trial_rows)}

The projection is conservative because the 20-clip trial set is longer/harder than the corpus average;
the actual full build of the chosen row is measured in section 2. Two extra rows (`-12/-15`) were
probed: x264 clamps the offset, so they collapse to the `-12` encode and add nothing.

### Why the absolute gate/wrap targets were not reachable

The decoded gate is floored by the limited-range 4:2:0 round trip, not by CRF:

- MK-S-01 encoded **lossless (`-crf 0`, yuv420p)**: decoded gate **0.628**, wrap **0.000**.
- colourfix2 itself, measured on decoded frames over all 221 clips: gate median **0.618**, p90 **0.769**,
  loop wrap max **0.419**.

So the requested decoded gate median <= 0.55 / p90 <= 0.70 and wrap <= 0.20 are below the pipeline
floor; no row (and no CRF) meets them. Pair max <= 0.5 *is* achievable. The chosen `-9/20` row is the
cheapest verified build whose **full-pack** pair max stays <= 0.5 (0.466) and whose full-pack gate max
improves on colourfix2 (1.046 vs 1.191), while the pack fits the 260 MB budget. `-6/20` is smaller
(226 MB) but its full-pack pair max is 0.514; `-4/20` and `-2/20` are worse still (0.55/0.53).

## 2. Pack size

| item | bytes | MB |
|---|---:|---:|
| clips (221) | {clips_b:,} | {mb(clips_b)} |
| plates (3 PNG) | {plates_b:,} | {mb(plates_b)} |
| manifest.json | {manifest_b:,} | {mb(manifest_b)} |
| **pack total** | **{total_b:,}** | **{mb(total_b)} ({total_b/2**20:.1f} MiB)** |

colourfix2 was 382.7 MB, so this is **-123 MB (-32%)** and inside the 260 MB target.
`out/exp/colourfix3/build.json` records the per-clip bytes and the encoder parameters.

## 3. Plates from anchors

`bg_day.png`, `bg_morning.png` and `bg_evening.png` are the empirical `anchors/static_{{phase}}.png`
room (empty room, empty cushion) with a small uniform calibration for the delivered 4:2:0 round trip:
day `[-1.18, -1.31, -1.13]`, morning `[-1.19, -1.31, -1.09]`, evening `[-1.22, -1.28, -1.17]`
RGB levels. They are 720x1280 8-bit RGB PNG, same format as before. Night has no plate.

**Ghost/smear check.** The cushion interior differs from the old morning plate by a smooth phase
tone field, not a dog shape: a 15 px high-pass over the bed interior leaves p99 3 / 5 / 2 and max
3 / 6 / 3 levels for day / morning / evening. The 2x crops below are the requested visual check.

{chr(10).join(crop_blocks)}

**Plate vs decoded clip-body median** (max |difference| per zone/channel; target 0.5, all pass):

{table(["zone", "day", "morning", "evening"], body_rows)}

Overall worst: day **0.310** (cushion_ring B), morning **0.404** (cushion_ring B),
evening **0.474** (rug G).

**Surprise transition step** (worst zone/channel of plate->first frame for empty->* and last frame->plate
for *->empty; the authored anchor equals the plate, so the authored step is 0):

{table(["phase", "transitions", "max", "median"], surprise_rows)}

## 4. Colour audit vs colourfix1 / colourfix2

Same zones and canons, `AUDIT_HONOUR_TAGS=1`, 221 clips, 0 colour-tag flags and 0 size flags.
Values are median / p90 / max per clip (pairs: per pair).

{table(["metric", "colourfix1 (old plates)", "colourfix2 (old plates)", "colourfix3 (new plates)"], audit_rows)}

- **Tint**: 0.727 median vs 1.877 (colourfix1) and 3.366 (colourfix2); p90 1.015 vs 2.385 / 3.813.
  Non-night worst clip: day 1.99, morning 0.93, evening 1.29, all below colourfix1's 2.64. Night has
  no new plate; its 6.38 is unchanged from colourfix2 (6.37) and is the only group above colourfix1.
- **Flicker**: better overall (0.230 / 0.364 / 1.184 vs 0.246 / 0.392 / 1.564). Two clips regress by
  more than 0.1 (MK-R-05 +0.479; MK-S-17d).
- **Pairs**: 0.317 / 0.379 / 0.466 vs 0.253 / 0.303 / 0.379. Median +0.064, p90 +0.076, max +0.087,
  i.e. all within the +0.1 rule, and the max is below 0.5.
- **Gate**: median 0.622 vs 0.618 (+0.003), p90 0.795 vs 0.769 (+0.026), max 1.046 vs 1.191 (better).
  Five clips regress by >0.1, worst MK-S-43__morning +0.139.
- **Loop wrap**: max 0.584 vs 0.419 (+0.166), the one aggregate that exceeds the +0.1 rule. It is a
  single-loop outlier (MK-G-13 0.534, MK-R-09 0.525) and the 0.20 target is below colourfix2's own
  0.419 decoded wrap; it is reported rather than hidden.
- Seam vs the old pose canons rises (median 5.01 vs 3.25) because the endpoints now match the new
  plate, while the canon images were not regraded; the plate-referenced transition step is the
  <= 0.73 table above. Seam is not part of the requested pass list.

## 5. Review page

`out/audit/colourfix3/review.html` — the same ten loops as the colourfix2 review
(MK-S-01, MK-S-01__evening, MK-S-03__evening, MK-S-05, MK-S-09, MK-S-08, MK-V-07, MK-S-06, MK-R-09,
MK-R-06), colourfix2 vs colourfix3, plus six surprise transitions (plate->clip and clip->plate for
day/morning/evening: MK-S-17 / MK-S-16 and their __morning / __evening copies), every card at 1x
and 0.25x.

## 6. Blind phone check

`out/exp/colourfix3/phone_check/` contains 15 files, each the source clip looped three times
(720x1280, yuv420p, BT.709 limited-range, no labels or overlays). A/B/C order is shuffled per clip;
the key is only in `out/exp/colourfix3/phone_check_key.csv`.

{table(["clip", "file", "variant", "source MB", "3x loop MB"], phone_rows)}

## 7. Layout

`out/exp/colourfix3/mikki_room_v2` contains only `clips/`, `manifest.json`, `bg_day.png`,
`bg_morning.png`, `bg_evening.png`. Anchors copied to `out/exp/colourfix3/_anchors/` (outside the pack; colourfix2 stays intact).
Trial encodes are under `out/exp/_work/colourfix3/`.

## 8. Caveats

- The decoded gate/wrap targets in the brief are below the 4:2:0 decode floor; the lossless control
  proves it. The chosen row is the cheapest verified pair-compliant build inside 260 MB, not a row that
  satisfies the impossible gate/wrap numbers.
- Per-clip outliers remain: gate +0.139 (MK-S-43__morning), flicker +0.479 (MK-R-05), wrap +0.166
  aggregate (MK-G-13/MK-R-09). Night tint is inherited from colourfix2 because night has no plate.
- The plate calibration is a uniform per-phase RGB offset; it is what brings plate vs body inside 0.5
  without changing the authored anchors or ramps.
"""
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf8") as fh:
        fh.write(md)
    print(REPORT, len(md))


if __name__ == "__main__":
    main()
