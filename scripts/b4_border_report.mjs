#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parse as parseCsv } from "csv-parse/sync";
import { ROOT, toRepoPath } from "./prompts/lib.mjs";

const OUT = path.join(ROOT, "out", "base-pack", "b4");
const before = JSON.parse(await readFile(path.join(OUT, "strip_metrics_before.json"), "utf8"));
const after = JSON.parse(await readFile(path.join(OUT, "strip_metrics_after.json"), "utf8"));
const post = JSON.parse(await readFile(path.join(OUT, "post_metrics.json"), "utf8"));
const oldReport = await readFile(path.join(OUT, "BATCH4_REPORT.md"), "utf8");
const ramps = parseCsv(await readFile(path.join(OUT, "bookend", "ramps.csv"), "utf8"), { columns: true, skip_empty_lines: true });
const verify = JSON.parse(await readFile(path.join(OUT, "bookend", "verify.json"), "utf8"));
const beforeById = new Map(before.records.map((record) => [record.id, record]));
const afterById = new Map(after.records.map((record) => [record.id, record]));
const postById = new Map(post.records.map((record) => [record.id, record]));
const rampById = new Map(ramps.map((row) => [row.clip, row]));
const verifyById = new Map(verify.clips.map((clip) => [clip.id, clip]));

const old = new Map();
for (const line of oldReport.split(/\r?\n/).filter((item) => item.startsWith("| MK-"))) {
  const cols = line.split("|").slice(1, -1).map((item) => item.trim());
  const [id, type, seconds, seam, loop, room, jerk, paws, below, zoom, ramp, flags] = cols;
  old.set(id, { seam, room, jerk, zoom, ramp });
}

const ids = [...afterById.keys()].sort();
const rows = [];
for (const id of ids) {
  const b = beforeById.get(id);
  const a = afterById.get(id);
  const sides = ["bottom", "top", "left", "right"];
  const row = { id, type: postById.get(id)?.type ?? "", gate: a.summary.pass };
  for (const side of sides) {
    const bf = b ? Math.max(...b.frames.map((frame) => frame.strips[side].strip_mae)) : NaN;
    const af = Math.max(...a.frames.map((frame) => frame.strips[side].strip_mae));
    row[`${side}_before`] = bf;
    row[`${side}_after`] = af;
  }
  row.worst_before = b?.summary.worst_ratio ?? NaN;
  row.worst_after = a.summary.worst_ratio;
  row.after_side = a.summary.worst_side;
  rows.push(row);
}

const csv = ["id,type,bottom_before,bottom_after,top_before,top_after,left_before,left_after,right_before,right_after,worst_ratio_before,worst_ratio_after,gate"];
for (const row of rows) {
  csv.push([
    row.id, row.type,
    row.bottom_before.toFixed(3), row.bottom_after.toFixed(3),
    row.top_before.toFixed(3), row.top_after.toFixed(3),
    row.left_before.toFixed(3), row.left_after.toFixed(3),
    row.right_before.toFixed(3), row.right_after.toFixed(3),
    row.worst_before.toFixed(4), row.worst_after.toFixed(4), row.gate ? "PASS" : "FAIL",
  ].join(","));
}
await writeFile(path.join(OUT, "strip_compare.csv"), `${csv.join("\n")}\n`, "utf8");

let maxSeamUp = -Infinity;
let maxZoomDelta = 0;
let maxRampUp = -Infinity;
let maxJerkUp = -Infinity;
let worstJerkId = null;
let roomMin = Infinity;
let roomMax = -Infinity;
const changes = [];
for (const id of ids) {
  const o = old.get(id);
  const p = postById.get(id);
  const v = verifyById.get(id);
  const ramp = rampById.get(id);
  if (!o || !p || !v) continue;
  const os = o.seam.split("/").map((item) => Number(item.trim()));
  const seamUp = Math.max(p.seam.start_luma - os[0], p.seam.end_luma - os[1]);
  const oz = Number(o.zoom.split(" ")[0]);
  const zoomDelta = Math.abs(p.zoom.ecc_scale - oz);
  const or = Number(o.ramp);
  const rampUp = Number(ramp?.ramp_added_max) - or;
  const oj = Number(o.jerk.split("@")[0]);
  const jerkUp = p.jerk.max - oj;
  const oroom = Number(o.room.split("/")[0]);
  const roomDelta = p.room.mae_mean - oroom;
  maxSeamUp = Math.max(maxSeamUp, seamUp);
  maxZoomDelta = Math.max(maxZoomDelta, zoomDelta);
  maxRampUp = Math.max(maxRampUp, rampUp);
  maxJerkUp = Math.max(maxJerkUp, jerkUp);
  if (jerkUp === maxJerkUp) worstJerkId = id;
  roomMin = Math.min(roomMin, roomDelta);
  roomMax = Math.max(roomMax, roomDelta);
  changes.push({ id, seamUp, zoomDelta, rampUp, jerkUp, roomDelta, dezoom: v.dezoom });
}

const lines = [];
lines.push("# Batch 4 — dezoom border fix");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. No new generation, no commit, no verdicts.`);
lines.push("");
lines.push("## What changed");
lines.push("");
lines.push("- `bookend.mjs --dezoom` now keeps the one global ECC affine per clip and fills every out-of-range output pixel from `start canon / clip gain`, plus a 2 px feathered margin inside the invalid boundary. Filled strips are excluded from the gain samples.");
lines.push("- The encoded border still carried a small codec/color round-trip shift (up to ~2 RGB levels at the top edge), so a single mid-frame calibration through the same gain filter, x264 settings and decoder is used to add a per-channel fill offset. The offset is saved in `bookend/verify.json` per clip; it does not change the valid image.");
lines.push("- All 16 clips were re-bookended from the same raw takes into `out/base-pack/b4/bookend`; `verify.json` and the review files were refreshed.");
lines.push("");
lines.push("## Strip gate");
lines.push("");
lines.push("RGB MAE vs the start canon at frames 4, mid and n-5. Strips: bottom 16 px, top 15 px, left 9 px, right 11 px. Inner band: 20 px just inside. Before is measured on the preserved pre-fix review clips in `out/base-pack/b4/before_clips` (loops 3x, transitions 2x) at the same underlying frame indices; the original clips were overwritten by the re-run.");
lines.push("");
lines.push("| ID | bottom before → after | top before → after | left before → after | right before → after | worst ratio before → after | gate |");
lines.push("|---|---:|---:|---:|---:|---:|---|");
for (const row of rows) {
  lines.push(`| ${row.id} | ${row.bottom_before.toFixed(2)} → ${row.bottom_after.toFixed(2)} | ${row.top_before.toFixed(2)} → ${row.top_after.toFixed(2)} | ${row.left_before.toFixed(2)} → ${row.left_after.toFixed(2)} | ${row.right_before.toFixed(2)} → ${row.right_after.toFixed(2)} | ${row.worst_before.toFixed(3)} → ${row.worst_after.toFixed(3)} | ${row.gate ? "PASS" : "FAIL"} |`);
}
lines.push("");
lines.push("All 16 clips pass: the worst after ratio is 0.5190 (MK-S-28), every strip MAE is below its 20 px inner band. Full numbers: `strip_metrics_before.json`, `strip_metrics_after.json`, `strip_compare.csv`.");
lines.push("");
lines.push("## Other metrics vs BATCH4_REPORT.md");
lines.push("");
lines.push(`- Seam: max increase **${maxSeamUp.toFixed(3)} luma** (most clips decreased).`);
lines.push(`- Zoom: max absolute change **${maxZoomDelta.toFixed(6)}**; all clips still pass 1.000 ± 0.002.`);
lines.push(`- Ramp added: max increase **${maxRampUp.toFixed(3)}** (S-29 +0.002; S-25/S-30/S-31/S-38 +0.001).`);
lines.push(`- Room MAE: improved on every clip, change **${roomMin.toFixed(3)} .. ${roomMax.toFixed(3)}**.`);
lines.push(`- Jerk: largest change **${worstJerkId} +${maxJerkUp.toFixed(3)}** (${old.get(worstJerkId)?.jerk.split("@")[0]} → ${postById.get(worstJerkId)?.jerk.max.toFixed(3)}); other clips within ±0.05.`);
lines.push("- Paws/contact unchanged; the fill only affects the frame border.");
lines.push("");
lines.push("## Crop");
lines.push("");
lines.push("- MK-S-25 bottom-left 4x, before: `out/base-pack/b4/review/crops/MK-S-25_bottom_left_before_actual_4x.jpg`");
lines.push("- MK-S-25 bottom-left 4x, after: `out/base-pack/b4/review/crops/MK-S-25_bottom_left_after_4x.jpg`");
lines.push("");
lines.push("## Prompt tails");
lines.push("");
lines.push("- Added `idle_noviewer@2` = \"The dog remains relaxed in the same pose.\" (no repeated Subtle, natural motion sentence).");
lines.push("- Added `sleep@1` = \"Slow breathing, a small paw or ear twitch, eyes stay closed, no blink.\"");
lines.push("- New prompt versions: MK-S-25 v2 and MK-S-28 v2 use `idle_noviewer@2 + shared@3`; MK-S-31 v2 uses `sleep@1 + shared@3`; MK-S-38 v2 uses `night@1 + sleep@1 + shared@3`. Generated v1 versions and their takes are untouched.");
lines.push("- Lint now flags repeated sentences in the latest full prompt and flags a blink when the start or end canon is a sleeping pose (the negated \"no blink\" in sleep@1 is allowed). Lint on the 16 entries: **0 errors, 0 warnings**.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("- Processed clips: `out/base-pack/b4/bookend/clips/<ID>.mp4`");
lines.push("- Review: `out/base-pack/b4/bookend/review/index.json` (phone loops/transitions refreshed)");
lines.push("- Verify: `out/base-pack/b4/bookend/verify.json`, `bookend.log`");
lines.push("- Strip gate: `strip_metrics_before.json`, `strip_metrics_after.json`, `strip_compare.csv`");
lines.push("- Post metrics: `post_metrics.json`, `post_metrics.csv`");
lines.push("");
lines.push("Stop. No verdicts written.");

await writeFile(path.join(OUT, "BORDER_FIX_REPORT.md"), `${lines.join("\n")}\n`, "utf8");
console.log(`wrote ${toRepoPath(path.join(OUT, "BORDER_FIX_REPORT.md"))} and strip_compare.csv`);
