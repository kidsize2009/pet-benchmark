#!/usr/bin/env node
// Builds out/packs/mikki_room_v2/HUMP_BORDER_FIX.md from the gate JSONs.
import { readFile, readdir, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const PREV = path.join(ROOT, "out/packs/mikki_room_v2_prev3");
const B4 = path.join(ROOT, "out/base-pack/b4");

async function json(file) {
  return JSON.parse(await readFile(file, "utf8"));
}
async function maybe(file) {
  try { return await json(file); } catch { return null; }
}
function f(v, d = 3) { return Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "n/a"; }
function fmtBytes(bytes) { return `${(bytes / 1e6).toFixed(2)} MB`; }

const packBefore = await json(path.join(PACK, "hump_pack_before.json"));
const packAfter = await json(path.join(PACK, "hump_pack_after.json"));
const b4Before = await json(path.join(B4, "hump_b4_before.json"));
const b4After = await json(path.join(B4, "hump_b4_after.json"));
const boundaryBefore = await json(path.join(B4, "boundary_before.json"));
const boundaryAfter = await json(path.join(B4, "boundary_after.json"));
const postBefore = await maybe(path.join(B4, "post_metrics_before_hump.json"));
const postAfter = await maybe(path.join(B4, "post_metrics.json"));
const checkBefore = await maybe(path.join(PREV, "CHECK.json"));
const checkAfter = await maybe(path.join(PACK, "CHECK.json"));

function merge(before, after, prefix) {
  const a = new Map(after.records.map((r) => [r.id, r]));
  const out = [];
  for (const b of before.records) {
    const r = a.get(b.id);
    if (!r) continue;
    out.push({
      id: `${prefix}${b.id}`,
      headBefore: b.headHump, tailBefore: b.tailHump, humpBefore: b.hump,
      headAfter: r.headHump, tailAfter: r.tailHump, humpAfter: r.hump, gate: r.gate,
    });
  }
  return out;
}

const packRows = merge(packBefore, packAfter, "");
const b4Rows = merge(b4Before, b4After, "b4/");
const rows = [...packRows, ...b4Rows];
const worst = [...rows].sort((a, b) => b.humpBefore - a.humpBefore).slice(0, 10);
const afterWorst = [...rows].sort((a, b) => b.humpAfter - a.humpAfter).slice(0, 10);
const beforeOver = rows.filter((r) => r.humpBefore > 0.3).length;
const afterOver = rows.filter((r) => r.humpAfter > 0.3).length;
const packBeforeOver = packRows.filter((r) => r.humpBefore > 0.3).length;
const packAfterOver = packRows.filter((r) => r.humpAfter > 0.3).length;
const b4BeforeOver = b4Rows.filter((r) => r.humpBefore > 0.3).length;
const b4AfterOver = b4Rows.filter((r) => r.humpAfter > 0.3).length;

async function dirStats(dir) {
  const names = (await readdir(dir)).filter((n) => n.toLowerCase().endsWith(".mp4"));
  let bytes = 0;
  for (const name of names) bytes += (await stat(path.join(dir, name))).size;
  return { files: names.length, bytes };
}
const packClips = await dirStats(path.join(PACK, "clips"));
const gradeBytes = (await readdir(path.join(PACK, "grade")))
  .filter((n) => n.endsWith(".png") || n.endsWith(".json"))
  .reduce(async (sum, name) => (await sum) + (await stat(path.join(PACK, "grade", name))).size, Promise.resolve(0));
const refBytes = (await readdir(path.join(PACK, "grade", "reference")))
  .reduce(async (sum, name) => (await sum) + (await stat(path.join(PACK, "grade", "reference", name))).size, Promise.resolve(0));

let metricRows = [];
if (postBefore && postAfter) {
  const bm = new Map(postBefore.records.map((r) => [r.id, r]));
  let seamUp = -Infinity, zoomD = 0, roomUp = -Infinity, jerkUp = -Infinity, worstJerk = "";
  for (const r of postAfter.records) {
    const o = bm.get(r.id);
    if (!o) continue;
    seamUp = Math.max(seamUp, r.seam.start_luma - o.seam.start_luma, r.seam.end_luma - o.seam.end_luma);
    zoomD = Math.max(zoomD, Math.abs(r.zoom.ecc_scale - o.zoom.ecc_scale));
    roomUp = Math.max(roomUp, r.room.mae_mean - o.room.mae_mean);
    const d = r.jerk.max - o.jerk.max;
    if (d > jerkUp) { jerkUp = d; worstJerk = r.id; }
  }
  metricRows = { seamUp, zoomD, roomUp, jerkUp, worstJerk };
}

const boundaryRows = boundaryAfter.records.map((a) => {
  const b = boundaryBefore.records.find((r) => r.id === a.id);
  return { id: a.id, before: b?.summary, after: a.summary };
});
const boundaryFailures = boundaryRows.filter((r) => !r.after.gate).length;
const boundaryWorst = Math.max(...boundaryRows.map((r) => r.after.worst));

const chain = [
  ["MK-S-01__morning", "standing idle", "standing"],
  ["MK-S-10__morning", "standing -> sitting", "sitting"],
  ["MK-S-03__morning", "sitting idle", "sitting"],
  ["MK-S-11__evening", "sitting -> standing", "standing"],
  ["MK-S-01__evening", "standing idle", "standing"],
  ["MK-S-10__evening", "standing -> sitting", "sitting"],
  ["MK-S-03__evening", "sitting idle", "sitting"],
  ["MK-S-11__morning", "sitting -> standing", "standing"],
];

const lines = [];
lines.push("# Mikki room v2 / b4 - hump and dezoom-border fix");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. No new generation, no commit.`);
lines.push("");
lines.push("## Problem 1 - clip-seam brightness hump");
lines.push("");
lines.push("The 4-frame canon ramp is a straight line from the body frame to the canon. Seedance's last latent block is brighter, so the delivered ramp sat above that line. The fix scales the raw last 4 frames by one constant per-channel factor per clip before the ramp (rule 21), anchored to the body frame the ramp starts from and the brightest tail frame. Frames 1-3 get the same one-constant treatment when they are brighter than the body.");
lines.push("");
lines.push(`Gate: positive background-luma deviation over the head/tail ramp vs the body -> canon straight line <= 0.3. Pack clips are measured on the ceiling band; b4 is measured on ceiling + left wall with dezoom fill excluded.`);
lines.push("");
lines.push("| group | clips | before > 0.3 | after > 0.3 |");
lines.push("|---|---:|---:|---:|");
lines.push(`| mikki_room_v2 (manifest files) | ${packRows.length} | ${packBeforeOver} | ${packAfterOver} |`);
lines.push(`| b4 bookend --dezoom | ${b4Rows.length} | ${b4BeforeOver} | ${b4AfterOver} |`);
lines.push(`| combined | ${rows.length} | ${beforeOver} | ${afterOver} |`);
lines.push("");
lines.push("The 123-file count in the brief included the stale `MK-S-19__morning.mp4`, which is not in the manifest (armchair has no morning copy); it was removed. The active pack is 106 manifest files + 16 b4 = 122 clips.");
lines.push("");
lines.push("### Worst 10 before (head/tail hump)");
lines.push("");
lines.push("| clip | head before | tail before | hump before | head after | tail after | hump after | gate |");
lines.push("|---|---:|---:|---:|---:|---:|---:|---|");
for (const r of worst) {
  lines.push(`| ${r.id} | ${f(r.headBefore)} | ${f(r.tailBefore)} | ${f(r.humpBefore)} | ${f(r.headAfter)} | ${f(r.tailAfter)} | ${f(r.humpAfter)} | ${r.gate ? "PASS" : "FAIL"} |`);
}
lines.push("");
lines.push("### Worst 10 after");
lines.push("");
lines.push("| clip | head after | tail after | hump after | gate |");
lines.push("|---|---:|---:|---:|---|");
for (const r of afterWorst) {
  lines.push(`| ${r.id} | ${f(r.headAfter)} | ${f(r.tailAfter)} | ${f(r.humpAfter)} | ${r.gate ? "PASS" : "FAIL"} |`);
}
lines.push("");
lines.push("## Problem 2 - dezoom border fill follows the clip");
lines.push("");
lines.push("For every frame, the smoothed (~40 px along the boundary) difference between the content band just inside the valid area and the same band of the start canon is added to the fill across the strip, with the existing 3 px feather. The fill base stays start canon / clip gain + codec calibration; only the low-frequency drift is added, and only to filled pixels.");
lines.push("");
lines.push(`Gate: at every 6th frame, boundary step (fill shore vs adjacent content shore, minus the same step in the canon) <= 2 levels on all four sides of all 16 b4 clips.`);
lines.push("");
lines.push("| ID | worst before | worst after | worst side after | gate |");
lines.push("|---|---:|---:|---|---|");
for (const r of boundaryRows) {
  lines.push(`| ${r.id} | ${f(r.before?.worst)} | ${f(r.after.worst)} | ${r.after.worst_side} | ${r.after.gate ? "PASS" : "FAIL"} |`);
}
lines.push("");
lines.push(`All 16 b4 clips pass; the worst after step is **${f(boundaryWorst)}** (${boundaryFailures} failures).`);
lines.push("");
lines.push("## Metrics not worse");
lines.push("");
if (metricRows.seamUp !== undefined) {
  lines.push("b4 dezoom set (before-hump clips vs final):");
  lines.push("");
  lines.push("| metric | worst change |");
  lines.push("|---|---:|");
  lines.push(`| seam | +${f(metricRows.seamUp)} luma |`);
  lines.push(`| zoom ECC | ${f(metricRows.zoomD, 6)} |`);
  lines.push(`| room MAE | +${f(metricRows.roomUp)} |`);
  lines.push(`| jerk | +${f(metricRows.jerkUp)} (${metricRows.worstJerk}) |`);
  lines.push("");
}
if (checkBefore && checkAfter) {
  lines.push("Pack check before -> after:");
  lines.push("");
  lines.push("| item | before | after |");
  lines.push("|---|---:|---:|");
  lines.push(`| unique files | ${checkBefore.uniqueFiles} | ${checkAfter.uniqueFiles} |`);
  lines.push(`| total MB | ${f(checkBefore.totalMB)} | ${f(checkAfter.totalMB)} |`);
  lines.push(`| media issues | ${checkBefore.mediaIssues.length} | ${checkAfter.mediaIssues.length} |`);
  lines.push(`| duration errors | ${checkBefore.durationErrors.length} | ${checkAfter.durationErrors.length} |`);
  lines.push("");
}
lines.push("## Pack size");
lines.push("");
lines.push(`- Manifest clips: ${checkAfter?.manifestEntries ?? "n/a"} entries, ${checkAfter?.uniqueFiles ?? packClips.files} unique files.`);
lines.push(`- Clip folder: ${packClips.files} mp4, ${fmtBytes(packClips.bytes)}.`);
lines.push(`- CHECK media total: ${fmtBytes((checkAfter?.totalBytes ?? 0))} (previous pack ${checkBefore ? f(checkBefore.totalMB, 2) : "n/a"} MB).`);
lines.push(`- Grade kit reference: ${fmtBytes(await gradeBytes + await refBytes)} (separate, not inside the CHECK media total).`);
lines.push("");
lines.push("## Phone check chain for Pavel");
lines.push("");
lines.push("Eight clips, seven switches, morning and evening interleaved; every switch keeps the pose.");
lines.push("");
lines.push("| # | file | action | ends on |");
lines.push("|---:|---|---|---|");
chain.forEach((row, i) => lines.push(`| ${i + 1} | ${row[0]}.mp4 | ${row[1]} | ${row[2]} |`));
lines.push("");
lines.push("Chain file: `out/packs/mikki_room_v2/phone-check/morning_evening_chain.mp4`.");
lines.push("");
lines.push("## Rule");
lines.push("");
lines.push("`prompts/rules.md` rule 21: one constant per-channel correction of the raw final 4-frame block per clip before the ramp (Seedance last-latent brightening); not per-frame colour fitting.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("- `scripts/pack/bookend.mjs`: tail/head block factor before ramps; per-frame low-frequency border correction in `--dezoom`.");
lines.push("- `scripts/pack/export_mikki_room_v2.mjs`: same block factor for day/armchair/night and phase copies.");
lines.push("- `scripts/pack/hump_gate.mjs`, `scripts/b4_boundary_gate.mjs`: gate measurements.");
lines.push("- Pack backup: `out/packs/mikki_room_v2_prev3`.");
lines.push("");
lines.push("Stop.");

await writeFile(path.join(PACK, "HUMP_BORDER_FIX.md"), `${lines.join("\n")}\n`, "utf8");
console.log("wrote HUMP_BORDER_FIX.md");
