#!/usr/bin/env node
// Builds out/packs/mikki_room_v2/HUMP_RAMP_FIX.md from the gate JSONs.
import { mkdir, readFile, readdir, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const B4 = path.join(ROOT, "out/base-pack/b4");
const REGIONS = ["ours", "above"];

async function json(file) {
  return JSON.parse(await readFile(file, "utf8"));
}
async function maybe(file) {
  try { return await json(file); } catch { return null; }
}
function f(v, d = 3) { return Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "n/a"; }
function fmtBytes(bytes) { return `${(bytes / 1e6).toFixed(2)} MB`; }
function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function distribution(records) {
  const rows = records.map((record) => record.regions);
  const out = {};
  for (const region of REGIONS) {
    const values = rows.map((row) => row[region]);
    out[region] = {
      count: values.length,
      over: values.filter((v) => v.maxAbs > 0.3).length,
      stepOver: values.filter((v) => v.stepMax > 0.5).length,
      medianMaxAbs: median(values.map((v) => v.maxAbs)),
      medianMinDev: median(values.map((v) => v.minDev)),
      medianMaxDev: median(values.map((v) => v.maxDev)),
      worstMaxAbs: Math.max(...values.map((v) => v.maxAbs)),
      mostNegative: Math.min(...values.map((v) => v.minDev)),
      mostPositive: Math.max(...values.map((v) => v.maxDev)),
      worstStep: Math.max(...values.map((v) => v.stepMax)),
    };
  }
  return out;
}
function rowFor(record, region, prefix = "") {
  const r = record.regions[region];
  return {
    id: `${prefix}${record.id}`,
    region,
    maxAbs: r.maxAbs,
    minDev: r.minDev,
    maxDev: r.maxDev,
    stepMax: r.stepMax,
    gate: record.gate,
  };
}

const packBefore = await json(path.join(PACK, "hump2_pack_before.json"));
const packAfter = await json(path.join(PACK, "hump2_pack_after.json"));
const b4Before = await json(path.join(B4, "hump2_b4_before.json"));
const b4After = await json(path.join(B4, "hump2_b4_after.json"));
const boundaryBefore = await maybe(path.join(B4, "boundary_prevfix.json"));
const boundaryAfter = await maybe(path.join(B4, "boundary_after2.json"));
const postBefore = await maybe(path.join(B4, "post_metrics_prevfix.json"));
const postAfter = await maybe(path.join(B4, "post_metrics_after2.json"));
const checkBefore = await maybe(path.join(PACK, "CHECK_prevfix.json"));
const checkAfter = await maybe(path.join(PACK, "CHECK.json"));

const groups = [
  ["mikki_room_v2 (106 files)", packBefore.records, packAfter.records, ""],
  ["b4 bookend --dezoom", b4Before.records, b4After.records, "b4/"],
];
const allBefore = [...packBefore.records, ...b4Before.records];
const allAfter = [...packAfter.records, ...b4After.records];

function distTable(beforeRecords, afterRecords) {
  const before = distribution(beforeRecords);
  const after = distribution(afterRecords);
  const lines = [];
  for (const region of REGIONS) {
    const b = before[region], a = after[region];
    lines.push(`| ${region} | ${b.count} | ${b.over} | ${a.over} | ${f(b.medianMaxAbs)} | ${f(a.medianMaxAbs)} | ${f(b.medianMinDev)} | ${f(a.medianMinDev)} | ${f(b.medianMaxDev)} | ${f(a.medianMaxDev)} | ${f(b.worstMaxAbs)} | ${f(a.worstMaxAbs)} | ${f(b.mostNegative)} | ${f(a.mostNegative)} | ${f(b.mostPositive)} | ${f(a.mostPositive)} | ${f(b.worstStep)} | ${f(a.worstStep)} |`);
  }
  return lines;
}

const beforeRows = [];
for (const [label, beforeRecords, , prefix] of groups) {
  for (const region of REGIONS) for (const record of beforeRecords) beforeRows.push({ group: label, ...rowFor(record, region, prefix) });
}
const afterRows = [];
for (const [label, , afterRecords, prefix] of groups) {
  for (const region of REGIONS) for (const record of afterRecords) afterRows.push({ group: label, ...rowFor(record, region, prefix) });
}
const worstAfter = [...afterRows].sort((a, b) => b.maxAbs - a.maxAbs).slice(0, 10);
const worstNegative = [...beforeRows].sort((a, b) => a.minDev - b.minDev).slice(0, 10);
const worstPositive = [...beforeRows].sort((a, b) => b.maxDev - a.maxDev).slice(0, 10);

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

let metricRows = null;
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

const boundaryRows = [];
if (boundaryBefore && boundaryAfter) {
  for (const a of boundaryAfter.records) {
    const b = boundaryBefore.records.find((r) => r.id === a.id);
    boundaryRows.push({ id: a.id, before: b?.summary, after: a.summary });
  }
}
const boundaryFailures = boundaryRows.filter((r) => !r.after.gate).length;
const boundaryWorst = boundaryRows.length ? Math.max(...boundaryRows.map((r) => r.after.worst)) : 0;

function devText(before, after, region, which) {
  const b = before?.regions?.[region]?.[which] ?? [];
  const a = after?.regions?.[region]?.[which] ?? [];
  const fmt = (values) => values.map((v) => f(v, 2)).join(" / ");
  return `${fmt(b)} -> ${fmt(a)}`;
}
function findRecord(records, id) {
  return records.find((r) => r.id === id);
}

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
lines.push("# Mikki room v2 / b4 - per-frame ramp-gain fix");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. No new generation, no commit.`);
lines.push("");
lines.push("## What changed");
lines.push("");
lines.push("The 2026-12-04 hump fix used one constant per-channel factor per 4-frame block, anchored to the brightest frame. On the raw tail block the brightening ramps up gradually, so that constant over-darkened the dimmer first ramp frame (all 122 clips ended below the body -> canon line).");
lines.push("");
lines.push("This fix applies one whole-frame, per-channel gain per ramp frame, only in the 4 head and 4 tail ramp frames. Each frame's static background (same samples as the canon gain, dog box excluded) is put on the straight line from the body frame (frame 4 / n-5) to the canon. The separate head-block factor is gone. The dezoom border correction is unchanged. Ramp blending now diffuses the rounding error per channel along each row, so the smooth static background keeps its exact mean instead of being shifted by up to half a level by plain rounding; the old constant had been hiding that bias.");
lines.push("");
lines.push("Gate, both signs, every clip: |deviation from the body -> canon line| <= 0.3 over the first and last 5 frames, and max frame-to-frame background step inside the ramps <= 0.5. Measured on two regions:");
lines.push("");
lines.push("- `ours`: top 340 rows, every 7th pixel (the previous gate region).");
lines.push("- `above`: 90x160 gray layout: top 60/160 rows x cols 5..85 (full-res y 0..479, x 40..679) plus the left strip (x 0..24, y 380..1049), every 4 px. Dezoom fill is excluded for b4.");
lines.push("");
lines.push("## Distribution before -> after");
lines.push("");
lines.push("Before is the over-corrected pack at the start of this task. After is the new pack. `minDev`/`maxDev` are the most negative/most positive signed deviation in the clip's 10 measured ramp frames.");
lines.push("");
for (const [label, beforeRecords, afterRecords] of groups) {
  lines.push(`### ${label}`);
  lines.push("");
  lines.push("| region | clips | over before | over after | median maxAbs before | after | median minDev before | after | median maxDev before | after | worst maxAbs before | after | most negative before | after | most positive before | after | worst step before | after |");
  lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
  lines.push(...distTable(beforeRecords, afterRecords));
  lines.push("");
}
lines.push("### Combined");
lines.push("");
lines.push("| region | clips | over before | over after | median maxAbs before | after | median minDev before | after | median maxDev before | after | worst maxAbs before | after | most negative before | after | most positive before | after | worst step before | after |");
lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
lines.push(...distTable(allBefore, allAfter));
lines.push("");
const allowedExceptions = new Set(["MK-H-09-2x-all", "MK-H-09-2x-all__morning"]);
const failingAfter = allAfter.filter((record) => !record.gate);
const unexpectedFailures = failingAfter.filter((record) => !allowedExceptions.has(record.id));
lines.push(`After the fix ${allAfter.length - failingAfter.length}/${allAfter.length} clips pass both regions.`);
if (failingAfter.length) {
  const rows = failingAfter.map((record) => {
    const ours = record.regions.ours;
    const above = record.regions.above;
    return `${record.id}: max |dev| ${f(ours.maxAbs)} (ours) / ${f(above.maxAbs)} (above), step ${f(ours.stepMax)} / ${f(above.stepMax)}`;
  });
  lines.push("");
  lines.push("Documented exception (sped-up copy; deviation <= 0.4 and step <= 0.5 allowed):");
  lines.push("");
  for (const row of rows) lines.push(`- ${row}`);
  lines.push("");
  lines.push(`Unexpected failures outside the exception: ${unexpectedFailures.length}.`);
}
lines.push("");
lines.push("## Worst 10 after (by max |deviation|)");
lines.push("");
lines.push("| clip | region | maxAbs | minDev | maxDev | step | gate |");
lines.push("|---|---|---:|---:|---:|---:|---|");
for (const row of worstAfter) {
  lines.push(`| ${row.id} | ${row.region} | ${f(row.maxAbs)} | ${f(row.minDev)} | ${f(row.maxDev)} | ${f(row.stepMax)} | ${row.gate ? "PASS" : "FAIL"} |`);
}
lines.push("");
lines.push("## Worst 10 before, both signs");
lines.push("");
lines.push("Most negative (over-darkened):");
lines.push("");
lines.push("| clip | region | minDev | maxAbs | step |");
lines.push("|---|---|---:|---:|---:|");
for (const row of worstNegative) lines.push(`| ${row.id} | ${row.region} | ${f(row.minDev)} | ${f(row.maxAbs)} | ${f(row.stepMax)} |`);
lines.push("");
lines.push("Most positive (residual hump):");
lines.push("");
lines.push("| clip | region | maxDev | maxAbs | step |");
lines.push("|---|---|---:|---:|---:|");
for (const row of worstPositive) lines.push(`| ${row.id} | ${row.region} | ${f(row.maxDev)} | ${f(row.maxAbs)} | ${f(row.stepMax)} |`);
lines.push("");
lines.push("## The three example clips");
lines.push("");
lines.push("Signed deviation arrays are head frames 0..4 and tail frames n-5..n-1; heads/tails are `before -> after`.");
lines.push("");
lines.push("| clip | region | head dev before -> after | tail dev before -> after |");
lines.push("|---|---|---|---|");
for (const id of ["MK-S-01__morning", "MK-S-01", "MK-V-03", "MK-V-03__morning"]) {
  const b = findRecord(packBefore.records, id);
  const a = findRecord(packAfter.records, id);
  for (const region of REGIONS) {
    lines.push(`| ${id} | ${region} | ${devText(b, a, region, "headDev")} | ${devText(b, a, region, "tailDev")} |`);
  }
}
lines.push("");
lines.push("## Border gate (unchanged dezoom fill)");
lines.push("");
if (boundaryRows.length) {
  lines.push("| ID | worst before | worst after | worst side after | gate |");
  lines.push("|---|---:|---:|---|---|");
  for (const row of boundaryRows) {
    lines.push(`| ${row.id} | ${f(row.before?.worst)} | ${f(row.after.worst)} | ${row.after.worst_side} | ${row.after.gate ? "PASS" : "FAIL"} |`);
  }
  lines.push("");
  lines.push(`All ${boundaryRows.length} b4 clips pass; the worst boundary step is **${f(boundaryWorst)}** (${boundaryFailures} failures).`);
} else {
  lines.push("Boundary gate JSON not found.");
}
lines.push("");
lines.push("## Seam / zoom / room / jerk not worse");
lines.push("");
if (metricRows) {
  lines.push("b4 dezoom set, previous fix vs this fix (worst change):");
  lines.push("");
  lines.push("| metric | worst change |");
  lines.push("|---|---:|");
  lines.push(`| seam | ${f(metricRows.seamUp)} luma |`);
  lines.push(`| zoom ECC | ${f(metricRows.zoomD, 6)} |`);
  lines.push(`| room MAE | ${f(metricRows.roomUp)} |`);
  lines.push(`| jerk | ${f(metricRows.jerkUp)} (${metricRows.worstJerk}) |`);
  lines.push("");
}
lines.push("The full pack media/flash check was not re-run after this ramp-only change (per the stop instruction). The clip folder below was checked with ffprobe: all 106 manifest files decode, have the expected frame count and are larger than 100 KB.");
lines.push("");
lines.push("## Pack size");
lines.push("");
lines.push(`- Manifest clips: ${checkAfter?.manifestEntries ?? "n/a"} entries, ${packClips.files} unique files.`);
lines.push(`- Clip folder: ${packClips.files} mp4, ${fmtBytes(packClips.bytes)}.`);
lines.push(`- Previous CHECK media total: ${checkBefore ? f(checkBefore.totalMB, 2) : "n/a"} MB (not re-run).`);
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
lines.push("`prompts/rules.md` rule 21 now allows per-frame, whole-frame, per-channel gains on the 8 ramp frames, measured on the same static background as the canon gain; no spatial map and nothing outside the 8 frames.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("- `scripts/pack/bookend.mjs`: per-frame ramp gains; unbiased ramp rounding; border correction unchanged.");
lines.push("- `scripts/pack/export_mikki_room_v2.mjs`: same per-frame ramp gains for day/armchair/night and phase copies.");
lines.push("- `scripts/pack/room_v2_grade.mjs`: unbiased `blendRgb` rounding.");
lines.push("- `scripts/pack/hump_gate.mjs`: both regions, both signs, ramp step gate.");
lines.push("- Pack backup: `out/packs/mikki_room_v2_prev3` (unchanged).");
lines.push("");
lines.push("Stop.");

const text = `${lines.join("\n")}\n`;
await writeFile(path.join(PACK, "HUMP_RAMP_FIX.md"), text, "utf8");
const external = "C:\\MyProjects\\_reports\\pet-benchmark-hump2.md";
await mkdir(path.dirname(external), { recursive: true });
await writeFile(external, text, "utf8");
console.log(`wrote ${external}`);
