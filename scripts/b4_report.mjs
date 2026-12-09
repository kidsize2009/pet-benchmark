#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parse as parseCsv } from "csv-parse/sync";
import {
  ROOT,
  latestVersion,
  loadEntries,
  toRepoPath,
} from "./prompts/lib.mjs";

const OUT = path.join(ROOT, "out", "base-pack", "b4");
const ORDER = [
  "MK-S-25", "MK-S-26", "MK-S-27", "MK-S-28", "MK-S-29", "MK-S-30", "MK-S-31", "MK-S-32",
  "MK-G-09", "MK-G-10", "MK-G-11", "MK-E-01", "MK-E-02", "MK-S-40", "MK-S-38", "MK-S-39",
];
const entries = await loadEntries();
const entryById = new Map(entries.map(({ entry }) => [entry.id, entry]));
const canon = JSON.parse(await readFile(path.join(OUT, "canon_metrics.json"), "utf8"));
const post = JSON.parse(await readFile(path.join(OUT, "post_metrics.json"), "utf8"));
const postById = new Map(post.records.map((record) => [record.id, record]));
const ramps = parseCsv(await readFile(path.join(OUT, "bookend", "ramps.csv"), "utf8"), { columns: true, skip_empty_lines: true });
const rampById = new Map(ramps.map((row) => [row.clip, row]));
const costs = parseCsv(await readFile(path.join(OUT, "costs.csv"), "utf8"), { columns: true, skip_empty_lines: true });
const dryRunBuffer = await readFile(path.join(OUT, "dry-run.txt"));
const dryRun = dryRunBuffer[0] === 0xff && dryRunBuffer[1] === 0xfe
  ? dryRunBuffer.toString("utf16le")
  : dryRunBuffer.toString("utf8");
const dryCost = dryRun.match(/estimated cost \$([0-9.]+)/i)?.[1] ?? "n/a";

const genRows = costs.filter((row) => /^Seedance MK-/.test(row.label));
const segRows = costs.filter((row) => String(row.note || "").includes("run=b4-metrics"));
const genEstimate = genRows.reduce((sum, row) => sum + (Number(row.estimate_usd) || 0), 0);
const genActual = genRows.reduce((sum, row) => sum + (Number(row.actual_usd) || 0), 0);
const segActual = segRows.reduce((sum, row) => sum + (Number(row.actual_usd) || 0), 0);
const total = genEstimate + segActual;

function fmt(value, digits = 3) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "n/a";
}

function typeLabel(entry) {
  return entry.type;
}

function flagsFor(record) {
  const flags = [];
  flags.push(record.zoom.pass ? "zoom PASS" : "zoom FAIL");
  if (record.contact.pixels_below_bed > 0) flags.push(`below-bed ${record.contact.pixels_below_bed}`);
  else flags.push("below-bed 0");
  if (record.contact.outside_columns > 0) flags.push(`paws-outside ${record.contact.outside_columns}/${record.contact.contacts} cols`);
  else flags.push("paws inside");
  if (record.jerk.max > 5) flags.push(`jerk>5 ${fmt(record.jerk.max, 2)}`);
  if (record.room.mae_mean > 5) flags.push(`room>5 ${fmt(record.room.mae_mean, 2)}`);
  if (record.seam.start_luma > 3 || record.seam.end_luma > 3) flags.push("seam>3");
  return flags.join("; ");
}

const lines = [];
lines.push("# Batch 4 — calm poses (group A) + night side-sleep");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. Seedance 2.0, 720p, 9:16, no audio, first + last frame. No commit. No verdicts.`);
lines.push("");
lines.push("## Cost");
lines.push("");
lines.push(`- Dry-run estimate: **$${Number(dryCost).toFixed(4)}** (16 clips, 105 s total).`);
lines.push(`- Generation: **$${genEstimate.toFixed(4)}** (16 takes; provider did not report per-prediction cost, so the $0.3024/s estimates stand). No retries, no provider rejections.`);
lines.push(`- Post-metric Grounded SAM: **$${segActual.toFixed(4)}** actual (32 masks incl. the first metrics pass that was replaced after dezoom).`);
lines.push(`- Total logged for run b4: **$${total.toFixed(4)}** of the **$45.00** cap.`);
lines.push("");
lines.push("## Canons");
lines.push("");
lines.push("Side sleep day = `day_s2`, night = `night_s1`. Raw last frame was ECC-warped back to canon geometry on the static room, then the b1 sleeping canon was composited outside the feathered cushion zone.");
lines.push("");
lines.push("| canon | source | ECC scale | shift px | cc | room outside zone (max) | feather high-pass ratio | dog (max) | gates |");
lines.push("|---|---|---:|---|---:|---:|---:|---:|---|");
for (const record of canon.records.filter((item) => item.ecc)) {
  lines.push(`| ${record.phase}_sleep_side | ${record.take} raw last | ${fmt(record.ecc.scale, 6)} | (${fmt(record.ecc.shift_x, 2)}, ${fmt(record.ecc.shift_y, 2)}) | ${fmt(record.ecc.cc, 6)} | ${record.room_outside_zone.max} (${record.room_outside_zone.pixels} px) | ${fmt(record.high_pass.gate, 4)} (≤ 1.10) | ${record.dog_untouched.max} | ${JSON.stringify(record.gates)} |`);
}
for (const record of canon.records.filter((item) => item.copied_from)) {
  lines.push(`| ${record.phase} | copied from \`${record.copied_from}\` | - | - | - | - | - | - | copied |`);
}
lines.push("");
lines.push("Files: `out/base-pack/b4/canon/day_sleep_side.png`, `night_sleep_side.png`, `day_rest.png`, `day_window.png`, `night_rest.png`. 3x crops: `out/base-pack/b4/review/crops/*_canon_3x.jpg`.");
lines.push("");
lines.push("## Prompt library");
lines.push("");
lines.push("- Added tail `idle_noviewer@1` = idle@1 without the \"keeps looking at the viewer\" sentence.");
lines.push("- Transitions and episodes/stories use `shared@3` (no \"subtle\", no \"keeps looking\"). Night adds `night@1`.");
lines.push("- Added `story` type for the two one-way 12 s E-clips; `episode` stays loop-only.");
lines.push("- `MK-S-32` and `MK-S-39` keep their v1 no-last-frame records in history. The new v2 uses the new side-sleep canons and is the only take used by the bookend/review; no `side-sleep-seedance` processed clip is used.");
lines.push("- Lint: **0 errors, 0 warnings** on all 16 entries.");
lines.push("");
lines.push("### Full prompts");
lines.push("");
for (const id of ORDER) {
  const entry = entryById.get(id);
  const version = latestVersion(entry);
  lines.push(`#### ${id} (${typeLabel(entry)} ${entry.duration}s)`);
  lines.push("");
  lines.push(`Start: \`${entry.start}\`  `);
  lines.push(`End: \`${entry.end}\``);
  lines.push("");
  lines.push("```text");
  lines.push(version.full_prompt);
  lines.push("```");
  lines.push("");
  lines.push(`Why: ${version.why}`);
  lines.push("");
}
lines.push("## Generation and post-processing");
lines.push("");
lines.push("- 16 takes, one per ID, all successful on attempt 1. Raw files are under `out/base-pack/b4/seedance/<stamp>/<ID>.mp4` with `.prediction.json` sidecars.");
lines.push("- The new first+last takes came out with a uniform **1.02098–1.02104** ECC scale vs their start canons. Old b1 first+last takes measure 1.0000, so this is a provider/model change, not a prompt issue. To avoid the zoom jump the task forbids, `bookend.mjs --dezoom` fits one ECC affine per clip on the static room and warps it back before gain and ramps. Delivered clips measure 0.999996–1.000040 and pass the ±0.002 gate.");
lines.push("- Per-clip dezoom affine/scale/shift/cc and the constant per-channel gain are saved in `out/base-pack/b4/bookend/verify.json`; dezoom scales are 1.020975–1.021036, cc 0.9978–0.9985.");
lines.push("- Constant per-clip gain against the start canon (one value per channel, clamped 0.8–1.25), then 4-frame ramps to the start and end canons.");
lines.push("");
lines.push("## Per-clip flags");
lines.push("");
lines.push("| ID | type | s | seam in/out Δluma | loop seam | room MAE mean/max | max jerk @ frame | paws outside/contacts (worst r) | below bed | zoom ECC (gate) | ramp added | flags |");
lines.push("|---|---|---:|---|---:|---:|---|---:|---:|---|---:|---|");
for (const id of ORDER) {
  const entry = entryById.get(id);
  const record = postById.get(id);
  const ramp = rampById.get(id);
  if (!record) continue;
  lines.push(`| ${id} | ${entry.type} | ${entry.duration} | ${fmt(record.seam.start_luma, 3)} / ${fmt(record.seam.end_luma, 3)} | ${record.seam.loop_luma == null ? "-" : fmt(record.seam.loop_luma, 3)} | ${fmt(record.room.mae_mean, 3)} / ${fmt(record.room.mae_max, 3)} | ${fmt(record.jerk.max, 3)} @${record.jerk.at_frame} | ${record.contact.outside_columns}/${record.contact.contacts} (${fmt(record.contact.worst_r, 3)}) | ${record.contact.pixels_below_bed} | ${fmt(record.zoom.ecc_scale, 6)} (${record.zoom.pass ? "PASS" : "FAIL"}) | ${ramp ? fmt(ramp.ramp_added_max, 3) : "n/a"} | ${flagsFor(record)} |`);
}
lines.push("");
lines.push("Room MAE is outside dog box `30,660,450,1200` expanded 10 px, sampled on 13 frames per clip. Contact ellipse `(219, 1107.5)` rx `200` ry `95`; `below bed` is y > 1202.5. Zoom is ECC on the delivered clip at frame 4 vs the start canon.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("### Raw takes");
for (const id of ORDER) {
  const entry = entryById.get(id);
  const version = latestVersion(entry);
  const take = (entry.takes || []).filter((item) => Number(item.v) === Number(version.v)).at(-1);
  lines.push(`- ${id}: \`${take.file}\` (run \`${take.run}\`, $${Number(take.cost).toFixed(4)})`);
}
lines.push("");
lines.push("### Processed clips and review");
lines.push("");
lines.push("- Processed clips: `out/base-pack/b4/bookend/clips/<ID>.mp4`");
lines.push("- Review index: `out/base-pack/b4/bookend/review/index.json`");
lines.push("- Review phone loops: `out/base-pack/b4/bookend/review/<ID>_loop_phone.mp4` for loops; `<ID>_transition_phone.mp4` for transitions.");
lines.push("- Review page: `node scripts/review/server.mjs out/base-pack/b4/bookend` then http://127.0.0.1:5178");
lines.push("");
lines.push("### Measurements");
lines.push("");
lines.push("- `out/base-pack/b4/bookend/REPORT.md`, `seams.csv`, `ramps.csv`, `verify.json`, `../bookend.log`");
lines.push("- `out/base-pack/b4/post_metrics.json`, `out/base-pack/b4/post_metrics.csv`");
lines.push("- `out/base-pack/b4/canon_metrics.json`");
lines.push("- `out/base-pack/b4/costs.csv`, `out/base-pack/b4/dry-run.txt`");
lines.push("- Prompt entries: `prompts/library/mikki/<ID>.json` (latest version + take + metrics); `MK-S-32` and `MK-S-39` keep their earlier no-last-frame versions in `versions[]`.");
lines.push("");
lines.push("Stop. No verdicts written.");

await writeFile(path.join(OUT, "BATCH4_REPORT.md"), `${lines.join("\n")}\n`, "utf8");
console.log(`wrote ${toRepoPath(path.join(OUT, "BATCH4_REPORT.md"))}`);
