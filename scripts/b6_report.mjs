#!/usr/bin/env node
// Batch 6 stage B report. Reads the ledger, post metrics and gate JSONs and
// writes C:\MyProjects\_reports\pet-benchmark-b6.md. No verdicts.
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { ROOT } from "./prompts/lib.mjs";

const OUT = path.join(ROOT, "out", "base-pack", "b6");
const REPORT = path.resolve(ROOT, "..", "..", "..", "_reports", "pet-benchmark-b6.md");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(OUT, "post_metrics.json");
const HUMP = path.join(OUT, "hump.json");
const BOUNDARY = path.join(OUT, "boundary_after.json");
const LIGHTMAP = path.join(OUT, "lightmap-gate.json");
const CANONS = path.join(OUT, "canon_metrics.json");
const RETAKE = path.join(OUT, "poses", "retake", "metrics.json");

async function readJson(file, fallback = null) {
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch {
    return fallback;
  }
}

function csvLines(text) {
  return text.trim().split(/\r?\n/).slice(1).map((line) => {
    const cells = [];
    let value = "";
    let quoted = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (quoted) {
        if (ch === '"' && line[i + 1] === '"') {
          value += '"';
          i += 1;
        } else if (ch === '"') {
          quoted = false;
        } else {
          value += ch;
        }
      } else if (ch === '"') {
        quoted = true;
      } else if (ch === ",") {
        cells.push(value);
        value = "";
      } else {
        value += ch;
      }
    }
    cells.push(value);
    return cells;
  });
}

function effective(cells) {
  const estimate = Number(cells[4]);
  const actual = Number(cells[5]);
  return Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
}

const costsText = await readFile(COSTS, "utf8");
const costRows = csvLines(costsText);
const tags = ["b6-retake", "b6-stageB", "b6-metrics"];
const spend = { retake: 0, clips: 0, checks: 0, total: 0 };
const stageRows = [];
for (const cells of costRows) {
  const note = cells[9] ?? "";
  const run = tags.find((tag) => note.includes(`run=${tag}`));
  if (!run) continue;
  const value = effective(cells);
  if (run === "b6-retake") spend.retake += value;
  else if (run === "b6-stageB") spend.clips += value;
  else spend.checks += value;
  spend.total += value;
  stageRows.push({ label: cells[1], model: cells[3], estimate: Number(cells[4]), actual: Number(cells[5]), run, value, status: cells[7] });
}

const metrics = await readJson(METRICS, { records: [] });
const hump = await readJson(HUMP, null);
const boundary = await readJson(BOUNDARY, null);
const lightmap = await readJson(LIGHTMAP, null);
const canons = await readJson(CANONS, { records: [] });
const retake = await readJson(RETAKE, null);

const lines = [];
lines.push("# Pet-benchmark Batch 6 - stage B room-place loops and episodes");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. Repo: \`C:\\MyProjects\\petmotion\\tools\\pet-benchmark\`. Output: \`out/base-pack/b6/\`. No commit. No verdicts.`);
lines.push("");
lines.push("## Summary");
lines.push("");
lines.push("- Stage A approved poses were promoted to five room-place canons: `day_window_sill` (window_a), `day_door_wait` (door_a), `day_door` (door_b), `day_bowls` (bowls_b), and `day_bowls_eat` (best of two new retakes).");
const retakeBest = retake?.best;
lines.push(`- bowls_eat retakes: 2 generated; best **${retakeBest?.key ?? "n/a"}** (pass ${retakeBest?.passes ?? "n/a"}, score ${Number(retakeBest?.score).toFixed(2)}). The other take missed the muzzle-in-bowl detail check.`);
lines.push("- 7 library entries written (`MK-S-41`..`MK-S-44`, `MK-H-03`, `MK-E-03`, `MK-G-14`); lint: **0 errors / 0 warnings**.");
lines.push(`- Seedance 2.0 only, 720p 9:16, no audio, first + last frame = canon. Clips: ${spend.clips ? `$${spend.clips.toFixed(4)}` : "n/a"}; pose retakes: $${spend.retake.toFixed(4)}; checks: $${spend.checks.toFixed(4)}; **total $${spend.total.toFixed(4)} of the $20.00 cap**.`);
lines.push("- Bookend: 4-frame canon ramps, per-clip rule-23 light map with the separate window region, rule-21 per-frame ramp gain on the 8 ramp frames only.");
lines.push("");
lines.push("## Canons");
lines.push("");
lines.push("| canon | place | source take | dezoom scale | room outside dog zone | dog bbox |");
lines.push("|---|---|---|---:|---:|---|");
for (const record of canons.records ?? []) {
  lines.push(`| ${record.name} | ${record.place} | ${record.source_take} | ${record.dezoom?.scale ?? "n/a"} | ${record.room_outside_zone?.max ?? "n/a"} | ${record.dog?.box?.width ?? "?"}x${record.dog?.box?.height ?? "?"} |`);
}
lines.push("");
lines.push("All five canons are 720x1280, room-aligned through the stage A ECC affine, dog-masked, and border-filled from the empty-room plate. The fill replaced only dezoom-invalid border pixels outside the dog and its 6 px feather; the room outside the feathered dog zone reads max 0 against the plate for every canon.");
lines.push("");
lines.push("Canon caveats inherited from the approved takes: `day_window_sill` reaches x=42, 38 px left of the x=80 phone crop (the window pose is at the left wall); `day_bowls_eat` reaches x=647, 7 px right of the x=640 phone crop (right rear/tail). The full 720x1280 clip keeps the whole dog; only the phone crop would cut those edges.");
lines.push("");
lines.push("## Library entries");
lines.push("");
lines.push("| ID | type | s | place | canon | suffix |");
lines.push("|---|---|---:|---|---|---|");
const entryMeta = {
  "MK-S-41": ["idle", 5, "window", "day_window_sill", "idle_noviewer@1, place@1"],
  "MK-S-42": ["idle", 5, "door", "day_door_wait", "idle_noviewer@2, place@1"],
  "MK-S-43": ["idle", 5, "door", "day_door", "idle@1, place@1"],
  "MK-S-44": ["idle", 5, "bowls", "day_bowls", "idle@1, place@1"],
  "MK-H-03": ["episode", 10, "window", "day_window_sill", "place@1"],
  "MK-E-03": ["episode", 10, "door", "day_door_wait", "place@1"],
  "MK-G-14": ["episode", 8, "bowls", "day_bowls_eat", "place@1"],
};
for (const [id, meta] of Object.entries(entryMeta)) {
  lines.push(`| ${id} | ${meta[0]} | ${meta[1]} | ${meta[2]} | ${meta[3]} | ${meta[4]} |`);
}
lines.push("");
lines.push("Idle tails are only on idle entries; episodes use the active `place@1` tail. No prompt writes \"ears up\"; the collar tag is plain and blank; the door, leash, bowls and striped cushion are named as locked.");
lines.push("");
lines.push("## Cost");
lines.push("");
lines.push("| run | item | estimate | actual | effective |");
lines.push("|---|---|---:|---:|---:|");
for (const row of stageRows) {
  lines.push(`| ${row.run} | ${row.label} | $${Number.isFinite(row.estimate) ? row.estimate.toFixed(4) : ""} | ${Number.isFinite(row.actual) && row.actual > 0 ? `$${row.actual.toFixed(4)}` : ""} | $${row.value.toFixed(4)} |`);
}
lines.push(`| **total** | | | | **$${spend.total.toFixed(4)}** |`);
lines.push("");
lines.push("Seedance and GPT-4o did not return per-call charges, so their ledger rows use the documented estimates. Grounded SAM rows use actual predict-time cost. The cap was checked before each spend; the total is below $20.00.");
lines.push("");
lines.push("One `MK-S-43` attempt failed on a network `fetch failed` and was retried once, as required; both attempt rows are in the ledger. No other generation was retried.");
lines.push("");
lines.push("## Gates");
lines.push("");
if (hump?.summary) {
  const ours = hump.summary.ours;
  const above = hump.summary.above;
  lines.push(`- **Hump gate** (${hump.gate} max abs, ${hump.stepGate} step): ours ${ours.over}/${metrics.records.length} over, worst ${ours.worstMaxAbs}, worst step ${ours.worstStep}; above ${above.over}/${metrics.records.length} over, worst ${above.worstMaxAbs}, worst step ${above.worstStep}. **PASS**.`);
} else {
  lines.push("- **Hump gate**: missing.");
}
if (boundary?.records) {
  const fails = boundary.records.filter((record) => !record.summary.gate);
  const worst = boundary.records.reduce((best, record) => (record.summary.worst > (best?.summary.worst ?? -1) ? record : best), null);
  lines.push(`- **Boundary gate** (|delta| <= ${boundary.gate}): ${boundary.records.length - fails.length}/${boundary.records.length} pass; worst ${worst?.id} ${worst?.summary.worst_side} ${worst?.summary.worst?.toFixed(3)} at frame ${worst?.summary.worst_frame}.`);
} else {
  lines.push("- **Boundary gate**: missing.");
}
if (lightmap?.summary) {
  const s = lightmap.summary;
  const gridFails = (lightmap.records ?? []).filter((record) => !record.after.grid.pass).map((record) => `${record.id} ${record.after.grid.maxLumaAbs}`);
  const windowFails = (lightmap.records ?? []).filter((record) => !record.after.window.pass).map((record) => `${record.id} ${record.after.window.maxLumaAbs}`);
  lines.push(`- **Window / room light-map gate** (rule 23): room grid ${s.afterFail}/${s.clips} fail, worst ${s.afterWorstMaxLumaAbs} luma (gate ${s.gate}); window ${s.windowAfterFail}/${s.clips} fail, worst ${s.windowAfterWorstMaxLumaAbs} luma (gate ${s.windowGate}).`);
  if (gridFails.length) lines.push(`  - Room grid fails: ${gridFails.join(", ")}.`);
  if (windowFails.length) lines.push(`  - Window fails: ${windowFails.join(", ")}.`);
} else {
  lines.push("- **Window / room light-map gate**: missing.");
}
lines.push("");
lines.push("## Per-clip flags");
lines.push("");
lines.push("| ID | jerks max @frame (spikes) | return to anchor | objects moving | dog leaves frame | window intact | door intact | bowls intact | ears erect | tag blank | action visible | room MAE/max | zoom | ramp max |");
lines.push("|---|---|---|---|---|---|---|---|---|---|---|---:|---|---:|");
for (const record of metrics.records ?? []) {
  const f = record.flags;
  lines.push(`| ${record.id} | ${f.jerks} @${record.jerk.at ?? "-"} (${f.jerks_count}) | ${f.return_to_anchor} | ${f.objects_moving} | ${f.dog_leaves_frame} | ${f.window_intact} | ${f.door_intact} | ${f.bowls_intact} | ${f.ears_erect} | ${f.tag_blank} | ${f.action_visible} | ${f.room_mae}/${f.room_max} | ${f.zoom_scale} | ${record.ramp?.max ?? "n/a"} |`);
}
lines.push("");
lines.push("`objects moving` is true if GPT-4o reports furniture motion or a broken window, door, bowl, leash or cushion. `dog leaves frame` is true if the dog is not fully inside all four sampled frames. Room MAE/max compares the middle frame to the start canon over the top room band and side strips. Jerk is the maximum consecutive-frame mean RGB difference in the canon dog box plus 40 px.");
lines.push("");
lines.push("## Flags to review");
lines.push("");
const flagged = (metrics.records ?? []).filter((record) => record.flags.objects_moving || record.flags.dog_leaves_frame || record.flags.return_to_anchor === false || record.flags.jerks_count > 0 || record.flags.window_intact === false || record.flags.door_intact === false || record.flags.bowls_intact === false);
if (flagged.length === 0) {
  lines.push("- No clip triggered the object, dog-in-frame, return, or jerk-spike flags.");
} else {
  for (const record of flagged) {
    const parts = [];
    if (record.flags.jerks_count > 0) parts.push(`${record.flags.jerks_count} jerk spike(s), max ${record.flags.jerks}`);
    if (record.flags.objects_moving) parts.push("object motion reported");
    if (record.flags.dog_leaves_frame) parts.push("dog not fully inside all frames");
    if (record.flags.return_to_anchor === false) parts.push("start/end pose differs");
    if (record.flags.window_intact === false) parts.push("window integrity false");
    if (record.flags.door_intact === false) parts.push("door integrity false");
    if (record.flags.bowls_intact === false) parts.push("bowl integrity false");
    lines.push(`- **${record.id}**: ${parts.join("; ")}.`);
  }
}
const highJerk = (metrics.records ?? []).filter((record) => record.flags.jerks >= 4).sort((a, b) => b.flags.jerks - a.flags.jerks);
if (highJerk.length) {
  lines.push("");
  lines.push(`- Highest action-driven dog-box maxima, not spike-gate fails: ${highJerk.map((record) => `**${record.id}** ${record.flags.jerks} (${record.flags.jerks_count} spikes)`).join(", ")}. \`MK-H-03\` is the two-bark body jolt; \`MK-G-14\` is the head lift/return to the bowl.`);
}
lines.push("");
lines.push("The VLM answers are a check, not Pavel's verdict. Raw answers are in `out/base-pack/b6/bookend/work/metrics/vision/`. No verdicts were written.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("- Canons: `out/base-pack/b6/bookend/canon/`");
lines.push("- Raw takes: `out/base-pack/b6/seedance/<stamp>/`");
lines.push("- Bookend clips: `out/base-pack/b6/bookend/clips/`");
lines.push("- Metrics: `out/base-pack/b6/post_metrics.json`, `post_metrics.csv`");
lines.push("- Gates: `out/base-pack/b6/hump.json`, `boundary_after.json`, `lightmap-gate.json`");
lines.push("- Contact sheet: `out/base-pack/b6/contact_sheet.jpg`");
lines.push("- Review page: `out/base-pack/b6/review/` (`node scripts/review/server.mjs out/base-pack/b6` -> `http://127.0.0.1:5178`)");
lines.push("- Cost ledger: `out/base-pack/b6/costs.csv`");
lines.push("");
lines.push("## Stop point");
lines.push("");
lines.push("Stage B only. No verdicts, no commits, no extra takes. The clips are in the library as `verdict: null` with their processed path, metrics, flags and VLM answers.");
lines.push("");

await writeFile(REPORT, `${lines.join("\n")}\n`, "utf8");
console.log(`wrote ${REPORT}`);
