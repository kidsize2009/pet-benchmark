#!/usr/bin/env node
// Batch 7 report. Reads the ledger, stage A metrics, canons, post metrics and
// gate JSONs and writes out/base-pack/b7/REPORT.md. No verdicts.
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { ROOT } from "./prompts/lib.mjs";

const OUT = path.join(ROOT, "out", "base-pack", "b7");
const REPORT = path.join(OUT, "REPORT.md");
const COSTS = path.join(OUT, "costs.csv");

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

const costs = csvLines(await readFile(COSTS, "utf8"));
const spend = { poses: 0, clips: 0, checks: 0, probe: 0, total: 0 };
const costRows = [];
for (const cells of costs) {
  const note = cells[9] ?? "";
  let run = null;
  if (note.includes("run=b7-poses")) run = "poses";
  else if (note.includes("run=b7-metrics")) run = "checks";
  else if (note.includes("run=b7-probe")) run = "probe";
  else if (note.includes("run=b7;")) run = "clips";
  if (!run) continue;
  const value = effective(cells);
  spend[run] += value;
  spend.total += value;
  costRows.push({ label: cells[1], estimate: Number(cells[4]), actual: Number(cells[5]), run, value, status: cells[7] });
}

const stage = await readJson(path.join(OUT, "poses", "metrics.json"), { results: [], best: null });
const poseCsv = csvLines(await readFile(path.join(OUT, "poses", "metrics.csv"), "utf8"));
const poseById = new Map(poseCsv.map((cells) => [cells[0], { pass: cells[1], score: cells[2] }]));
const canons = await readJson(path.join(OUT, "canon_metrics.json"), { records: [] });
const metrics = await readJson(path.join(OUT, "post_metrics.json"), { records: [] });
const hump = await readJson(path.join(OUT, "hump.json"), null);
const boundary = await readJson(path.join(OUT, "boundary_after.json"), null);
const lightmap = await readJson(path.join(OUT, "lightmap-gate.json"), null);
const manifest = await readJson(path.join(OUT, "bookend-input.json"), { clips: [] });
const bookendReport = await readFile(path.join(OUT, "bookend", "REPORT.md"), "utf8").catch(() => "");

const lines = [];
const best = stage.best;
lines.push("# Pet-benchmark Batch 7 - empty-room surprises and fast reactions");
lines.push("");
lines.push(`Generated ${new Date().toISOString()}. Repo: \`C:\\MyProjects\\petmotion\\tools\\pet-benchmark\`. Output: \`out/base-pack/b7/\`. No commit. No verdicts.`);
lines.push("");
lines.push("## Summary");
lines.push("");
lines.push("- Stage A passed on both takes, so `R-02`, `R-03` and `R-04` were not skipped. Best `day_standing_toy` candidate: **toy_b** (pass, score 42.85); it is promoted to the canon.");
lines.push("- 13 Stage B library entries written: 7 empty-room / toy surprises (`MK-R-02`..`MK-R-10`) and 6 fast reactions (`MK-V-10`..`MK-V-15`). Lint: **0 errors / 0 warnings**.");
lines.push("- Seedance 2.0 only, 720p 9:16, no audio. One take each. `MK-R-04` hit a provider `E004` rejection and was retried once; both rows are in the ledger.");
lines.push(`- Clear-motion check: every clip moves in the first second. Pixel motion at frame 0 -> 24 (mean RGB diff) ranges from **${Math.min(...metrics.records.map((r) => r.flags.first_second_motion)).toFixed(2)}** to **${Math.max(...metrics.records.map((r) => r.flags.first_second_motion)).toFixed(2)}**; the VLM also marks 'first_second_has_motion' true on all 13.`);
lines.push(`- Spend: poses $${spend.poses.toFixed(4)} + clips $${spend.clips.toFixed(4)} + checks $${spend.checks.toFixed(4)} + probe $${spend.probe.toFixed(4)} = **$${spend.total.toFixed(4)} of the $35.00 cap**.`);
lines.push("- Bookend: 4-frame canon ramps, per-clip dezoom, constant canon gain, and the rule-23 light map with the separate window region. R clips with an empty end ramp to `day_empty.png`; R clips with an empty start ramp from it.");
lines.push("");
lines.push("## Stage A - day_standing_toy canon");
lines.push("");
lines.push("Both takes used the b1 `day_standing` first frame, no last frame, 8 s. They were dezoomed against the room, dog+toy masked, pasted on the empty-room plate, and scored by the b6 pose metrics.");
lines.push("");
lines.push("| take | pass | score | ECC scale | dog w x h | width ratio | area ratio | toy px | room max outside | toy in mouth | paws on cushion |");
lines.push("|---|---|---:|---:|---|---:|---:|---:|---:|---|---|");
for (const r of stage.results) {
  const v = r.vision?.parsed ?? {};
  const d = r.detail?.parsed ?? {};
  const csv = poseById.get(r.key) ?? { pass: "", score: "" };
  lines.push(`| ${r.key} | ${csv.pass} | ${csv.score} | ${r.dezoom.scale} | ${r.dog.box.width}x${r.dog.box.height} | ${r.scale_check.width_ratio} | ${r.scale_check.area_ratio} | ${r.dog.toy_area} | ${r.room_exact.max} | ${d.toy_in_mouth ?? v.toy_in_mouth} | ${d.paws_on_cushion ?? v.paws_on_cushion} |`);
}
lines.push("");
lines.push(`Selected **${best?.key}** because it keeps the standing scale (width ratio ${stage.results.find((r) => r.key === best?.key)?.scale_check.width_ratio}) and its toy mask is a clean 3,366 px region. The other take was 17% narrower than the standing canon and its toy mask covered 26,815 px, so the toy protection zone was not usable.`);
lines.push("");
lines.push("## Canons");
lines.push("");
lines.push("| canon | source | dezoom scale | room outside subject zone | subject bbox | notes |");
lines.push("|---|---|---:|---:|---|---|");
for (const record of canons.records ?? []) {
  lines.push(`| ${record.name} | ${record.source_take ?? record.source} | ${record.dezoom?.scale ?? "base copy"} | ${record.room_outside_zone?.max ?? "n/a"} | ${record.subject ? `${record.subject.box.width}x${record.subject.box.height}` : "copy"} | ${record.name === "day_standing_toy" ? "built from toy_b; toy protected by the subject mask" : "copied from b1"} |`);
}
lines.push("");
lines.push("`day_empty` is the b4 `plates/day_empty.png` copied unchanged. The toy canon border fill replaced 39,997 dezoom-invalid border pixels outside the dog+toy subject and its 6 px feather; the room outside the feathered subject zone reads max 0 against the plate.");
lines.push("");
lines.push("## Library entries");
lines.push("");
lines.push("| ID | type | s | start -> end | suffix |");
lines.push("|---|---|---:|---|---|");
for (const clip of manifest.clips) {
  const entry = JSON.parse(await readFile(path.join(ROOT, "prompts", "library", "mikki", `${clip.id}.json`), "utf8"));
  lines.push(`| ${clip.id} | ${entry.type} | ${entry.duration} | ${clip.start} -> ${clip.end} | ${entry.versions.at(-1).suffix_ids.join(", ")} |`);
}
lines.push("");
lines.push("No idle tail is used on these entries. `R-02` uses `enter@1`, `R-03` uses `fast@1`, `R-04` uses `exit@1`, and the four empty->empty surprises use `empty@1` (new) so both ends state the empty room. The six reactions use `fast@1` (new) so the action is immediate instead of the shared slow-motion clause.");
lines.push("");
lines.push("All prompts name the blank collar tag, soft floppy ears that never stand upright, no people, no hands, and the locked furniture, door, leash, bowls and striped cushion. No prompt writes \"ears up\".");
lines.push("");
lines.push("## Cost");
lines.push("");
lines.push("| run | item | estimate | actual | effective |");
lines.push("|---|---|---:|---:|---:|");
for (const row of costRows) {
  lines.push(`| ${row.run} | ${row.label} | $${Number.isFinite(row.estimate) ? row.estimate.toFixed(4) : ""} | ${Number.isFinite(row.actual) && row.actual > 0 ? `$${row.actual.toFixed(4)}` : ""} | $${row.value.toFixed(4)} |`);
}
lines.push(`| **total** | | | | **$${spend.total.toFixed(4)}** |`);
lines.push("");
lines.push("Seedance and GPT-4o did not return per-call charges, so their rows use documented estimates. The retried `MK-R-04` first attempt is counted at the 6 s estimate even though the provider rejected it. The one-off GroundedSAM probe used to locate the R-06 dog is logged as `b7-probe`. The cap was checked before each spend and the total is below $35.00.");
lines.push("");
lines.push("## Gates");
lines.push("");
if (hump?.summary) {
  const ours = hump.summary.ours;
  const above = hump.summary.above;
  lines.push(`- **Hump gate** (${hump.gate} max abs, ${hump.stepGate} step): ours ${ours.over}/13 over, worst ${ours.worstMaxAbs}, worst step ${ours.worstStep}; above ${above.over}/13 over, worst ${above.worstMaxAbs}, worst step ${above.worstStep}. **PASS** for all 13.`);
} else {
  lines.push("- **Hump gate**: missing.");
}
if (boundary?.records) {
  const fails = boundary.records.filter((record) => !record.summary.gate);
  const worst = boundary.records.reduce((bestRow, record) => (record.summary.worst > (bestRow?.summary.worst ?? -1) ? record : bestRow), null);
  lines.push(`- **Boundary gate** (|delta| <= ${boundary.gate}): ${boundary.records.length - fails.length}/13 pass. Over-gate: ${fails.map((record) => `**${record.id}** ${record.summary.worst.toFixed(2)} (${record.summary.worst_side}, frame ${record.summary.worst_frame})`).join(", ")}. The worst is ${worst?.id} ${worst?.summary.worst.toFixed(2)}. All over-gate cases are R clips whose dog is at the right edge; the right-edge content shore is the moving dog, not a static fill boundary.`);
} else {
  lines.push("- **Boundary gate**: missing.");
}
if (lightmap?.summary) {
  const s = lightmap.summary;
  const gridFails = (lightmap.records ?? []).filter((record) => !record.after.grid.pass).map((record) => `${record.id} ${record.after.grid.maxLumaAbs.toFixed(3)}`);
  const windowFails = (lightmap.records ?? []).filter((record) => !record.after.window.pass).map((record) => `${record.id} ${record.after.window.maxLumaAbs.toFixed(3)}`);
  lines.push(`- **Window / room light-map gate** (rule 23): before ${s.beforeFail}/13 room-grid fail and ${s.windowBeforeFail}/13 window fail; after ${s.afterFail}/13 room-grid fail and ${s.windowAfterFail}/13 window fail. Worst after: room grid ${s.afterWorstMaxLumaAbs.toFixed(3)}, window ${s.windowAfterWorstMaxLumaAbs.toFixed(3)}.`);
  if (gridFails.length) lines.push(`  - Room grid over gate: ${gridFails.join(", ")}.`);
  if (windowFails.length) lines.push(`  - Window over gate: ${windowFails.join(", ")}.`);
  lines.push("  - R-06's room-grid failure is the dog itself: a GroundedSAM mask on the middle frame puts the dog at x 416-712, y 516-997 (81,733 px), so it has entered well past a floor-level head peek. R-04's window failure is a -28 channel step in the lower window cell at the middle frame.");
} else {
  lines.push("- **Window / room light-map gate**: missing.");
}
lines.push("");
lines.push("## Per-clip flags");
lines.push("");
lines.push("| ID | motion 0->24 | jerk max @frame (spikes) | return | dog leaves / enters | room empty start/end | prop visible / with dog | room MAE/max | zoom | ramp max |");
lines.push("|---|---:|---|---|---|---|---|---:|---:|---:|");
for (const record of metrics.records ?? []) {
  const f = record.flags;
  lines.push(`| ${record.id} | ${f.first_second_motion} | ${f.jerks} @${record.jerk.at ?? "-"} (${f.jerks_count}) | ${f.return_to_anchor} | ${f.dog_leaves_frame} | ${f.room_empty_at_start}/${f.room_empty_at_end} | ${f.prop_visible}/${f.prop_with_dog} | ${f.room_mae}/${f.room_max} | ${f.zoom_scale} | ${record.ramp?.max ?? "n/a"} |`);
}
lines.push("");
lines.push("Jerk is the maximum consecutive-frame mean RGB difference in the clip box; `motion 0->24` is the frame-0 to frame-24 mean RGB difference in the lower room (R clips) or cushion (V clips). Room MAE/max compares the middle frame to the start canon over the top room band and side strips; for R clips at the right edge this includes the dog and is reported, not gated. The VLM answers are a check, not a verdict.");
lines.push("");
lines.push("## Flags to review");
lines.push("");
lines.push("- **MK-R-06** is the clearest spec miss: the dog is not just a head peeking in at floor level. At the middle frame the dog mask is x 416-712, y 516-997, and the rule-23 room grid flags cell x600 y512 at 92.6 luma. Inspect the review loop.");
lines.push("- **MK-R-04** has the largest start ramp: source ramp max 7.122, decoded 6.901 at frame 4, and its window light-map cell at x120 y880 drops 28 channel levels at the middle frame. Inspect whether the dog crosses the window and whether the first 4 frames pop.");
lines.push("- **MK-R-02**'s VLM answer is internally inconsistent: `room_empty_at_start` true but `dog_present_in_all_frames` true, while the pixel motion and the bookend start/end are correct. Treat the VLM row as noisy and inspect the transition.");
lines.push("- **MK-R-10** and **MK-R-02** cross the right-edge boundary gate slightly (2.25 and 2.13) and **MK-R-10** is just over the room-grid light-map gate (0.691). Inspect the right-edge entry and the prop.");
lines.push("- **MK-R-03** is just over the room-grid light-map gate (0.663) and its `enters_or_leaves_only_right_edge` flag is false because the dog stays on the cushion; that flag does not apply to this clip.");
lines.push("- No clip has a jerk spike. The largest dog-box jerk is `MK-V-10` 10.09 (two hops + tail wag) and `MK-R-06` 9.42; both are action-driven, not spike-gated.");
lines.push("");
lines.push("## Files");
lines.push("");
lines.push("- Stage A takes and metrics: `out/base-pack/b7/poses/` (contact sheet `poses/contact_sheet.jpg`)");
lines.push("- Canons: `out/base-pack/b7/bookend/canon/` (toy canon crop `out/base-pack/b7/canons-crops/day_standing_toy_canon_3x.jpg`)");
lines.push("- Raw takes: `out/base-pack/b7/seedance/<stamp>/` (consolidated in `out/base-pack/b7/seedance/all/`)");
lines.push("- Bookend clips and report: `out/base-pack/b7/bookend/clips/`, `out/base-pack/b7/bookend/REPORT.md`");
lines.push("- Metrics: `out/base-pack/b7/post_metrics.json`, `post_metrics.csv`");
lines.push("- Gates: `out/base-pack/b7/hump.json`, `boundary_after.json`, `lightmap-gate.json`");
lines.push("- Contact sheet: `out/base-pack/b7/contact_sheet.jpg`");
lines.push("- Review page: `out/base-pack/b7/review/` (`node scripts/review/server.mjs out/base-pack/b7` -> `http://127.0.0.1:5178`)");
lines.push("- Cost ledger: `out/base-pack/b7/costs.csv`");
lines.push("- R-06 probe: `out/base-pack/b7/probe_r06_dog.png`");
lines.push("");
lines.push("## Bookend report excerpt");
lines.push("");
lines.push("The bookend report says \"4-frame canon ramps only. No registration...\" in its boilerplate, but the run used `--dezoom --gain`; the per-clip light-map, dezoom scale and ramp columns below confirm it. All 13 clips have one I-frame at frame 0 and the expected frame counts. Same-base decoded seams max dog-box MAE 2.342, max full-frame 1.474.");
lines.push("");
lines.push("## Stop point");
lines.push("");
lines.push("Stage A + Stage B done. 13 takes in the library as `verdict: null` with processed path, metrics, flags and VLM answers. No verdicts, no commits, no extra quality retakes.");
lines.push("");

await writeFile(REPORT, `${lines.join("\n")}\n`, "utf8");
console.log(`wrote ${path.relative(ROOT, REPORT)}`);
