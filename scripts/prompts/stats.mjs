#!/usr/bin/env node
import { writeFile } from "node:fs/promises";
import path from "node:path";
import {
  PROMPTS_DIR,
  STATS_FILE,
  animalFromArgs,
  entryDuration,
  isAccepted,
  loadEntries,
  today,
} from "./lib.mjs";

const animal = animalFromArgs(process.argv.slice(2));
const outFile = animal === "mikki" ? STATS_FILE : path.join(PROMPTS_DIR, `STATS_${animal}.md`);
const entries = (await loadEntries(animal)).map(({ entry }) => entry);

function emptyGroup() {
  return { entries: 0, takes: 0, accepted: 0, acceptedCost: 0, acceptedSeconds: 0, defects: new Map() };
}

const byType = new Map();
const byFamily = new Map();
const overall = emptyGroup();

for (const entry of entries) {
  const type = entry.type || "unknown";
  const family = entry.family || "unknown";
  for (const [map, key] of [[byType, type], [byFamily, family]]) {
    if (!map.has(key)) map.set(key, emptyGroup());
    map.get(key).entries += 1;
  }
  overall.entries += 1;

  for (const take of entry.takes || []) {
    const duration = entryDuration(entry);
    const accepted = isAccepted(take.verdict);
    for (const group of [byType.get(type), byFamily.get(family), overall]) {
      group.takes += 1;
      if (accepted) {
        group.accepted += 1;
        group.acceptedCost += Number(take.cost) || 0;
        group.acceptedSeconds += duration;
      }
      for (const defect of take.defects || []) {
        group.defects.set(defect, (group.defects.get(defect) || 0) + 1);
      }
    }
  }
}

function pct(value, total) {
  return total ? `${((value / total) * 100).toFixed(0)}%` : "—";
}

function money(value) {
  return Number.isFinite(value) ? `$${value.toFixed(2)}` : "—";
}

function costPerSecond(group) {
  return group.acceptedSeconds > 0 ? group.acceptedCost / group.acceptedSeconds : null;
}

function topDefects(group, limit = 3) {
  const list = [...group.defects.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  if (!list.length) return "—";
  return list.slice(0, limit).map(([name, count]) => `${name} (${count})`).join("; ");
}

function table(title, map) {
  const lines = [];
  lines.push(`## ${title}`);
  lines.push("");
  lines.push("| group | entries | takes | accepted | acceptance | $/accepted s | top defects |");
  lines.push("|---|---:|---:|---:|---:|---:|---|");
  const rows = [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  for (const [name, group] of rows) {
    const rate = costPerSecond(group);
    lines.push(`| ${name} | ${group.entries} | ${group.takes} | ${group.accepted} | ${pct(group.accepted, group.takes)} | ${rate == null ? "—" : `$${rate.toFixed(3)}`} | ${topDefects(group)} |`);
  }
  lines.push("");
  return lines;
}

const lines = [];
lines.push("# Prompt library stats");
lines.push("");
lines.push(`Generated: ${today()}`);
lines.push("");
lines.push(`Entries: **${overall.entries}** · takes: **${overall.takes}** · accepted: **${overall.accepted}** (${pct(overall.accepted, overall.takes)}) · cost per accepted second: **${costPerSecond(overall) == null ? "—" : `$${costPerSecond(overall).toFixed(3)}`}**`);
lines.push("");
lines.push("Accepted means Pavel's current `годен` or `с оговоркой`. `тест`, `брак`, `не смотрел` and missing verdicts are not accepted. Cost is the ledger cost (provider-reported when present, otherwise the published estimate).");
lines.push("");
lines.push(...table("By type", byType));
lines.push(...table("By family", byFamily));
lines.push("## Overall");
lines.push("");
lines.push("| takes | accepted | acceptance | accepted cost | accepted seconds | $/accepted s |");
lines.push("|---:|---:|---:|---:|---:|---:|");
lines.push(`| ${overall.takes} | ${overall.accepted} | ${pct(overall.accepted, overall.takes)} | ${money(overall.acceptedCost)} | ${overall.acceptedSeconds.toFixed(1)} | ${costPerSecond(overall) == null ? "—" : `$${costPerSecond(overall).toFixed(3)}`} |`);
lines.push("");
lines.push("_Regenerate with `node scripts/prompts/stats.mjs --animal " + animal + "`._");
lines.push("");

await writeFile(outFile, lines.join("\n"), "utf8");
console.log(`Wrote ${outFile}`);
console.log(`Entries ${overall.entries}, takes ${overall.takes}, accepted ${overall.accepted}`);
