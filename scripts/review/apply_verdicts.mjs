#!/usr/bin/env node
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { isAccepted, loadEntries, writeEntryFile } from "../prompts/lib.mjs";

const VERDICTS = ["годен", "брак", "с оговоркой"];
const DEFECTS = [
  "шов/скачок",
  "голова",
  "хвост",
  "лапы",
  "фон плывёт",
  "цвет мигает",
  "предмет пропал/появился из воздуха",
  "мебель изменилась",
  "другой персонаж",
  "надпись на жетоне",
  "свет/ночь",
];

function usage() {
  return "Usage: node scripts/review/apply_verdicts.mjs <run-folder>\n";
}

const runArg = process.argv[2];
if (!runArg || runArg === "--help" || runArg === "-h") {
  process.stdout.write(usage());
  process.exit(runArg ? 0 : 2);
}

const runDir = path.resolve(runArg);
const reviewDir = path.join(runDir, "review");
const indexPath = path.join(reviewDir, "index.json");
const verdictsPath = path.join(reviewDir, "verdicts.json");
const summaryPath = path.join(reviewDir, "summary.md");

let index;
try {
  index = JSON.parse(await readFile(indexPath, "utf8"));
} catch {
  process.stderr.write(`Cannot read ${indexPath}. Run build_review first.\n`);
  process.exit(1);
}

let records = [];
try {
  const parsed = JSON.parse(await readFile(verdictsPath, "utf8"));
  records = Array.isArray(parsed?.records) ? parsed.records : [];
} catch {
  records = [];
}

async function shaOf(filePath) {
  try {
    return createHash("sha256").update(await readFile(filePath)).digest("hex");
  } catch {
    return null;
  }
}

function latest(list) {
  return list
    .slice()
    .sort((a, b) => String(b.timestamp || "").localeCompare(String(a.timestamp || "")))[0] || null;
}

function esc(value) {
  return String(value ?? "").replaceAll("|", "\\|").replaceAll("\n", " ");
}

function latestFor(records, clip) {
  return latest(records.filter((record) => record.clip === clip));
}

function takeClips(take) {
  const run = String(take.run || "");
  const slash = run.indexOf("/");
  const candidates = [slash >= 0 ? run.slice(slash + 1) : run];
  if (take.file) candidates.push(path.basename(String(take.file), path.extname(String(take.file))));
  if (run) candidates.push(path.basename(run));
  return [...new Set(candidates.filter(Boolean))];
}

function findTakeRecords(records, take) {
  for (const clip of takeClips(take)) {
    const current = latestFor(records, clip);
    const raw = latestFor(records, `${clip}__raw`);
    if (current || raw) return { clip, current, raw };
  }
  return null;
}

async function applyToLibrary(records, runName) {
  const entries = await loadEntries();
  let entriesUpdated = 0;
  let takesUpdated = 0;
  for (const { file, entry } of entries) {
    let changed = false;
    let entryVerdict = null;
    for (const take of entry.takes || []) {
      const match = findTakeRecords(records, take);
      if (!match) continue;
      const { current, raw } = match;
      const effective = current || raw;
      const before = JSON.stringify(take);
      if (effective) {
        take.verdict = effective.verdict;
        take.defects = [...(effective.defects || [])];
        const keepCushion = /cushion rotated/i.test(take.note || "") && !/cushion rotated/i.test(effective.comment || "");
        take.note = `${effective.comment || take.note || ""}${keepCushion ? " cushion rotated." : ""}`.trim();
        take.verdict_at = effective.timestamp || null;
        take.verdict_reviewer = effective.reviewer || null;
        if (!entryVerdict) entryVerdict = effective.verdict;
      }
      if (raw) {
        take.raw_verdict = raw.verdict;
        take.raw_defects = [...(raw.defects || [])];
        take.raw_note = raw.comment || "";
        take.raw_verdict_at = raw.timestamp || null;
      }
      if (JSON.stringify(take) !== before) {
        takesUpdated += 1;
        changed = true;
      }
    }
    if (entryVerdict) {
      const status = isAccepted(entryVerdict) ? "годен" : "брак";
      if (entry.status !== status) {
        entry.status = status;
        changed = true;
      }
    }
    if (changed) {
      await writeEntryFile(file, entry);
      entriesUpdated += 1;
    }
  }
  return { runName, entriesUpdated, takesUpdated };
}

const applied = await applyToLibrary(records, path.basename(runDir));

const rows = [];
for (const clip of index.clips || []) {
  const fileSha = await shaOf(path.resolve(runDir, clip.file));
  const currentSha = fileSha || clip.sha;
  const forClip = records.filter((record) => record.clip === clip.id);
  const current = latest(forClip.filter((record) => record.sha === currentSha));
  const stale = forClip.filter((record) => record.sha !== currentSha);
  rows.push({ clip, currentSha, current, stale });
}

const total = rows.length;
const currentRows = rows.filter((row) => row.current);
const staleRows = rows.filter((row) => !row.current && row.stale.length > 0);
const unseen = rows.filter((row) => !row.current && row.stale.length === 0);
const byVerdict = new Map(VERDICTS.map((verdict) => [verdict, 0]));
for (const row of currentRows) {
  if (byVerdict.has(row.current.verdict)) byVerdict.set(row.current.verdict, byVerdict.get(row.current.verdict) + 1);
}
const byDefect = new Map(DEFECTS.map((defect) => [defect, 0]));
for (const row of currentRows) {
  for (const defect of row.current.defects || []) {
    if (byDefect.has(defect)) byDefect.set(defect, byDefect.get(defect) + 1);
  }
}
const accepted = (byVerdict.get("годен") || 0) + (byVerdict.get("с оговоркой") || 0);

console.log(`Run: ${runDir}`);
console.log(`Clips: ${total} · reviewed: ${currentRows.length} · not seen: ${unseen.length} · stale only: ${staleRows.length}`);
console.log(`Verdicts: ${VERDICTS.map((verdict) => `${verdict} ${byVerdict.get(verdict)}`).join(" · ")}`);
console.log(`Accepted (Pavel: годен / с оговоркой): ${accepted}`);
console.log("Defects:");
for (const [defect, count] of byDefect) {
  if (count > 0) console.log(`  ${defect}: ${count}`);
}
if (![...byDefect.values()].some((count) => count > 0)) console.log("  (none)");

const lines = [];
lines.push(`# Сводка вердиктов — ${index.run || path.basename(runDir)}`);
lines.push("");
lines.push(`Собрано: ${index.generatedAt || "—"}`);
lines.push("");
lines.push(`**Правило: клип считается принятым только при наличии текущего вердикта Pavel («годен» или «годен с оговоркой»). «Брак» и отсутствие вердикта не принимаются.**`);
lines.push("");
lines.push(`- Всего клипов: ${total}`);
lines.push(`- Проверено (текущая версия): ${currentRows.length}`);
lines.push(`- Не просмотрено: ${unseen.length}`);
lines.push(`- Только старый вердикт (предыдущая версия): ${staleRows.length}`);
lines.push(`- Принято: ${accepted}`);
lines.push("");
lines.push(`## По вердиктам`);
lines.push("");
lines.push(`| Вердикт | Клипов |`);
lines.push(`|---|---:|`);
for (const verdict of VERDICTS) lines.push(`| ${verdict} | ${byVerdict.get(verdict)} |`);
lines.push(`| не смотрел | ${unseen.length} |`);
lines.push("");
lines.push(`## По дефектам`);
lines.push("");
lines.push(`| Дефект | Клипов |`);
lines.push(`|---|---:|`);
for (const [defect, count] of byDefect) lines.push(`| ${defect} | ${count} |`);
lines.push("");
lines.push(`## Текущие вердикты`);
lines.push("");
lines.push(`| Клип | Вердикт | Дефекты | Кадр | Комментарий | Проверил | Время | sha |`);
lines.push(`|---|---|---|---:|---|---|---|---|`);
if (currentRows.length === 0) {
  lines.push(`| — | — | — | — | — | — | — | — |`);
} else {
  for (const row of currentRows) {
    const record = row.current;
    lines.push(`| ${esc(row.clip.id)} | ${esc(record.verdict)} | ${esc((record.defects || []).join("; ") || "—")} | ${record.frame ?? "—"} | ${esc(record.comment || "—")} | ${esc(record.reviewer || "—")} | ${esc(record.timestamp || "—")} | ${esc((record.sha || "").slice(0, 10))} |`);
  }
}
lines.push("");
lines.push(`## Старые вердикты (предыдущая версия)`);
lines.push("");
if (staleRows.length === 0) {
  lines.push("Нет.");
} else {
  lines.push(`| Клип | Старый вердикт | Версия (sha) | Время |`);
  lines.push(`|---|---|---|---|`);
  for (const row of staleRows) {
    const record = latest(row.stale);
    lines.push(`| ${esc(row.clip.id)} | ${esc(record.verdict || "—")} | ${esc((record.sha || "").slice(0, 10))} | ${esc(record.timestamp || "—")} |`);
  }
}
lines.push("");
lines.push(`## Не просмотрено`);
lines.push("");
if (unseen.length === 0) {
  lines.push("Нет.");
} else {
  for (const row of unseen) lines.push(`- ${esc(row.clip.id)}`);
}
lines.push("");
lines.push(`_Формат verdicts.json и правила описаны в REVIEW.md._`);
lines.push("");

await writeFile(summaryPath, lines.join("\n"), "utf8");
console.log("");
console.log(`Wrote ${summaryPath}`);
console.log(`Library (${applied.runName}): ${applied.takesUpdated} take(s) updated in ${applied.entriesUpdated} entr${applied.entriesUpdated === 1 ? "y" : "ies"}.`);
