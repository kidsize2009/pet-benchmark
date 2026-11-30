#!/usr/bin/env node
import path from "node:path";
import {
  ROOT,
  TYPE_DEFAULTS,
  exists,
  latestVersion,
  loadEntries,
  loadSuffixes,
  readEntryFile,
  resolveRepoPath,
} from "./lib.mjs";

const HELP = `Usage: node scripts/prompts/lint.mjs [entry.json ...] [--all]

Checks the latest prompt version of each entry: required shared tail, idle@1 only
on idle, forbidden people/body-part words, duration range, start/end files, and
start == end for idle/episode/night. Exits non-zero on errors.
`;

const args = process.argv.slice(2);
if (args.includes("--help") || args.includes("-h")) {
  process.stdout.write(HELP);
  process.exit(0);
}

const suffixes = await loadSuffixes();
const files = args.includes("--all") || args.length === 0
  ? (await loadEntries()).map(({ file }) => file)
  : args.filter((arg) => !arg.startsWith("--")).map((arg) => path.resolve(arg));

if (files.length === 0) {
  console.error("No entries selected.");
  process.exit(2);
}

const errors = [];
const warnings = [];

function err(entry, message) {
  errors.push(`${entry.id || path.basename(entry.__file)}: ${message}`);
}

function warn(entry, message) {
  warnings.push(`${entry.id || path.basename(entry.__file)}: ${message}`);
}

function forbiddenLeg(text) {
  const matches = [...text.matchAll(/\blegs?\b/gi)];
  for (const match of matches) {
    const before = text.slice(Math.max(0, match.index - 24), match.index).toLowerCase();
    if (/\b(hind|front|four|its|dog's|dog’s|paw|paws)\s*$/.test(before)) continue;
    return true;
  }
  return false;
}

for (const file of files) {
  let entry;
  try {
    entry = await readEntryFile(file);
  } catch (error) {
    errors.push(`${file}: cannot read (${error.message})`);
    continue;
  }
  entry.__file = file;
  const type = String(entry.type || "");
  const template = TYPE_DEFAULTS[type];
  if (!template) {
    err(entry, `unknown type "${entry.type}"`);
    continue;
  }

  const duration = Number(entry.duration);
  if (!Number.isFinite(duration)) {
    err(entry, "duration is not a number");
  } else if (type === "episode" && (duration < 10 || duration > 15)) {
    err(entry, `episode duration ${duration}s is outside 10-15 s`);
  } else if (type === "enter" && (duration < 4 || duration > 8)) {
    err(entry, `enter duration ${duration}s is outside 4-8 s`);
  } else if (type !== "episode" && type !== "enter" && (duration < 4 || duration > 6)) {
    err(entry, `${type} duration ${duration}s is outside 4-6 s`);
  }

  const latest = latestVersion(entry);
  if (!latest) {
    err(entry, "no versions");
    continue;
  }
  const prompt = String(latest.full_prompt || "");
  const suffixIds = Array.isArray(latest.suffix_ids) ? latest.suffix_ids : [];
  const place = String(entry.place || "cushion");
  const isPavel = entry.source === "pavel";

  if (!isPavel) {
    const tailIds = ["shared@3", "paws_free@1", "place@1", "exit@1", "enter@1"];
    const tails = suffixIds.filter((id) => tailIds.includes(id));
    if (tails.length !== 1) {
      err(entry, `latest version v${latest.v} must use exactly one tail (${tailIds.join(", ")}); found ${tails.length}`);
    } else {
      const tail = tails[0];
      if (type === "exit" && tail !== "exit@1") {
        err(entry, `exit entry must use exit@1, not ${tail}`);
      } else if (type === "enter" && tail !== "enter@1") {
        err(entry, `enter entry must use enter@1, not ${tail}`);
      } else if (type !== "exit" && type !== "enter" && place !== "cushion" && tail !== "place@1") {
        err(entry, `place "${place}" must use place@1, not ${tail}`);
      } else if (type !== "exit" && type !== "enter" && place === "cushion" && tail !== "shared@3" && tail !== "paws_free@1") {
        err(entry, `cushion entry must use shared@3 or paws_free@1, not ${tail}`);
      }
    }
    if (!/static tripod shot/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing "Static tripod shot."`);
    }
    if (!/remain completely frozen, rigid, and locked in position/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing the positive stillness sentence`);
    }
    if (type !== "enter" && !/first (image pose|frame)/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing a first-frame/start-pose sentence`);
    }
    if (type !== "exit" && !/(last image pose|final frame)/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing a last-frame/end-pose sentence`);
    }
  }

  const hasIdle = suffixIds.includes("idle@1");
  if (hasIdle && type !== "idle") {
    err(entry, `idle@1 is only allowed on idle, not ${type}`);
  }
  if (type === "idle" && !hasIdle) {
    err(entry, "idle entry must use idle@1");
  }
  if (type === "idle") {
    if (!/subtle, natural motion:/i.test(prompt)) err(entry, "idle prompt is missing the idle@1 motion text");
    if (!/keeps looking at the viewer/i.test(prompt)) err(entry, "idle prompt is missing the idle@1 viewer text");
  }

  const forbidden = /\b(human|humans|person|persons|people|someone|man|woman|men|women|hands?|shoulders?)\b/i;
  if (forbidden.test(prompt)) err(entry, `latest version contains a forbidden people/body-part word`);
  if (forbiddenLeg(prompt)) err(entry, "latest version contains an unexplained \"leg/legs\"");
  if (/from\s+off[\s-]?screen/i.test(prompt)) err(entry, "latest version uses \"from off-screen\"");

  if (template.loop) {
    if (String(entry.start || "").replaceAll("\\", "/") !== String(entry.end || "").replaceAll("\\", "/")) {
      err(entry, `${type} start must equal end`);
    }
  } else if (String(entry.start || "").replaceAll("\\", "/") === String(entry.end || "").replaceAll("\\", "/")) {
    err(entry, `${type} start must differ from end`);
  }

  for (const key of ["start", "end"]) {
    const value = entry[key];
    if (!value) {
      err(entry, `missing ${key}`);
      continue;
    }
    if (!(await exists(resolveRepoPath(value)))) err(entry, `${key} file not found: ${value}`);
  }

  if (entry.registry_new && !entry.registry) warn(entry, "registry_new is set but registry is null");
  if (latest.date && latest.date < "2026-11-29" && suffixIds.includes("shared@3")) {
    warn(entry, "shared@3 is back-dated before 2026-11-29");
  }
}

const checked = files.length;
for (const item of warnings) console.log(`WARN  ${item}`);
for (const item of errors) console.log(`ERROR ${item}`);
console.log(`Checked ${checked} entr${checked === 1 ? "y" : "ies"}: ${errors.length} error(s), ${warnings.length} warning(s).`);
if (errors.length) process.exit(1);
