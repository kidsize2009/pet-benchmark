#!/usr/bin/env node
import path from "node:path";
import {
  BREATH_SENTENCE,
  DEFAULT_ANIMAL,
  TYPE_DEFAULTS,
  animalFromArgs,
  exists,
  latestVersion,
  loadAnimal,
  loadEntries,
  loadSuffixes,
  needsBreathRule,
  readEntryFile,
  resolveRepoPath,
} from "./lib.mjs";

const HELP = `Usage: node scripts/prompts/lint.mjs [--animal <id>] [entry.json ...] [--all]

Checks the latest prompt version of each entry: required shared tail, idle@1 only
on idle, forbidden people/body-part words, animal-specific forbidden words and
features from animals/<id>/animal.json, duration range, start/end files, and
start == end for idle/episode/night. Lint warns for NEW entries (date 2026-12-24+)
whose sniff/breath/pant/yawn action misses the rule 26 sentence. Exits non-zero
on errors.
`;

const rawArgs = process.argv.slice(2);
if (rawArgs.includes("--help") || rawArgs.includes("-h")) {
  process.stdout.write(HELP);
  process.exit(0);
}
const allowMissingFiles = rawArgs.includes("--allow-missing-files");
const positional = rawArgs.filter((arg, index) => {
  if (arg.startsWith("--")) return false;
  const prev = rawArgs[index - 1];
  if (prev === "--animal") return false;
  return true;
});
const animalArg = animalFromArgs(rawArgs) || DEFAULT_ANIMAL;

const suffixes = await loadSuffixes();
const files = rawArgs.includes("--all") || positional.length === 0
  ? (await loadEntries(animalArg)).map(({ file }) => file)
  : positional.filter((arg) => !arg.startsWith("--")).map((arg) => path.resolve(arg));

if (files.length === 0) {
  console.error("No entries selected.");
  process.exit(2);
}

const errors = [];
const warnings = [];
const passports = new Map();
async function passportFor(entry) {
  const id = entry.animal || animalArg;
  if (!passports.has(id)) passports.set(id, await loadAnimal(id));
  return passports.get(id);
}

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
    if (/\b(hind|front|back|four|its|his|her|dog's|dogвЂ™s|paw|paws)\s*$/.test(before)) continue;
    return true;
  }
  return false;
}

function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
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
  const passport = await passportFor(entry);
  const rules = passport.speciesRules || {};
  const animalName = passport.identity?.name || entry.animal || "animal";
  const type = String(entry.type || "");
  const template = TYPE_DEFAULTS[type];
  if (!template) {
    err(entry, `unknown type "${entry.type}"`);
    continue;
  }

  const duration = Number(entry.duration);
  if (!Number.isFinite(duration)) {
    err(entry, "duration is not a number");
  } else if (type === "episode" && (duration < 6 || duration > 16)) {
    err(entry, `episode duration ${duration}s is outside 6-16 s`);
  } else if (type === "story" && (duration < 8 || duration > 16)) {
    err(entry, `story duration ${duration}s is outside 8-16 s`);
  } else if (type === "enter" && (duration < 4 || duration > 8)) {
    err(entry, `enter duration ${duration}s is outside 4-8 s`);
  } else if (type === "transition" && (duration < 4 || duration > 8)) {
    err(entry, `transition duration ${duration}s is outside 4-8 s`);
  } else if (type !== "episode" && type !== "story" && type !== "enter" && type !== "transition" && (duration < 4 || duration > 6)) {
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

  const loopTails = new Set(["loop_viewer@1", "loop_calm@1", "loop_floor@1", "loop_floor_viewer@1", "loop_night@1", "loop_window@1", "green_loop@1"]);
  const hasLoopTail = suffixIds.some((id) => loopTails.has(id));
  if (!isPavel) {
    const tailIds = ["shared@3", "paws_free@1", "place@1", "exit@1", "enter@1", "empty@1", "fast@1", "transition_noend@1", "pose_birth@1", "roundtrip@1",
      "loop_viewer@1", "loop_calm@1", "loop_floor@1", "loop_floor_viewer@1", "loop_night@1", "loop_window@1",
      "green_enter@1", "green_loop@1", "green_fast@1"];
    const tails = suffixIds.filter((id) => tailIds.includes(id));
    if (tails.length !== 1) {
      err(entry, `latest version v${latest.v} must use exactly one tail (${tailIds.join(", ")}); found ${tails.length}`);
    } else {
      const tail = tails[0];
      if (type === "exit" && tail !== "exit@1") {
        err(entry, `exit entry must use exit@1, not ${tail}`);
      } else if (type === "enter" && tail !== "enter@1" && tail !== "green_enter@1") {
        err(entry, `enter entry must use enter@1 or green_enter@1, not ${tail}`);
      } else if ((tail === "transition_noend@1" || tail === "pose_birth@1") && (type !== "transition" || !entry.no_last_frame)) {
        err(entry, `${tail} is only for a transition with no_last_frame: true, not ${type}`);
      } else if (type !== "exit" && type !== "enter" && place !== "cushion" && !hasLoopTail && tail !== "place@1" && tail !== "empty@1" && tail !== "pose_birth@1" && tail !== "roundtrip@1") {
        err(entry, `place "${place}" must use place@1, empty@1, roundtrip@1, or a loop tail, not ${tail}`);
      } else if (type !== "exit" && type !== "enter" && place === "cushion" && !hasLoopTail && tail !== "shared@3" && tail !== "paws_free@1" && tail !== "fast@1" && tail !== "transition_noend@1" && tail !== "pose_birth@1" && tail !== "roundtrip@1" && tail !== "green_fast@1") {
        err(entry, `cushion entry must use shared@3, paws_free@1, transition_noend@1, roundtrip@1, green_fast@1, or a loop tail, not ${tail}`);
      }
      if (tail === "roundtrip@1" && !entry.round_trip_cut) {
        err(entry, "roundtrip@1 is only for a cut entry with round_trip_cut: true");
      }
    }
    if (!/static tripod shot/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing "Static tripod shot."`);
    }
    if (!/remains? completely frozen, rigid, and locked in position/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing the positive stillness sentence`);
    }
    if (type !== "enter" && !/first (image pose|frame)/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing a first-frame/start-pose sentence`);
    }
    if (type !== "exit" && !entry.no_last_frame && !/(last image pose|final frame)/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing a last-frame/end-pose sentence`);
    }
    if (entry.no_last_frame && !/first (image pose|frame)/i.test(prompt)) {
      err(entry, `latest version v${latest.v} is missing a first-frame/start-pose sentence`);
    }
  }

  const hasIdle = suffixIds.includes("idle@1");
  const hasIdleNoViewer = suffixIds.includes("idle_noviewer@1");
  const hasIdleNoViewer2 = suffixIds.includes("idle_noviewer@2");
  const hasSleep = suffixIds.includes("sleep@1");
  const idleVariants = [hasIdle, hasIdleNoViewer, hasIdleNoViewer2, hasSleep].filter(Boolean).length;
  if (idleVariants > 0 && type !== "idle") {
    err(entry, "idle@1, idle_noviewer@1, idle_noviewer@2 and sleep@1 are only allowed on idle");
  }
  if (type === "idle" && idleVariants === 0 && !hasLoopTail) {
    err(entry, "idle entry must use idle@1, idle_noviewer@1, idle_noviewer@2, sleep@1, or a loop tail");
  }
  if (idleVariants > 1) {
    err(entry, "idle prompt cannot use more than one idle/sleep tail");
  }
  if (type === "idle") {
    if (!hasLoopTail && !/subtle, natural motion:/i.test(prompt)) err(entry, "idle prompt is missing the idle motion text");
    if (hasIdle && !/keeps looking at the viewer/i.test(prompt)) err(entry, "idle prompt is missing the idle@1 viewer text");
    if ((hasIdleNoViewer || hasIdleNoViewer2) && /keeps looking at the viewer/i.test(prompt)) {
      err(entry, `no-viewer idle prompt must not say the ${passport.identity?.promptNoun || "animal"} keeps looking at the viewer`);
    }
    const sleepingCanon = [entry.start, entry.end].some((value) => /sleep/i.test(path.basename(String(value || ""), path.extname(String(value || "")))));
    const blinkText = prompt.replace(/no blink/gi, "");
    if (hasSleep && !sleepingCanon) err(entry, "sleep@1 requires a sleeping start or end canon");
    if (hasSleep && /\bblink/i.test(blinkText)) err(entry, "sleep@1 prompt must not mention a blink");
  }

  const sentences = prompt
    .split(/(?<=[.!?])\s+/)
    .map((sentence) => sentence.toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim())
    .filter((sentence) => sentence.length >= 10);
  const seen = new Set();
  for (const sentence of sentences) {
    if (seen.has(sentence)) err(entry, `latest version repeats a sentence: "${sentence.slice(0, 90)}"`);
    seen.add(sentence);
  }
  const sleeping = [entry.start, entry.end].some((value) => /sleep/i.test(path.basename(String(value || ""), path.extname(String(value || "")))));
  if (sleeping && /\bblink/i.test(prompt.replace(/no blink/gi, ""))) {
    err(entry, "latest version mentions a blink while the start or end canon is a sleeping pose");
  }

  const forbidden = /\b(human|humans|person|persons|people|someone|man|woman|men|women|hands?|shoulders?)\b/i;
  const negativeOnly = prompt
    .replace(/\bno (?:people|persons|humans)\b/gi, "")
    .replace(/\bno (?:hands|shoulders)\b/gi, "");
  if (forbidden.test(negativeOnly)) err(entry, "latest version contains a forbidden people/body-part word");

  for (const rule of rules.forbiddenFeatureRules || []) {
    if (!rule.pattern) continue;
    const rx = new RegExp(rule.pattern, "i");
    if (!rx.test(prompt)) continue;
    if (rule.historicalAcceptedWarning) {
      const acceptedTake = (entry.takes || []).some((take) => take.verdict === "РіРѕРґРµРЅ" || take.verdict === "СЃ РѕРіРѕРІРѕСЂРєРѕР№");
      if (acceptedTake) warn(entry, rule.historicalAcceptedWarning);
      else err(entry, rule.message || `latest version matches a forbidden feature rule`);
    } else {
      err(entry, rule.message || "latest version matches a forbidden feature rule");
    }
  }

  for (const word of rules.forbiddenWords || []) {
    const rx = new RegExp(`\\b${escapeRegex(word)}\\b`, "i");
    if (rx.test(prompt)) err(entry, `latest version contains the forbidden word "${word}" for ${animalName}`);
  }
  for (const phrase of rules.forbiddenPhrases || []) {
    if (new RegExp(escapeRegex(phrase), "i").test(prompt)) {
      err(entry, `latest version contains the forbidden phrase "${phrase}" for ${animalName}`);
    }
  }

  if (forbiddenLeg(prompt)) err(entry, "latest version contains an unexplained \"leg/legs\"");
  if (/from\s+off[\s-]?screen/i.test(prompt)) err(entry, "latest version uses \"from off-screen\"");

  if (entry.no_last_frame) {
    if (type !== "transition") err(entry, `no_last_frame is only allowed on transition`);
    if (entry.end) err(entry, `no_last_frame entry must have end: null`);
  } else if (template.loop) {
    if (String(entry.start || "").replaceAll("\\", "/") !== String(entry.end || "").replaceAll("\\", "/")) {
      err(entry, `${type} start must equal end`);
    }
  } else if (String(entry.start || "").replaceAll("\\", "/") === String(entry.end || "").replaceAll("\\", "/")) {
    err(entry, `${type} start must differ from end`);
  }

  for (const key of ["start", "end"]) {
    if (key === "end" && entry.no_last_frame) continue;
    const value = entry[key];
    if (!value) {
      err(entry, `missing ${key}`);
      continue;
    }
    if (!allowMissingFiles && !(await exists(resolveRepoPath(value)))) err(entry, `${key} file not found: ${value}`);
  }

  const baseOf = (value) => path.basename(String(value || ""), path.extname(String(value || ""))).toLowerCase();
  const emptyStart = baseOf(entry.start).includes("empty");
  const emptyEnd = baseOf(entry.end).includes("empty");
  if (emptyStart && emptyEnd) {
    if (!entry.round_trip_cut) {
      err(entry, "empty -> empty generation is forbidden by rule 24; only a cut from a round trip may be empty at both ends");
    } else {
      if (!entry.round_trip_source) {
        err(entry, "round_trip_cut is set but round_trip_source is missing");
      } else if (!allowMissingFiles && !(await exists(resolveRepoPath(entry.round_trip_source)))) {
        err(entry, `round_trip_source file not found: ${entry.round_trip_source}`);
      }
      if (!Array.isArray(entry.round_trip_cut_frames) || entry.round_trip_cut_frames.length !== 2
        || entry.round_trip_cut_frames.some((value) => !Number.isFinite(Number(value)))) {
        err(entry, "round_trip_cut requires round_trip_cut_frames: [firstFrame, lastFrame]");
      }
    }
  }

  const noAwakeFace = (value) => /(sleep|empty)/i.test(baseOf(value));
  const action = String(latest.action || "");
  const wantsAwakeFace = /\b(?:wakes?|waking|woke|woken|awaken\w*)\b/i.test(action)
    || /\bopen(?:s|ing)?\s+(?:(?:his|her|its|the|one|an)\s+)?eyes?\b/i.test(action)
    || /\beyes?\s+open(?:s|ing)?\b/i.test(action)
    || /\blook(?:s|ing)?\s+(?:at|toward|towards|into)\s+(?:the\s+)?viewer\b/i.test(action);
  if (rules.rule25Enabled !== false && noAwakeFace(entry.start) && noAwakeFace(entry.end) && wantsAwakeFace) {
    const who = (entry.animal || animalArg) === "mikki" ? "an awake-face keyframe" : `an awake-face keyframe of ${animalName}`;
    warn(entry, `start and end have no awake face (sleeping/empty) but the action wakes, opens eyes or looks at the viewer; add ${who} or change the start/end pose (rule 25)`);
  }

  // Rule 26 (24 Dec): sniffing/breathing/panting/yawning actions add the no-breath sentence.
  // Warns for NEW entries only (latest version date 2026-12-24 or later).
  if (rules.rule26Breath !== false && String(latest.date || "") >= "2026-12-24" && needsBreathRule(action)) {
    if (!prompt.toLowerCase().includes(BREATH_SENTENCE.toLowerCase())) {
      warn(entry, `sniffing/breathing/panting/yawning action is missing "${BREATH_SENTENCE}" (rule 26)`);
    }
  }

  // A6 (24 Dec): a paw action (lift/raise/offer/lick/scratch) conflicts with a tail that says
  // "All four paws stay on the cushion". Error for NEW entries only.
  const pawAction = /\b(lifts?|raises?|offers?|licks?|scratches?)\b(?:(?!\b(?:head|chin|nose|eyes?|ears?|tail|body)\b)[^.;]){0,70}\bpaws?\b/i.test(action);
  if (String(latest.date || "") >= "2026-12-24" && pawAction && /all four paws stay/i.test(prompt)) {
    err(entry, "action lifts/raises/offers/licks/scratches with a paw while the tail says all four paws stay on the cushion; use paws_free@1 or change the tail/action");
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
