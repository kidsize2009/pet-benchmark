#!/usr/bin/env node
// One-off importer for the Mikki runs. It reads only prompts, costs, review
// metrics and Pavel's verdicts; it copies no media and no secrets.
import { readFile } from "node:fs/promises";
import path from "node:path";
import {
  LIBRARY_DIR,
  ROOT,
  composePrompt,
  loadSuffixes,
  toRepoPath,
  writeEntryFile,
} from "./lib.mjs";

const OUT = path.join(ROOT, "out");
const DATE_LOOP = "2026-11-28";
const DATE_SEAM = "2026-11-28";
const DATE_EPISODE = "2026-11-29";

async function readJson(file) {
  return JSON.parse(await readFile(file, "utf8"));
}

async function readCosts(run) {
  const file = path.join(OUT, run, "costs.csv");
  const text = (await readFile(file, "utf8")).replace(/^\uFEFF/, "");
  const lines = text.split(/\r?\n/).filter((line) => line.trim());
  const header = lines[0].split(",").map((key) => key.trim());
  const map = new Map();
  for (const line of lines.slice(1)) {
    const values = line.split(",");
    const row = {};
    header.forEach((key, index) => { row[key] = values[index] ?? ""; });
    if (row.label && !map.has(row.label)) map.set(row.label, row);
  }
  return map;
}

async function readVerdicts(run) {
  const dirs = ["review", "review-v1"];
  const map = new Map();
  for (const dir of dirs) {
    try {
      const payload = await readJson(path.join(OUT, run, dir, "verdicts.json"));
      for (const record of payload.records || []) {
        const previous = map.get(record.clip);
        if (!previous || String(record.timestamp) > String(previous.timestamp)) map.set(record.clip, record);
      }
    } catch {
      // older review copy may not exist
    }
  }
  return map;
}

async function readMetric(run, clip) {
  try {
    return await readJson(path.join(OUT, run, "review", `${clip}_metrics.json`));
  } catch {
    return null;
  }
}

function costOf(costs, label) {
  const row = costs.get(label);
  if (!row) return { cost: null, prediction: null };
  const cost = Number(row.actual_usd || row.estimate_usd);
  return {
    cost: Number.isFinite(cost) && cost > 0 ? cost : null,
    prediction: row.job_id || null,
  };
}

function flagsOf(metric, returnToAnchor = null) {
  if (!metric) return { jerks: null, ramp: null, cushion: null, return_to_anchor: returnToAnchor };
  const m = metric.metrics || {};
  const jerkCount = Array.isArray(metric.jerks) ? metric.jerks.length : Number(m.jerk_count);
  return {
    jerks: Number.isFinite(jerkCount) ? jerkCount > 0 : null,
    ramp: Number.isFinite(Number(m.ramp_added_max)) ? Number(m.ramp_added_max) > 1.5 : null,
    cushion: Number.isFinite(Number(m.cushion_max)) ? Number(m.cushion_max) > 10 : null,
    return_to_anchor: returnToAnchor,
  };
}

function take({ clip, version, run, runName, file, costs, verdicts, metrics, note, returnToAnchor = null, verdictOverride, defectsOverride, costOverride }) {
  const costRow = costOf(costs, clip);
  const verdict = verdicts.get(clip);
  const rawVerdict = verdicts.get(`${clip}__raw`);
  return {
    v: version,
    run: `${runName}/${clip}`,
    file: toRepoPath(file),
    prediction_id: costOverride === undefined ? costRow.prediction : null,
    cost: costOverride === undefined ? costRow.cost : costOverride,
    verdict: verdictOverride !== undefined ? verdictOverride : (verdict?.verdict || "не смотрел"),
    defects: defectsOverride !== undefined ? defectsOverride : [...(verdict?.defects || [])],
    note: note !== undefined ? note : (verdict?.comment || ""),
    raw_verdict: rawVerdict?.verdict || null,
    raw_defects: rawVerdict ? [...(rawVerdict.defects || [])] : [],
    flags: flagsOf(metrics, returnToAnchor),
  };
}

function canonicalVersion(entry, action) {
  const suffixes = canonicalSuffixes(entry.type);
  return {
    v: Math.max(...entry.versions.map((item) => Number(item.v))) + 1,
    date: DATE_EPISODE,
    action,
    suffix_ids: suffixes,
    full_prompt: composePrompt(action, suffixes, SUFFIXES),
    why: "Canonical going-forward prompt: shared@3, positive stillness and named cushion. No take.",
  };
}

function canonicalSuffixes(type) {
  return type === "idle" ? ["idle@1", "shared@3"] : ["shared@3"];
}

const SUFFIXES = await loadSuffixes();
const loopCosts = await readCosts("loop-test");
const seamCosts = await readCosts("seam-test");
const episodeCosts = await readCosts("episode-test");
const loopVerdicts = await readVerdicts("loop-test");
const seamVerdicts = await readVerdicts("seam-test");
const episodeVerdicts = await readVerdicts("episode-test");
const seamPrompts = await readJson(path.join(OUT, "seam-test", "prompts.json"));
const episodePrompts = await readJson(path.join(OUT, "episode-test", "prompts.json"));
const seamPrompt = (id) => seamPrompts.prompts.find((item) => item.id === id).prompt;
const episodePrompt = (id) => episodePrompts.prompts.find((item) => item.id === id).prompt;

const LOOP_A1_BASE = "Subtle idle motion only: slow breathing, one blink, a small ear twitch, a slight head tilt. The dog keeps looking at the viewer as in the image. Static camera, the room and lighting do not change. The clip ends in exactly the original pose.";
function loopPrompt(poseWord) {
  return `The dog is ${poseWord} on the cushion. ${LOOP_A1_BASE}`;
}
function loopPromptWag(poseWord) {
  return `${loopPrompt(poseWord)} A small, slow tail wag.`;
}

const TAKSA_STANDING = "out/taksa2-base/base_day_standing.png";
const TAKSA_SITTING = "out/taksa2-base/base_day_sitting.png";
const TAKSA_NIGHT = "out/taksa2-base/base_night_lying.png";
const BASE_STANDING = "out/base-v2/base_day_standing_S18.png";
const BASE_SITTING = "out/base-v2/base_day_sitting_S18_c2.png";

const loopFile = (clip) => path.join(OUT, "loop-test", "clips", `${clip}.mp4`);
const seamFile = (clip) => path.join(OUT, "seam-test", "bookend-v2", "clips", `${clip}.mp4`);
const episodeFile = (clip) => path.join(OUT, "episode-test", "bookend", "clips", `${clip}.mp4`);

const entries = [];

// Idle standing: loop-test A1 + episode-test idle + canonical.
{
  const versions = [
    {
      v: 1,
      date: DATE_LOOP,
      action: "The dog is standing on the cushion.",
      suffix_ids: ["legacy_loop@1"],
      full_prompt: loopPrompt("standing"),
      why: "loop-test A1: first Seedance idle on the Mikki base.",
    },
    {
      v: 2,
      date: DATE_EPISODE,
      action: "The dog stays standing on the cushion, breathing slowly with tiny natural weight shifts.",
      suffix_ids: ["idle@1", "shared@1"],
      full_prompt: episodePrompt("idle_standing"),
      why: "episode-test Part 1 idle on base-v2.",
    },
  ];
  const entry = {
    id: "MK-S-01",
    animal: "mikki",
    type: "idle",
    anchor: "day_standing",
    start: BASE_STANDING,
    end: BASE_STANDING,
    duration: 5,
    family: "idle_standing",
    status: "годен",
    registry: "MK-S-01",
    versions,
    takes: [
      take({
        clip: "day_standing_A_A1_seedance",
        version: 1,
        run: "loop",
        runName: "loop-test",
        file: loopFile("day_standing_A_A1_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "day_standing_A_A1_seedance"),
        returnToAnchor: false,
      }),
      take({
        clip: "idle_standing",
        version: 2,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("idle_standing"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "idle_standing"),
        returnToAnchor: true,
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, "The dog stays standing on the cushion, breathing slowly with tiny natural weight shifts."));
  entries.push(entry);
}

// Idle standing A2.
{
  const entry = {
    id: "MK-S-02",
    animal: "mikki",
    type: "idle",
    anchor: "day_standing",
    start: TAKSA_STANDING,
    end: TAKSA_STANDING,
    duration: 5,
    family: "idle_standing",
    status: "не берём",
    registry: "MK-S-02",
    versions: [
      {
        v: 1,
        date: DATE_LOOP,
        action: "The dog is standing on the cushion. A small, slow tail wag.",
        suffix_ids: ["legacy_loop@1"],
        full_prompt: loopPromptWag("standing"),
        why: "loop-test A2: A1 plus a small, slow tail wag.",
      },
    ],
    takes: [
      take({
        clip: "day_standing_A_A2_seedance",
        version: 1,
        run: "loop",
        runName: "loop-test",
        file: loopFile("day_standing_A_A2_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "day_standing_A_A2_seedance"),
        returnToAnchor: false,
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, "The dog is standing on the cushion. A small, slow tail wag."));
  entries.push(entry);
}

// Idle sitting: loop-test A1 + episode-test idle + canonical.
{
  const entry = {
    id: "MK-S-03",
    animal: "mikki",
    type: "idle",
    anchor: "day_sitting",
    start: BASE_SITTING,
    end: BASE_SITTING,
    duration: 5,
    family: "idle_sitting",
    status: "годен",
    registry: "MK-S-03",
    versions: [
      {
        v: 1,
        date: DATE_LOOP,
        action: "The dog is sitting on the cushion.",
        suffix_ids: ["legacy_loop@1"],
        full_prompt: loopPrompt("sitting"),
        why: "loop-test A1: first Seedance sitting idle on the Mikki base.",
      },
      {
        v: 2,
        date: DATE_EPISODE,
        action: "The dog stays sitting on the cushion, breathing slowly with tiny natural weight shifts.",
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("idle_sitting"),
        why: "episode-test Part 1 idle on base-v2.",
      },
    ],
    takes: [
      take({
        clip: "day_sitting_A_A1_seedance",
        version: 1,
        run: "loop",
        runName: "loop-test",
        file: loopFile("day_sitting_A_A1_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "day_sitting_A_A1_seedance"),
        returnToAnchor: false,
      }),
      take({
        clip: "idle_sitting",
        version: 2,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("idle_sitting"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "idle_sitting"),
        returnToAnchor: true,
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, "The dog stays sitting on the cushion, breathing slowly with tiny natural weight shifts."));
  entries.push(entry);
}

// Idle sitting A2.
{
  const entry = {
    id: "MK-S-04",
    animal: "mikki",
    type: "idle",
    anchor: "day_sitting",
    start: TAKSA_SITTING,
    end: TAKSA_SITTING,
    duration: 5,
    family: "idle_sitting",
    status: "не берём",
    registry: "MK-S-04",
    versions: [
      {
        v: 1,
        date: DATE_LOOP,
        action: "The dog is sitting on the cushion. A small, slow tail wag.",
        suffix_ids: ["legacy_loop@1"],
        full_prompt: loopPromptWag("sitting"),
        why: "loop-test A2: A1 plus a small, slow tail wag.",
      },
    ],
    takes: [
      take({
        clip: "day_sitting_A_A2_seedance",
        version: 1,
        run: "loop",
        runName: "loop-test",
        file: loopFile("day_sitting_A_A2_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "day_sitting_A_A2_seedance"),
        returnToAnchor: false,
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, "The dog is sitting on the cushion. A small, slow tail wag."));
  entries.push(entry);
}

// Sitdown: seam v1/v2 + episode + canonical.
{
  const action = "The dog lowers smoothly from standing into a sitting position on the cushion.";
  const entry = {
    id: "MK-S-10",
    animal: "mikki",
    type: "transition",
    anchor: "day_standing",
    start: TAKSA_STANDING,
    end: TAKSA_SITTING,
    duration: 5,
    family: "sit_stand",
    status: "годен",
    registry: "MK-S-10",
    versions: [
      {
        v: 1,
        date: DATE_SEAM,
        action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: seamPrompt("sitdown_v1_seedance"),
        why: "seam-test v1/v2 transition prompt. The idle@1 text is historical and is not used for new transitions.",
      },
      {
        v: 2,
        date: DATE_EPISODE,
        action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("sitdown"),
        why: "episode-test Part 1 transition on base-v2.",
      },
    ],
    takes: [
      take({
        clip: "sitdown_v1_seedance",
        version: 1,
        run: "seam",
        runName: "seam-test",
        file: seamFile("sitdown_v1_seedance"),
        costs: seamCosts,
        verdicts: seamVerdicts,
        metrics: await readMetric("seam-test", "sitdown_v1_seedance"),
      }),
      take({
        clip: "sitdown_v2_seedance",
        version: 1,
        run: "seam",
        runName: "seam-test",
        file: seamFile("sitdown_v2_seedance"),
        costs: seamCosts,
        verdicts: seamVerdicts,
        metrics: await readMetric("seam-test", "sitdown_v2_seedance"),
      }),
      take({
        clip: "sitdown",
        version: 2,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("sitdown"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "sitdown"),
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, action));
  entries.push(entry);
}

// Standup: seam v1/v2 + episode + canonical.
{
  const action = "The dog rises smoothly from sitting into a standing position on the cushion.";
  const entry = {
    id: "MK-S-11",
    animal: "mikki",
    type: "transition",
    anchor: "day_sitting",
    start: TAKSA_SITTING,
    end: TAKSA_STANDING,
    duration: 5,
    family: "sit_stand",
    status: "годен",
    registry: "MK-S-11",
    versions: [
      {
        v: 1,
        date: DATE_SEAM,
        action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: seamPrompt("standup_v1_seedance"),
        why: "seam-test v1/v2 transition prompt. The idle@1 text is historical and is not used for new transitions.",
      },
      {
        v: 2,
        date: DATE_EPISODE,
        action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("standup"),
        why: "episode-test Part 1 transition on base-v2.",
      },
    ],
    takes: [
      take({
        clip: "standup_v1_seedance",
        version: 1,
        run: "seam",
        runName: "seam-test",
        file: seamFile("standup_v1_seedance"),
        costs: seamCosts,
        verdicts: seamVerdicts,
        metrics: await readMetric("seam-test", "standup_v1_seedance"),
      }),
      take({
        clip: "standup_v2_seedance",
        version: 1,
        run: "seam",
        runName: "seam-test",
        file: seamFile("standup_v2_seedance"),
        costs: seamCosts,
        verdicts: seamVerdicts,
        metrics: await readMetric("seam-test", "standup_v2_seedance"),
      }),
      take({
        clip: "standup",
        version: 2,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("standup"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "standup"),
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, action));
  entries.push(entry);
}

async function episodeEntry({ id, clip, action, family, start, registry, registryNew = false, status = "годен" }) {
  const entry = {
    id,
    animal: "mikki",
    type: "episode",
    anchor: start === BASE_SITTING ? "day_sitting" : "day_standing",
    start,
    end: start,
    duration: 12,
    family,
    status,
    registry,
    versions: [
      {
        v: 1,
        date: DATE_EPISODE,
        action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt(clip),
        why: `episode-test 12 s episode ${clip}.`,
      },
    ],
    takes: [
      take({
        clip,
        version: 1,
        run: "episode",
        runName: "episode-test",
        file: episodeFile(clip),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", clip),
        returnToAnchor: true,
      }),
    ],
  };
  if (registryNew) entry.registry_new = true;
  entry.versions.push(canonicalVersion(entry, action));
  return entry;
}

entries.push(await episodeEntry({
  id: "MK-G-07",
  clip: "E1_standing",
  action: "The dog stays standing on the cushion. It looks toward the window, sniffs the air, wags its tail, then turns its head back to the viewer.",
  family: "look_window_sniff",
  start: BASE_STANDING,
  registry: "MK-G-07",
  registryNew: true,
}));

entries.push(await episodeEntry({
  id: "MK-V-09",
  clip: "E2_standing",
  action: "The dog stays standing on the cushion. It notices the viewer, tilts its head to one side and then to the other side, wags its tail happily, then settles.",
  family: "head_tilt_viewer",
  start: BASE_STANDING,
  registry: "MK-V-09",
  registryNew: true,
}));

entries.push(await episodeEntry({
  id: "MK-G-01",
  clip: "E4_sitting",
  action: "The dog stays sitting on the cushion. It yawns widely, licks its nose, blinks slowly, looks at the window, then back at the viewer.",
  family: "yawn",
  start: BASE_SITTING,
  registry: "MK-G-01",
}));

entries.push(await episodeEntry({
  id: "MK-G-02",
  clip: "E5_sitting",
  action: "The dog sits on the cushion and scratches behind its ear with a hind leg, shakes its head so the ears flap, then sits still looking at the viewer.",
  family: "ear_scratch",
  start: BASE_SITTING,
  registry: "MK-G-02",
}));

// E3 family. E3d is Pavel's prompt; the older three are history.
{
  const e3Action = "The dog turns around once in a small circle on the cushion, like getting comfortable, and stops in exactly the starting pose.";
  const e3bcAction = "The dog turns around once in a small circle on the spot, stepping with its paws on the cushion, like getting comfortable, then faces the viewer again and stops in exactly the starting pose.";
  const e3dPrompt = "Static tripod shot. The dog slowly steps in place with all four paws to turn around in one complete 360-degree circle on the striped cushion, settling comfortably before facing the camera again. Smooth, natural, continuous motion. The blue-and-white striped cushion, armchair, plaid blanket, and room remain completely frozen, rigid, and locked in position. The dog begins in the exact pose of the first frame and settles smoothly into the exact pose of the final frame.";
  const entry = {
    id: "E3",
    animal: "mikki",
    type: "episode",
    anchor: "day_standing",
    start: BASE_STANDING,
    end: BASE_STANDING,
    duration: 12,
    family: "circle_on_cushion",
    status: "тест",
    registry: null,
    versions: [
      {
        v: 1,
        date: DATE_EPISODE,
        action: e3Action,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("E3_standing"),
        why: "E3: turnaround on the cushion. History: the cushion rotated.",
      },
      {
        v: 2,
        date: DATE_EPISODE,
        action: e3bcAction,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("E3b_standing"),
        why: "E3b: stronger cushion sentence. History: the cushion still rotated.",
      },
      {
        v: 3,
        date: DATE_EPISODE,
        action: e3bcAction,
        suffix_ids: ["idle@1", "shared@1"],
        full_prompt: episodePrompt("E3c_standing"),
        why: "E3c: second retake. History: the cushion still rotated.",
      },
      {
        v: 4,
        date: DATE_EPISODE,
        action: "The dog slowly steps in place with all four paws to turn around in one complete 360-degree circle on the striped cushion, settling comfortably before facing the camera again. Smooth, natural, continuous motion.",
        suffix_ids: ["shared@3"],
        full_prompt: e3dPrompt,
        why: "Pavel's own prompt. Clean 360-degree turn with the cushion static. Verdict pending.",
      },
    ],
    takes: [
      take({
        clip: "E3_standing",
        version: 1,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("E3_standing"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "E3_standing"),
        note: "Pavel: непонятно что за промпт был - крутится сама лежанка, собака стоит на ней. cushion rotated.",
        returnToAnchor: true,
      }),
      take({
        clip: "E3b_standing",
        version: 2,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("E3b_standing"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "E3b_standing"),
        note: "No verdict. History: cushion rotated.",
        returnToAnchor: true,
      }),
      take({
        clip: "E3c_standing",
        version: 3,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("E3c_standing"),
        costs: episodeCosts,
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "E3c_standing"),
        note: "No verdict. History: cushion rotated.",
        returnToAnchor: true,
      }),
      take({
        clip: "E3d_standing",
        version: 4,
        run: "episode",
        runName: "episode-test",
        file: episodeFile("E3d_standing"),
        costs: new Map(),
        verdicts: episodeVerdicts,
        metrics: await readMetric("episode-test", "E3d_standing"),
        verdictOverride: "ожидает",
        defectsOverride: [],
        costOverride: null,
        note: "Generated by Pavel with his own prompt. Verdict pending.",
        returnToAnchor: true,
      }),
    ],
  };
  entries.push(entry);
}

// Night idle: loop-test A1/A2 + canonical.
{
  const entry = {
    id: "MK-N-01",
    animal: "mikki",
    type: "night",
    anchor: "night_lying",
    start: TAKSA_NIGHT,
    end: TAKSA_NIGHT,
    duration: 5,
    family: "night_idle",
    status: "с оговоркой",
    registry: null,
    versions: [
      {
        v: 1,
        date: DATE_LOOP,
        action: "The dog is lying on the cushion.",
        suffix_ids: ["legacy_loop@1"],
        full_prompt: loopPrompt("lying"),
        why: "loop-test A1 night idle. A1 was too bright; the colour lock forced it down.",
      },
      {
        v: 2,
        date: DATE_LOOP,
        action: "The dog is lying on the cushion. A small, slow tail wag.",
        suffix_ids: ["legacy_loop@1"],
        full_prompt: loopPromptWag("lying"),
        why: "loop-test A2 night idle with a small tail wag.",
      },
    ],
    takes: [
      take({
        clip: "night_lying_A_A1_seedance",
        version: 1,
        run: "loop",
        runName: "loop-test",
        file: loopFile("night_lying_A_A1_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "night_lying_A_A1_seedance"),
        returnToAnchor: false,
      }),
      take({
        clip: "night_lying_A_A2_seedance",
        version: 2,
        run: "loop",
        runName: "loop-test",
        file: loopFile("night_lying_A_A2_seedance"),
        costs: loopCosts,
        verdicts: loopVerdicts,
        metrics: await readMetric("loop-test", "night_lying_A_A2_seedance"),
        returnToAnchor: false,
      }),
    ],
  };
  entry.versions.push(canonicalVersion(entry, "The dog stays lying on the cushion, breathing slowly with tiny natural weight shifts."));
  entries.push(entry);
}

for (const entry of entries) {
  await writeEntryFile(path.join(LIBRARY_DIR, `${entry.id}.json`), entry);
}

const takes = entries.reduce((sum, entry) => sum + entry.takes.length, 0);
console.log(`Wrote ${entries.length} entries and ${takes} takes to ${toRepoPath(LIBRARY_DIR)}`);
for (const entry of entries) console.log(`  ${entry.id}: ${entry.versions.length} versions, ${entry.takes.length} takes, ${entry.status}`);
