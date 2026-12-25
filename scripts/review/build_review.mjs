#!/usr/bin/env node
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse as parseCsv } from "csv-parse/sync";
import sharp from "sharp";

const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const REVIEW_VERSION = 2;
const FPS_FALLBACK = 24;
const TAIL_FRAMES = 24;
const HEAD_FRAMES = 24;
const LOOP_REPEATS = 3;
const SEAM_REPEATS = 5;
const DOG_BOX = [30, 660, 450, 1200];
const CUSHION_BOX = [80, 1112, 360, 1162];
const CUSHION_ABSOLUTE = 10;
const MAX_JERK_IMAGES = 8;
const JERK_SPIKE_RATIO = 3;
const JERK_ABSOLUTE = 3.0;
const JERK_EDGE_IGNORE = 4;
const JERK_NEIGHBOR_SPAN = 2;
const JERK_STRONG_ABSOLUTE = 5.0;
const JERK_STRONG_RATIO = 1.8;

const HELP = `Usage: node scripts/review/build_review.mjs <run-folder> [options]

Builds review artifacts under <run-folder>/review.

Options:
  --clips <subfolder>   Clips folder relative to the run (default: clips)
  --bases <file>        Base map: clip id -> { start, end } (JSON)
  --chains <file>       Chain order (JSON): [{ id, clips: [...], cycles }]
  --pairs <pairs.json>  Optional A->B chain edges (used when --chains is absent)
  --raw <a,b,c>         Extra clips from the raw dir as raw entries
  --raw-all             Add every .mp4 in the raw dir as a raw entry
  --raw-dir <subfolder> Raw clips folder (default: raw)
  --dog-box x0,y0,x1,y1 Dog box for jerk detection (default: 30,660,450,1200)
  --cushion-box x0,y0,x1,y1 Cushion band for stillness check (default: 80,1112,360,1162)
  --exclude <regex>     Skip clip basenames matching the regex
  --include <regex>     Keep only clip basenames matching the regex
  --help                Show this help

Base map:
  { "clips": [ { "id": "clip", "start": "pose_a", "end": "pose_b" } ] }
  { "bases": { "clip": { "start": "pose_a", "end": "pose_b" } } }
  A clip with start != end is a transition; it is never shown as a loop.

Chains:
  { "chains": [ { "id": "chain_v1", "clips": ["a", "b"], "cycles": 3 } ] }
  A transition's neighbours are the previous and next clip in the chain.
`;

function parseArgs(argv) {
  const opts = {
    run: null,
    clips: "clips",
    pairs: null,
    bases: null,
    chains: null,
    raw: [],
    rawAll: false,
    rawDir: "raw",
    dogBox: DOG_BOX,
    cushionBox: CUSHION_BOX,
    exclude: null,
    include: null,
  };
  const positional = [];
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--clips") {
      opts.clips = argv[++i];
    } else if (arg === "--pairs") {
      opts.pairs = argv[++i];
    } else if (arg === "--bases") {
      opts.bases = argv[++i];
    } else if (arg === "--chains") {
      opts.chains = argv[++i];
    } else if (arg === "--raw") {
      opts.raw.push(...String(argv[++i] || "").split(",").map((s) => s.trim()).filter(Boolean));
    } else if (arg === "--raw-all") {
      opts.rawAll = true;
    } else if (arg === "--raw-dir") {
      opts.rawDir = argv[++i];
    } else if (arg === "--dog-box") {
      const box = String(argv[++i] || "").split(",").map((value) => Number(value.trim()));
      if (box.length !== 4 || box.some((value) => !Number.isFinite(value))) {
        throw new Error("--dog-box expects x0,y0,x1,y1");
      }
      opts.dogBox = box;
    } else if (arg === "--cushion-box") {
      const box = String(argv[++i] || "").split(",").map((value) => Number(value.trim()));
      if (box.length !== 4 || box.some((value) => !Number.isFinite(value))) {
        throw new Error("--cushion-box expects x0,y0,x1,y1");
      }
      opts.cushionBox = box;
    } else if (arg === "--exclude") {
      opts.exclude = argv[++i];
    } else if (arg === "--include") {
      opts.include = argv[++i];
    } else if (arg.startsWith("--")) {
      throw new Error(`Unknown option: ${arg}`);
    } else {
      positional.push(arg);
    }
  }
  opts.run = positional[0] || null;
  return opts;
}

function runFfmpeg(args, { allowFail = false } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, args, { windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      const output = `${stdout}\n${stderr}`;
      if (code === 0 || allowFail) resolve({ code, output });
      else reject(new Error(`ffmpeg exited ${code}: ${stderr.slice(-2400)}`));
    });
  });
}

function runFfmpegBuffer(args) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, args, { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ buffer: Buffer.concat(chunks), stderr });
      else reject(new Error(`ffmpeg exited ${code}: ${stderr.slice(-2400)}`));
    });
  });
}

function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[(sorted.length - 1) >> 1];
}

function maxOf(values) {
  let max = -Infinity;
  let index = -1;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > max) {
      max = values[i];
      index = i;
    }
  }
  return { max: Number.isFinite(max) ? max : 0, index };
}

async function readRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height };
}

function maeMetrics(a, b, width, height, dogBox) {
  const [x0, y0, x1, y1] = dogBox;
  let fullSum = 0;
  let dogSum = 0;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    const inDogRow = y >= y0 && y < y1;
    for (let x = 0; x < width; x += 1) {
      const offset = (row + x) * 3;
      const diff = Math.abs(a[offset] - b[offset])
        + Math.abs(a[offset + 1] - b[offset + 1])
        + Math.abs(a[offset + 2] - b[offset + 2]);
      fullSum += diff;
      if (inDogRow && x >= x0 && x < x1) dogSum += diff;
    }
  }
  const totalPixels = width * height;
  const dogPixels = (x1 - x0) * (y1 - y0);
  return {
    full: fullSum / (totalPixels * 3),
    dog: dogSum / (dogPixels * 3),
    bg: (fullSum - dogSum) / ((totalPixels - dogPixels) * 3),
  };
}

async function decodeCropFrames(file, box) {
  const [x0, y0, x1, y1] = box;
  const width = x1 - x0;
  const height = y1 - y0;
  if (width <= 0 || height <= 0) throw new Error("invalid crop box");
  const { buffer } = await runFfmpegBuffer([
    "-v", "error",
    "-i", file,
    "-vf", `crop=${width}:${height}:${x0}:${y0}`,
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  const frameSize = width * height * 3;
  const frames = Math.floor(buffer.length / frameSize);
  if (frames < 1) throw new Error(`cannot read frames from ${file}`);
  return { width, height, frames, buffer, frameSize };
}

async function dogBoxDiffs(file, dogBox) {
  const { frames, buffer, frameSize } = await decodeCropFrames(file, dogBox);
  if (frames < 2) throw new Error(`cannot read frames from ${file}`);
  const diffs = new Array(frames - 1);
  for (let i = 0; i < frames - 1; i += 1) {
    const a = i * frameSize;
    const b = (i + 1) * frameSize;
    let sum = 0;
    for (let p = 0; p < frameSize; p += 3) {
      sum += Math.abs(buffer[a + p] - buffer[b + p])
        + Math.abs(buffer[a + p + 1] - buffer[b + p + 1])
        + Math.abs(buffer[a + p + 2] - buffer[b + p + 2]);
    }
    diffs[i] = sum / frameSize;
  }
  return { frames, diffs };
}

// Cushion band below the paws: mean absolute RGB diff of every frame against
// frame 0. A static cushion stays near the codec floor; the retake defect
// showed 20-37 here while other clips were around 2.
async function cushionDiffs(file, box = CUSHION_BOX) {
  const { frames, buffer, frameSize } = await decodeCropFrames(file, box);
  const diffs = new Array(frames);
  diffs[0] = 0;
  let max = 0;
  let maxFrame = 0;
  for (let f = 1; f < frames; f += 1) {
    const a = 0;
    const b = f * frameSize;
    let sum = 0;
    for (let p = 0; p < frameSize; p += 3) {
      sum += Math.abs(buffer[a + p] - buffer[b + p])
        + Math.abs(buffer[a + p + 1] - buffer[b + p + 1])
        + Math.abs(buffer[a + p + 2] - buffer[b + p + 2]);
    }
    const diff = sum / frameSize;
    diffs[f] = diff;
    if (diff > max) { max = diff; maxFrame = f; }
  }
  return { frames, diffs, max, maxFrame, flagged: max > CUSHION_ABSOLUTE };
}

// d[frame] is the mean dog-box diff between frame-1 and frame.
function frameDiff(diffs, frame) {
  return frame >= 1 && frame - 1 < diffs.length ? diffs[frame - 1] : 0;
}

// A Seedance snap is an isolated one-frame spike: the diff into the frame is
// > 3.0 and > 3x every diff within two frames on either side. Fast continuous
// motion raises several neighbours and therefore no longer flags.
//
// A very large absolute jump (> 5.0) is accepted at 1.8x instead of 3x. This
// keeps the known sitting A2 snap at frame 57 (diff 5.24, neighbour max 2.82,
// ratio 1.86x) without reintroducing any episode-test flags.
function detectJerks(diffs, frames, medianDiff = 0) {
  const jerks = [];
  const first = JERK_EDGE_IGNORE;
  const last = frames - 1 - JERK_EDGE_IGNORE;
  for (let frame = first; frame <= last; frame += 1) {
    const diff = frameDiff(diffs, frame);
    if (diff <= JERK_ABSOLUTE) continue;
    let neighborMax = 0;
    for (let offset = -JERK_NEIGHBOR_SPAN; offset <= JERK_NEIGHBOR_SPAN; offset += 1) {
      if (offset === 0) continue;
      const neighbor = frameDiff(diffs, frame + offset);
      if (neighbor > neighborMax) neighborMax = neighbor;
    }
    const isolated = diff > JERK_SPIKE_RATIO * neighborMax;
    const strong = diff > JERK_STRONG_ABSOLUTE && diff > JERK_STRONG_RATIO * neighborMax;
    if (isolated || strong) {
      jerks.push({
        frame,
        diff,
        ratio: medianDiff > 0 ? diff / medianDiff : null,
      });
    }
  }
  return jerks;
}

function normalizeChains(raw) {
  let list = [];
  if (Array.isArray(raw)) list = raw;
  else if (raw && typeof raw === "object") {
    list = Object.entries(raw).map(([id, clips]) => ({ id, clips }));
  }
  return list.map((chain, index) => ({
    id: String(chain.id || `chain_${index + 1}`),
    clips: (chain.clips || chain.sequence || []).map((id) => baseNameNoExt(String(id))),
    cycles: Math.max(1, Number(chain.cycles || 1)),
  })).filter((chain) => chain.clips.length > 0);
}

async function loadBaseManifest(file) {
  if (!file) return { map: new Map(), chains: [] };
  const raw = JSON.parse(await readFile(file, "utf8"));
  const map = new Map();
  if (Array.isArray(raw?.clips)) {
    for (const clip of raw.clips) {
      if (!clip || !clip.id) continue;
      const info = {
        start: clip.start ?? clip.startBase ?? clip.start_base ?? null,
        end: clip.end ?? clip.endBase ?? clip.end_base ?? null,
      };
      map.set(String(clip.id), info);
      if (clip.file) map.set(baseNameNoExt(clip.file), info);
    }
  } else if (raw?.bases && typeof raw.bases === "object") {
    for (const [key, value] of Object.entries(raw.bases)) {
      map.set(key, {
        start: value.start ?? value.startBase ?? value.start_base ?? null,
        end: value.end ?? value.endBase ?? value.end_base ?? null,
      });
    }
  }
  return { map, chains: normalizeChains(raw?.chains) };
}

async function loadChains(file) {
  if (!file) return [];
  const raw = JSON.parse(await readFile(file, "utf8"));
  return normalizeChains(raw?.chains ?? raw);
}

function resolveBaseInfo(entry, baseMap, collected) {
  const direct = baseMap.get(entry.id) || baseMap.get(entry.base) || baseMap.get(baseNameNoExt(entry.file));
  let start = direct?.start ?? null;
  let end = direct?.end ?? null;
  if (!start && collected.poseStart) start = collected.poseStart;
  if (!end && collected.poseEnd) end = collected.poseEnd;
  let isTransition = Boolean(start && end && start !== end);
  const kind = String(collected.kind || "").toLowerCase();
  if (!isTransition && kind.includes("transition")) isTransition = true;
  return { start, end, isTransition };
}

function buildNeighbors(entries, chains, pairs) {
  const byBaseRaw = new Map();
  for (const entry of entries) {
    byBaseRaw.set(`${entry.base}|${entry.raw ? 1 : 0}`, entry);
  }
  const sequences = chains.map((chain) => chain.clips);
  if (!sequences.length && pairs.length) {
    const nextByBase = new Map();
    for (const pair of pairs) nextByBase.set(pair.aBase, pair.bBase);
    const seen = new Set();
    const sequence = [];
    let cursor = pairs[0].aBase;
    while (cursor && !seen.has(cursor)) {
      sequence.push(cursor);
      seen.add(cursor);
      cursor = nextByBase.get(cursor);
    }
    if (sequence.length > 1) sequences.push(sequence);
  }
  return function neighborsFor(entry) {
    for (const sequence of sequences) {
      const index = sequence.indexOf(entry.base);
      if (index === -1) continue;
      const prevBase = sequence[(index - 1 + sequence.length) % sequence.length];
      const nextBase = sequence[(index + 1) % sequence.length];
      const prev = byBaseRaw.get(`${prevBase}|${entry.raw ? 1 : 0}`) || null;
      const next = byBaseRaw.get(`${nextBase}|${entry.raw ? 1 : 0}`) || null;
      if (prev || next) return { prev, next };
    }
    return { prev: null, next: null };
  };
}

function escapeXml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;",
  }[c]));
}

function parseVideoInfo(output) {
  const durationMatch = output.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);
  const streamMatch = output.match(/Video:.*?(\d{2,5})x(\d{2,5})/);
  const fpsMatch = output.match(/(\d+(?:\.\d+)?)\s*fps/);
  const duration = durationMatch
    ? Number(durationMatch[1]) * 3600 + Number(durationMatch[2]) * 60 + Number(durationMatch[3])
    : 0;
  const fps = fpsMatch ? Number(fpsMatch[1]) : FPS_FALLBACK;
  const width = streamMatch ? Number(streamMatch[1]) : 720;
  const height = streamMatch ? Number(streamMatch[2]) : 1280;
  return {
    duration,
    fps,
    width,
    height,
    frames: Math.max(1, Math.round(duration * fps)),
  };
}

async function probeVideo(filePath) {
  const { output } = await runFfmpeg(["-hide_banner", "-i", filePath], { allowFail: true });
  return parseVideoInfo(output);
}

function sha256File(filePath) {
  return readFile(filePath).then((buffer) => createHash("sha256").update(buffer).digest("hex"));
}

async function writeJson(filePath, value) {
  await writeFile(filePath, `${JSON.stringify(value, null, 2)}\n`, "utf8");
}

function isNumericString(value) {
  return typeof value === "string" && /^-?\d+(?:\.\d+)?$/.test(value.trim());
}

function normalizeRow(row) {
  const out = {};
  for (const [key, value] of Object.entries(row)) {
    if (value === undefined) out[key] = null;
    else if (value === "") out[key] = null;
    else if (isNumericString(value)) out[key] = Number(value);
    else out[key] = value;
  }
  return out;
}

async function walkFiles(root, maxDepth, predicate, depth = 0) {
  const found = [];
  let entries;
  try {
    entries = await readdir(root, { withFileTypes: true });
  } catch {
    return found;
  }
  for (const entry of entries) {
    if (entry.name === "node_modules" || entry.name === ".git" || entry.name === "review") continue;
    const full = path.join(root, entry.name);
    if (entry.isDirectory()) {
      if (depth < maxDepth) found.push(...await walkFiles(full, maxDepth, predicate, depth + 1));
    } else if (predicate(entry.name, full)) {
      found.push(full);
    }
  }
  return found;
}

function baseNameNoExt(filePath) {
  return path.basename(filePath, path.extname(filePath));
}

async function readCsvRows(filePath) {
  try {
    const text = await readFile(filePath, "utf8");
    return parseCsv(text, {
      columns: true,
      skip_empty_lines: true,
      bom: true,
      relax_quotes: true,
      relax_column_count: true,
    }).map(normalizeRow);
  } catch (error) {
    console.warn(`  ! cannot read ${filePath}: ${error.message}`);
    return [];
  }
}

async function collectMetrics(runDir, base, includeRamp = true) {
  const metrics = {};
  const sources = [];
  const hints = [];
  let kind = null;
  let poseStart = null;
  let poseEnd = null;
  const phases = new Set();

  const rootMetricsCsv = path.join(runDir, "metrics.csv");
  if (existsSync(rootMetricsCsv)) {
    const rows = await readCsvRows(rootMetricsCsv);
    const match = rows.find((row) => {
      if (!row.pose || !row.part || !row.variant || !row.model) return false;
      return [row.pose, row.part, row.variant, row.model].join("_") === base;
    });
    if (match) {
      Object.assign(metrics, match);
      sources.push(path.relative(runDir, rootMetricsCsv));
      if (match.part === "A") kind = "idle";
      if (match.part === "B") kind = "object";
    }
  }

  const erasedFiles = await walkFiles(runDir, 4, (name) => name === "erased.csv");
  for (const file of erasedFiles) {
    const rows = await readCsvRows(file);
    const match = rows.find((row) => String(row.id || "") === base);
    if (match && !("decMaxDogErased" in metrics) && !("wrap_dog" in metrics)) {
      Object.assign(metrics, match);
      sources.push(path.relative(runDir, file));
    }
  }

  if (Object.keys(metrics).length === 0) {
    const partFiles = await walkFiles(runDir, 5, (name) => name === `${base}.json`);
    for (const file of partFiles) {
      if (!file.includes(`${path.sep}erased_parts${path.sep}`)) continue;
      try {
        const parsed = JSON.parse(await readFile(file, "utf8"));
        if (parsed && parsed.clipRow) {
          Object.assign(metrics, normalizeRow(parsed.clipRow));
          sources.push(path.relative(runDir, file));
          break;
        }
      } catch {
        continue;
      }
    }
  }

  if (includeRamp) {
    const rampFiles = await walkFiles(runDir, 4, (name) => name === "ramps.csv");
    for (const file of rampFiles) {
      const rows = await readCsvRows(file);
      const match = rows.find((row) => String(row.clip || "") === base);
      if (!match) continue;
      for (const key of ["ramp_added_max", "ramp_source_max", "ramp_max", "ramp_head_max", "ramp_tail_max"]) {
        const value = Number(match[key]);
        if (Number.isFinite(value)) metrics[key] = value;
      }
      sources.push(path.relative(runDir, file));
      break;
    }
  }

  const manifests = await walkFiles(runDir, 4, (name) => name === "manifest.json");
  for (const file of manifests) {
    try {
      const parsed = JSON.parse(await readFile(file, "utf8"));
      const list = Array.isArray(parsed?.clips) ? parsed.clips : [];
      for (const clip of list) {
        if (!clip || typeof clip.file !== "string") continue;
        if (baseNameNoExt(clip.file) !== base) continue;
        sources.push(path.relative(runDir, file));
        if (clip.kind) kind = clip.kind;
        if (clip.poseStart) poseStart = clip.poseStart;
        if (clip.poseEnd) poseEnd = clip.poseEnd;
        if (clip.phase) phases.add(clip.phase);
      }
    } catch {
      continue;
    }
  }

  if (poseStart) metrics.poseStart = poseStart;
  if (poseEnd) metrics.poseEnd = poseEnd;
  if (phases.size) metrics.phases = [...phases].sort().join(", ");

  const hintKeys = [
    "verdict", "notes", "object_type", "object_entry", "object_exit",
    "identity_drift", "strict_pass", "base_match", "tag_blank",
    "object_plausible",
  ];
  for (const key of hintKeys) {
    const value = metrics[key];
    if (value !== null && value !== undefined && value !== "") {
      hints.push({ key, value: String(value) });
    }
  }

  return { metrics, sources: [...new Set(sources)], hints, kind, poseStart, poseEnd };
}

function severityOf(metrics) {
  const n = (key) => (Number.isFinite(Number(metrics[key])) ? Number(metrics[key]) : 0);
  if ("jerk_count" in metrics || "dog_max" in metrics || "seam_dog" in metrics || "seam_in_dog" in metrics) {
    let score = n("jerk_count") * 5 + n("dog_max") + n("seam_dog") * 2 + n("seam_in_dog") + n("seam_out_dog");
    return Number(score.toFixed(3));
  }
  if ("wrap_dog" in metrics) {
    let score = n("wrap_dog") + n("bg_jump") * 20;
    const ratio = metrics.ratio_dog;
    if (Number.isFinite(Number(ratio))) score += Math.max(0, 1 - Number(ratio)) * 8;
    if (metrics.identity_drift === "major") score += 15;
    if (metrics.verdict === "FAIL") score += 5;
    if (metrics.strict_pass === "FAIL") score += 2;
    return Number(score.toFixed(3));
  }
  if ("decMaxDogErased" in metrics || "maxMatteErased" in metrics) {
    let score = n("decMaxDogErased") * 5 + n("maxMatteErased") * 0.05 + n("loopWrap") * 2;
    score += Math.max(0, n("endMae") - n("startMae"));
    return Number(score.toFixed(3));
  }
  if ("loopWrap" in metrics) return Number((n("loopWrap") * 2 + n("endMae")).toFixed(3));
  return 0;
}

function normalizeKind(kind) {
  if (!kind) return "clip";
  const value = String(kind).toLowerCase();
  if (value.includes("idle")) return "idle";
  if (value.includes("transition")) return "transition";
  if (value.includes("object")) return "object";
  return value;
}

async function loadPairs(pairsPath, clipsDir, runDir) {
  if (!pairsPath) return [];
  const raw = JSON.parse(await readFile(pairsPath, "utf8"));
  const list = Array.isArray(raw) ? raw : Array.isArray(raw?.pairs) ? raw.pairs : [];
  return list.map((pair, index) => {
    if (!pair || !pair.a || !pair.b) throw new Error(`pairs[${index}] needs "a" and "b"`);
    const resolve = (name) => {
      if (path.isAbsolute(name)) return name;
      const fromCwd = path.resolve(name);
      if (existsSync(fromCwd)) return fromCwd;
      const fromRun = path.resolve(runDir, name);
      if (existsSync(fromRun)) return fromRun;
      const fromClips = path.resolve(clipsDir, name);
      if (existsSync(fromClips)) return fromClips;
      throw new Error(`Cannot find pair clip: ${name}`);
    };
    return {
      aPath: resolve(pair.a),
      bPath: resolve(pair.b),
      aBase: baseNameNoExt(pair.a),
      bBase: baseNameNoExt(pair.b),
      label: pair.label || `${baseNameNoExt(pair.a)} -> ${baseNameNoExt(pair.b)}`,
    };
  });
}

async function listClipFiles(clipsDir) {
  const entries = await readdir(clipsDir, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".mp4"))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b));
}

function buildEntries({ clipNames, rawNames, rawDir, clipsDir, exclude, include }) {
  const entries = [];
  for (const name of clipNames) {
    const base = baseNameNoExt(name);
    if (exclude && exclude.test(name)) continue;
    if (include && !include.test(name)) continue;
    entries.push({
      id: base,
      base,
      file: name,
      sourcePath: path.join(clipsDir, name),
      raw: false,
    });
  }
  for (const name of rawNames) {
    const base = baseNameNoExt(name);
    if (exclude && exclude.test(name)) continue;
    if (include && !include.test(name)) continue;
    const file = `${base}.mp4`;
    entries.push({
      id: `${base}__raw`,
      base,
      file,
      sourcePath: path.join(rawDir, file),
      raw: true,
    });
  }
  return entries;
}

async function extractFrames(src, indices, dir, prefix) {
  const unique = [...new Set(indices)].filter((index) => index >= 0).sort((a, b) => a - b);
  if (unique.length === 0) return [];
  const select = unique.map((index) => `eq(n\\,${index})`).join("+");
  await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", src,
    "-vf", `select=${select}`,
    "-vsync", "0",
    path.join(dir, `${prefix}_%03d.png`),
  ]);
  const files = (await readdir(dir))
    .filter((name) => name.startsWith(`${prefix}_`) && name.toLowerCase().endsWith(".png"))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => path.join(dir, name));
  return files;
}

async function extractStripFrames(src, dir) {
  await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", src,
    "-vf", "select='not(mod(n\\,8))'",
    "-vsync", "0",
    "-q:v", "2",
    path.join(dir, "strip_%04d.jpg"),
  ]);
  return (await readdir(dir))
    .filter((name) => name.startsWith("strip_") && name.toLowerCase().endsWith(".jpg"))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => path.join(dir, name));
}

async function buildLoop(src, phone, out) {
  const args = [
    "-y", "-hide_banner", "-loglevel", "error",
    "-stream_loop", String(LOOP_REPEATS - 1),
    "-i", src,
    "-an",
  ];
  if (phone) args.push("-vf", "scale=360:640:flags=lanczos");
  args.push(
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    out,
  );
  await runFfmpeg(args);
}

async function buildSeam({ aPath, bPath, infoA, infoB, out }) {
  const fps = Number.isFinite(infoA.fps) ? infoA.fps : FPS_FALLBACK;
  const tail = Math.min(TAIL_FRAMES, infoA.frames);
  const head = Math.min(HEAD_FRAMES, infoB.frames);
  const tailStart = Math.max(0, infoA.frames - tail);
  const segment = tail + head;
  if (segment < 2) throw new Error("not enough frames for a seam");
  const args = ["-y", "-hide_banner", "-loglevel", "error", "-i", aPath];
  if (bPath) args.push("-i", bPath);
  const headSource = bPath ? "[1:v]" : "[0:v]";
  const graph = [
    `[0:v]trim=start_frame=${tailStart},setpts=PTS-STARTPTS[tail]`,
    `${headSource}trim=end_frame=${head},setpts=PTS-STARTPTS[head]`,
    `[tail][head]concat=n=2:v=1:a=0,loop=loop=${SEAM_REPEATS - 1}:size=${segment}:start=0,setpts=N/(${fps}*TB),split[norm][slow0]`,
    `[slow0]setpts=4*PTS[slow]`,
    `[norm][slow]concat=n=2:v=1:a=0,fps=${fps},scale=360:640:flags=lanczos[outv]`,
  ].join(";");
  args.push(
    "-filter_complex", graph,
    "-map", "[outv]",
    "-an",
    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    out,
  );
  await runFfmpeg(args);
  return { normalSec: (segment / fps) * SEAM_REPEATS, fps };
}

async function computeBBox(frames) {
  if (frames.length < 2) return { x: 0.18, y: 0.2, w: 0.64, h: 0.7 };
  const width = 90;
  const height = 160;
  const datas = [];
  for (const frame of frames) {
    try {
      datas.push(await sharp(frame).resize(width, height, { fit: "fill" }).greyscale().raw().toBuffer());
    } catch {
      continue;
    }
  }
  if (datas.length < 2) return { x: 0.18, y: 0.2, w: 0.64, h: 0.7 };
  const min = new Uint8Array(width * height).fill(255);
  const max = new Uint8Array(width * height).fill(0);
  for (const data of datas) {
    for (let i = 0; i < data.length; i += 1) {
      const value = data[i];
      if (value < min[i]) min[i] = value;
      if (value > max[i]) max[i] = value;
    }
  }
  let maxRange = 0;
  for (let i = 0; i < min.length; i += 1) maxRange = Math.max(maxRange, max[i] - min[i]);
  const threshold = Math.max(6, maxRange * 0.35);
  let x0 = width;
  let y0 = height;
  let x1 = -1;
  let y1 = -1;
  let count = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      if (max[i] - min[i] > threshold) {
        count += 1;
        if (x < x0) x0 = x;
        if (y < y0) y0 = y;
        if (x > x1) x1 = x;
        if (y > y1) y1 = y;
      }
    }
  }
  if (count < width * height * 0.01 || x1 < x0) {
    return { x: 0.18, y: 0.2, w: 0.64, h: 0.7 };
  }
  const padX = (x1 - x0 + 1) * 0.12;
  const padY = (y1 - y0 + 1) * 0.12;
  const left = Math.max(0, (x0 - padX) / width);
  const top = Math.max(0, (y0 - padY) / height);
  const right = Math.min(1, (x1 + padX + 1) / width);
  const bottom = Math.min(1, (y1 + padY + 1) / height);
  return { x: left, y: top, w: Math.max(0.1, right - left), h: Math.max(0.1, bottom - top) };
}

function scaledCrop(region, frameWidth, frameHeight) {
  const size = Math.max(64, Math.round(Math.min(frameWidth, frameHeight) * 0.25));
  let left = Math.round(region.x * frameWidth - size / 2);
  let top = Math.round(region.y * frameHeight - size / 2);
  left = Math.max(0, Math.min(frameWidth - size, left));
  top = Math.max(0, Math.min(frameHeight - size, top));
  return { left, top, size };
}

async function buildZoom({ frames, labels, bbox, frameWidth, frameHeight, out }) {
  const cell = 360;
  const gap = 8;
  const labelW = 110;
  const headerH = 40;
  const columns = 4;
  const rows = 3;
  const width = labelW + gap + columns * cell + (columns - 1) * gap + gap;
  const height = headerH + gap + rows * cell + (rows - 1) * gap + gap;
  const xFor = (col) => labelW + gap + col * (cell + gap);
  const yFor = (row) => headerH + gap + row * (cell + gap);

  const regionPoints = [
    { key: "head", x: bbox.x + bbox.w * 0.5, y: bbox.y + bbox.h * 0.18 },
    { key: "tail", x: bbox.x + bbox.w * 0.15, y: bbox.y + bbox.h * 0.75 },
    { key: "object", x: bbox.x + bbox.w * 0.8, y: bbox.y + bbox.h * 0.75 },
  ];
  const regionLabels = { head: "голова", tail: "хвост", object: "предмет" };

  const composites = [];
  for (let row = 0; row < rows; row += 1) {
    const region = regionPoints[row];
    for (let col = 0; col < columns; col += 1) {
      const frame = frames[Math.min(col, frames.length - 1)];
      const crop = scaledCrop(region, frameWidth, frameHeight);
      const buffer = await sharp(frame)
        .extract({ left: crop.left, top: crop.top, width: crop.size, height: crop.size })
        .resize(cell, cell, { kernel: "lanczos3" })
        .png()
        .toBuffer();
      composites.push({ input: buffer, left: xFor(col), top: yFor(row) });
    }
  }

  const colLabels = labels;
  const svgParts = [
    `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">`,
  ];
  for (let row = 0; row < rows; row += 1) {
    svgParts.push(
      `<text x="10" y="${yFor(row) + cell / 2 + 7}" fill="#f4f4f4" font-size="20" font-family="sans-serif">${regionLabels[regionPoints[row].key]}</text>`,
    );
  }
  for (let col = 0; col < columns; col += 1) {
    svgParts.push(
      `<text x="${xFor(col) + 8}" y="27" fill="#dddddd" font-size="17" font-family="sans-serif">${colLabels[col]}</text>`,
    );
  }
  const dividerX = xFor(2) - gap / 2;
  svgParts.push(
    `<line x1="${dividerX}" y1="${headerH - 6}" x2="${dividerX}" y2="${height - 8}" stroke="#ff3b30" stroke-width="3"/>`,
    `<text x="${dividerX + 6}" y="27" fill="#ff6b61" font-size="16" font-family="sans-serif">ШОВ</text>`,
  );
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < columns; col += 1) {
      svgParts.push(
        `<rect x="${xFor(col)}" y="${yFor(row)}" width="${cell}" height="${cell}" fill="none" stroke="#333" stroke-width="1"/>`,
      );
    }
  }
  svgParts.push("</svg>");

  composites.push({ input: Buffer.from(svgParts.join("")), left: 0, top: 0 });
  await sharp({ create: { width, height, channels: 3, background: "#111" } })
    .composite(composites)
    .jpeg({ quality: 90, mozjpeg: true })
    .toFile(out);
}

async function buildJerkZoom({ frames, labels, bbox, frameWidth, frameHeight, out, title }) {
  const cell = 360;
  const gap = 8;
  const headerH = 44;
  const columns = frames.length;
  const width = columns * cell + (columns - 1) * gap;
  const height = headerH + cell;
  const region = { x: bbox.x + bbox.w * 0.78, y: bbox.y + bbox.h * 0.24 };
  const composites = [];
  for (let i = 0; i < frames.length; i += 1) {
    const crop = scaledCrop(region, frameWidth, frameHeight);
    const buffer = await sharp(frames[i])
      .extract({ left: crop.left, top: crop.top, width: crop.size, height: crop.size })
      .resize(cell, cell, { kernel: "lanczos3" })
      .png()
      .toBuffer();
    composites.push({ input: buffer, left: i * (cell + gap), top: headerH });
  }
  const svg = [
    `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">`,
    `<text x="8" y="28" fill="#f4f4f4" font-size="18" font-family="sans-serif">${escapeXml(title)}</text>`,
  ];
  for (let i = 0; i < labels.length; i += 1) {
    const left = i * (cell + gap);
    svg.push(`<text x="${left + 8}" y="${headerH - 8}" fill="#9fe8ff" font-size="15" font-family="sans-serif">${escapeXml(labels[i])}</text>`);
    if (i === 1) {
      svg.push(`<rect x="${left}" y="${headerH}" width="${cell}" height="${cell}" fill="none" stroke="#ff3b30" stroke-width="4"/>`);
    }
  }
  svg.push("</svg>");
  composites.push({ input: Buffer.from(svg.join("")), left: 0, top: 0 });
  await sharp({ create: { width, height, channels: 3, background: "#111" } })
    .composite(composites)
    .jpeg({ quality: 90, mozjpeg: true })
    .toFile(out);
}

async function buildTransition({ prevPath, aPath, nextPath, infoPrev, infoA, infoNext, phone, out }) {
  const fps = Number.isFinite(infoA.fps) ? infoA.fps : FPS_FALLBACK;
  const tail = prevPath ? Math.min(TAIL_FRAMES, infoPrev.frames) : 0;
  const head = nextPath ? Math.min(HEAD_FRAMES, infoNext.frames) : 0;
  const mid = infoA.frames;
  const total = tail + mid + head;
  if (total < 2) throw new Error("not enough frames for transition");

  const inputs = [];
  if (prevPath) inputs.push({ path: prevPath, kind: "prev" });
  inputs.push({ path: aPath, kind: "a" });
  if (nextPath) inputs.push({ path: nextPath, kind: "next" });

  const args = ["-y", "-hide_banner", "-loglevel", "error"];
  for (const input of inputs) args.push("-i", input.path);

  const prevIndex = inputs.findIndex((input) => input.kind === "prev");
  const aIndex = inputs.findIndex((input) => input.kind === "a");
  const nextIndex = inputs.findIndex((input) => input.kind === "next");
  const graph = [];
  const parts = [];
  if (prevIndex >= 0) {
    graph.push(`[${prevIndex}:v]trim=start_frame=${Math.max(0, infoPrev.frames - tail)},setpts=PTS-STARTPTS[pre]`);
    parts.push("[pre]");
  }
  graph.push(`[${aIndex}:v]setpts=PTS-STARTPTS[mid]`);
  parts.push("[mid]");
  if (nextIndex >= 0) {
    graph.push(`[${nextIndex}:v]trim=end_frame=${head},setpts=PTS-STARTPTS[post]`);
    parts.push("[post]");
  }
  const scale = phone ? ",scale=360:640:flags=lanczos" : "";
  graph.push(`${parts.join("")}concat=n=${parts.length}:v=1:a=0,loop=loop=1:size=${total}:start=0,setpts=N/(${fps}*TB)${scale}[outv]`);
  args.push(
    "-filter_complex", graph.join(";"),
    "-map", "[outv]",
    "-an",
    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    out,
  );
  await runFfmpeg(args);
  return { total, fps };
}

async function buildStrip({ frames, out }) {
  if (frames.length === 0) throw new Error("no strip frames");
  const cellW = 180;
  const cellH = 320;
  const gap = 4;
  const cols = 6;
  const rows = Math.ceil(frames.length / cols);
  const width = cols * cellW + (cols - 1) * gap;
  const height = rows * cellH + (rows - 1) * gap;
  const composites = [];
  const svgParts = [
    `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">`,
  ];
  for (let index = 0; index < frames.length; index += 1) {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const left = col * (cellW + gap);
    const top = row * (cellH + gap);
    const buffer = await sharp(frames[index]).resize(cellW, cellH, { fit: "fill" }).jpeg({ quality: 82 }).toBuffer();
    composites.push({ input: buffer, left, top });
    const label = `f${index * 8}`;
    svgParts.push(
      `<rect x="${left + 4}" y="${top + cellH - 25}" width="64" height="21" rx="3" fill="#000" fill-opacity="0.65"/>`,
      `<text x="${left + 9}" y="${top + cellH - 10}" fill="#fff" font-size="14" font-family="sans-serif">${label}</text>`,
    );
  }
  svgParts.push("</svg>");
  composites.push({ input: Buffer.from(svgParts.join("")), left: 0, top: 0 });
  await sharp({ create: { width, height, channels: 3, background: "#0b0b0b" } })
    .composite(composites)
    .jpeg({ quality: 86, mozjpeg: true })
    .toFile(out);
}

async function buildClip(entry, opts, runDir, reviewDir, ctx) {
  const info = await probeVideo(entry.sourcePath);
  const base = entry.base;
  const collected = await collectMetrics(runDir, base, !entry.raw);
  const baseInfo = resolveBaseInfo(entry, ctx.baseMap, collected);
  const isTransition = baseInfo.isTransition;
  const kind = isTransition ? "transition" : "loop";
  const subkind = isTransition ? null : (collected.kind ? normalizeKind(collected.kind) : null);
  const sha256 = await sha256File(entry.sourcePath);

  let prev = null;
  let next = null;
  let prevInfo = null;
  let nextInfo = null;
  if (isTransition) {
    const neighbors = ctx.neighborsFor(entry);
    prev = neighbors.prev;
    next = neighbors.next;
    if (prev) prevInfo = await probeVideo(prev.sourcePath);
    if (next) nextInfo = await probeVideo(next.sourcePath);
  }

  const tempDir = await mkdtemp(path.join(os.tmpdir(), "pet-review-"));
  const loopFull = `${entry.id}_loop.mp4`;
  const loopPhone = `${entry.id}_loop_phone.mp4`;
  const seamFile = `${entry.id}_seam.mp4`;
  const zoomFile = `${entry.id}_seam_zoom.jpg`;
  const transitionFile = `${entry.id}_transition.mp4`;
  const transitionPhone = `${entry.id}_transition_phone.mp4`;
  const transitionInZoom = `${entry.id}_seam_in_zoom.jpg`;
  const transitionOutZoom = `${entry.id}_seam_out_zoom.jpg`;
  const stripFile = `${entry.id}_strip.jpg`;
  const metricsFile = `${entry.id}_metrics.json`;

  try {
    const stripFrames = await extractStripFrames(entry.sourcePath, tempDir);
    const bbox = await computeBBox(stripFrames);
    await buildStrip({ frames: stripFrames, out: path.join(reviewDir, stripFile) });

    const metrics = { ...collected.metrics };
    metrics.frames = info.frames;
    metrics.dur_s = Number((info.frames / info.fps).toFixed(3));
    const hints = [...collected.hints];
    let seamInfo = null;
    let transitionLabel = null;
    let transitionNormalSec = 0;

    if (isTransition) {
      const transitionResult = await buildTransition({
        prevPath: prev?.sourcePath,
        aPath: entry.sourcePath,
        nextPath: next?.sourcePath,
        infoPrev: prevInfo,
        infoA: info,
        infoNext: nextInfo,
        phone: false,
        out: path.join(reviewDir, transitionFile),
      });
      transitionNormalSec = transitionResult.total / transitionResult.fps;
      await buildTransition({
        prevPath: prev?.sourcePath,
        aPath: entry.sourcePath,
        nextPath: next?.sourcePath,
        infoPrev: prevInfo,
        infoA: info,
        infoNext: nextInfo,
        phone: true,
        out: path.join(reviewDir, transitionPhone),
      });

      transitionLabel = [prev?.id ?? "—", entry.id, next?.id ?? "—"].join(" -> ");

      if (prev) {
        const prevTail = await extractFrames(prev.sourcePath, [prevInfo.frames - 2, prevInfo.frames - 1], tempDir, "zpi");
        const aHead = await extractFrames(entry.sourcePath, [0, 1], tempDir, "zah");
        const frames = [...prevTail, ...aHead];
        if (frames.length >= 4) {
          await buildZoom({
            frames,
            labels: [
              `${prev.id} f${Math.max(0, prevInfo.frames - 2)}`,
              `${prev.id} f${Math.max(0, prevInfo.frames - 1)}`,
              `${entry.id} f0`,
              `${entry.id} f1`,
            ],
            bbox,
            frameWidth: info.width,
            frameHeight: info.height,
            out: path.join(reviewDir, transitionInZoom),
          });
          const a = await readRgb(prevTail[1]);
          const b = await readRgb(aHead[0]);
          const seam = maeMetrics(a.data, b.data, info.width, info.height, opts.dogBox);
          metrics.seam_in_dog = seam.dog;
          metrics.seam_in_full = seam.full;
          metrics.seam_in_bg = seam.bg;
        }
      }
      if (next) {
        const aTail = await extractFrames(entry.sourcePath, [info.frames - 2, info.frames - 1], tempDir, "zat");
        const nextHead = await extractFrames(next.sourcePath, [0, 1], tempDir, "znh");
        const frames = [...aTail, ...nextHead];
        if (frames.length >= 4) {
          await buildZoom({
            frames,
            labels: [
              `${entry.id} f${Math.max(0, info.frames - 2)}`,
              `${entry.id} f${Math.max(0, info.frames - 1)}`,
              `${next.id} f0`,
              `${next.id} f1`,
            ],
            bbox,
            frameWidth: info.width,
            frameHeight: info.height,
            out: path.join(reviewDir, transitionOutZoom),
          });
          const a = await readRgb(aTail[1]);
          const b = await readRgb(nextHead[0]);
          const seam = maeMetrics(a.data, b.data, info.width, info.height, opts.dogBox);
          metrics.seam_out_dog = seam.dog;
          metrics.seam_out_full = seam.full;
          metrics.seam_out_bg = seam.bg;
        }
      }
    } else {
      await buildLoop(entry.sourcePath, false, path.join(reviewDir, loopFull));
      await buildLoop(entry.sourcePath, true, path.join(reviewDir, loopPhone));
      seamInfo = await buildSeam({
        aPath: entry.sourcePath,
        bPath: null,
        infoA: info,
        infoB: info,
        out: path.join(reviewDir, seamFile),
      });
      const tailIndices = [info.frames - 2, info.frames - 1];
      const headIndices = [0, 1];
      const tailFrames = await extractFrames(entry.sourcePath, tailIndices, tempDir, "zta");
      const headFrames = await extractFrames(entry.sourcePath, headIndices, tempDir, "zha");
      const zoomFrames = [...tailFrames, ...headFrames];
      if (zoomFrames.length >= 4) {
        await buildZoom({
          frames: zoomFrames,
          labels: [
            `f${Math.max(0, info.frames - 2)}`,
            `f${Math.max(0, info.frames - 1)}`,
            "f0",
            "f1",
          ],
          bbox,
          frameWidth: info.width,
          frameHeight: info.height,
          out: path.join(reviewDir, zoomFile),
        });
        const a = await readRgb(tailFrames[1]);
        const b = await readRgb(headFrames[0]);
        const seam = maeMetrics(a.data, b.data, info.width, info.height, opts.dogBox);
        metrics.seam_dog = seam.dog;
        metrics.seam_full = seam.full;
        metrics.seam_bg = seam.bg;
      }
    }

    // Jerk detector: ignore the first and last 4 frames. A snap must be an
    // isolated one-frame spike (see detectJerks); continuous action no longer
    // trips it.
    const dogData = await dogBoxDiffs(entry.sourcePath, opts.dogBox);
    const dogMedian = median(dogData.diffs);
    const dogMax = maxOf(dogData.diffs).max;
    const jerks = detectJerks(dogData.diffs, dogData.frames, dogMedian);
    metrics.dog_median = dogMedian;
    metrics.dog_max = dogMax;
    metrics.jerk_count = jerks.length;

    // Cushion band: static-cushion check against frame 0.
    const cushion = await cushionDiffs(entry.sourcePath, opts.cushionBox);
    metrics.cushion_max = cushion.max;
    metrics.cushion_max_frame = cushion.maxFrame;
    metrics.cushion_flag = cushion.flagged ? 1 : 0;
    if (cushion.flagged) {
      hints.push({
        key: "cushion",
        value: `двигается лежанка: макс ${cushion.max.toFixed(2)} на кадре ${cushion.maxFrame}`,
      });
    }

    const selectedJerks = [...jerks]
      .sort((a, b) => b.diff - a.diff)
      .slice(0, MAX_JERK_IMAGES)
      .sort((a, b) => a.frame - b.frame);
    if (selectedJerks.length) {
      const indices = [...new Set(selectedJerks.flatMap((jerk) => [jerk.frame - 1, jerk.frame, jerk.frame + 1]))]
        .filter((index) => index >= 0 && index < dogData.frames)
        .sort((a, b) => a - b);
      const files = await extractFrames(entry.sourcePath, indices, tempDir, "zj");
      const fileByIndex = new Map(indices.map((index, fileIndex) => [index, files[fileIndex]]));
      for (const jerk of selectedJerks) {
        const frames = [jerk.frame - 1, jerk.frame, jerk.frame + 1]
          .map((index) => fileByIndex.get(index))
          .filter(Boolean);
        if (frames.length < 3) continue;
        const image = `${entry.id}_jerk_${jerk.frame}.jpg`;
        await buildJerkZoom({
          frames,
          labels: [`f${jerk.frame - 1}`, `f${jerk.frame}`, `f${jerk.frame + 1}`],
          bbox,
          frameWidth: info.width,
          frameHeight: info.height,
          out: path.join(reviewDir, image),
          title: `рывок на кадре ${jerk.frame}`,
        });
        jerk.image = image;
      }
    }

    hints.push({ key: "kind", value: isTransition ? "переход (не луп)" : "луп" });
    if (isTransition) hints.push({ key: "transition", value: transitionLabel });
    else hints.push({ key: "seam", value: "замыкание лупа: хвост -> начало" });
    if (baseInfo.start || baseInfo.end) {
      hints.push({ key: "bases", value: `${baseInfo.start ?? "?"} -> ${baseInfo.end ?? "?"}` });
    }
    if (entry.raw) hints.push({ key: "source", value: "raw (без пост-обработки)" });
    if (!entry.raw && Number.isFinite(Number(metrics.ramp_added_max)) && Number(metrics.ramp_added_max) > 1.5) {
      hints.push({ key: "ramp", value: "сильная подтяжка в начале/конце" });
    }
    for (const jerk of jerks) hints.push({ key: "jerk", value: `рывок на кадре ${jerk.frame}` });
    if (jerks.length > selectedJerks.length) {
      hints.push({ key: "jerk_more", value: `ещё ${jerks.length - selectedJerks.length} рывков` });
    }

    const severity = severityOf(metrics);

    const seamPayload = {
      mode: isTransition ? "transition" : "self",
      against: isTransition ? transitionLabel : null,
      normalSec: isTransition ? Number(transitionNormalSec.toFixed(3)) : Number(seamInfo.normalSec.toFixed(3)),
      fps: isTransition ? info.fps : seamInfo.fps,
    };

    const metricsPayload = {
      clip: entry.id,
      file: path.relative(runDir, entry.sourcePath).replaceAll("\\", "/"),
      sha256,
      builtAt: new Date().toISOString(),
      kind,
      subkind,
      base,
      startBase: baseInfo.start,
      endBase: baseInfo.end,
      raw: entry.raw,
      isTransition,
      seam: seamPayload,
      jerks: jerks.map((jerk) => ({
        frame: jerk.frame,
        diff: jerk.diff,
        ratio: jerk.ratio,
        median: dogMedian,
        image: jerk.image ?? null,
      })),
      metrics,
      hints,
      sources: collected.sources,
      severity,
    };
    await writeJson(path.join(reviewDir, metricsFile), metricsPayload);

    return {
      id: entry.id,
      label: entry.id,
      file: path.relative(runDir, entry.sourcePath).replaceAll("\\", "/"),
      raw: entry.raw,
      kind,
      subkind,
      base,
      startBase: baseInfo.start,
      endBase: baseInfo.end,
      isTransition,
      loop: isTransition ? undefined : loopFull,
      loopPhone: isTransition ? undefined : loopPhone,
      seam: isTransition ? undefined : seamFile,
      seamZoom: isTransition ? undefined : zoomFile,
      transition: isTransition ? transitionFile : undefined,
      transitionPhone: isTransition ? transitionPhone : undefined,
      transitionInZoom: isTransition ? transitionInZoom : undefined,
      transitionOutZoom: isTransition ? transitionOutZoom : undefined,
      transitionLabel: isTransition ? transitionLabel : undefined,
      strip: stripFile,
      jerks: metricsPayload.jerks,
      metricsFile,
      sha256,
      severity,
      seamNormalSec: seamPayload.normalSec,
      seamMode: seamPayload.mode,
      seamAgainst: seamPayload.against,
      metrics,
      hints,
      sources: collected.sources,
    };
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
}

function formatCounts(count) {
  return `${count} clip${count === 1 ? "" : "s"}`;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    process.stdout.write(HELP);
    return;
  }
  if (!opts.run) {
    process.stderr.write(HELP);
    process.exitCode = 2;
    return;
  }

  const runDir = path.resolve(opts.run);
  if (!existsSync(runDir)) throw new Error(`Run folder not found: ${runDir}`);
  const clipsDir = path.resolve(runDir, opts.clips);
  if (!existsSync(clipsDir)) throw new Error(`Clips folder not found: ${clipsDir}`);
  const rawDir = path.resolve(runDir, opts.rawDir);
  const reviewDir = path.join(runDir, "review");
  await mkdir(reviewDir, { recursive: true });

  const exclude = opts.exclude ? new RegExp(opts.exclude, "i") : null;
  const include = opts.include ? new RegExp(opts.include, "i") : null;
  const pairs = await loadPairs(opts.pairs, clipsDir, runDir);
  const baseManifest = await loadBaseManifest(opts.bases);
  const chains = opts.chains ? await loadChains(opts.chains) : baseManifest.chains;

  const clipNames = await listClipFiles(clipsDir);
  let rawNames = opts.raw;
  if (opts.rawAll) {
    if (!existsSync(rawDir)) throw new Error(`Raw folder not found: ${rawDir}`);
    rawNames = [...new Set([...rawNames, ...(await listClipFiles(rawDir))])];
  }
  const entries = buildEntries({ clipNames, rawNames, rawDir, clipsDir, exclude, include });
  if (entries.length === 0) throw new Error("No clips selected");
  const neighborsFor = buildNeighbors(entries, chains, pairs);
  const ctx = { baseMap: baseManifest.map, neighborsFor };

  console.log(`Run: ${runDir}`);
  console.log(`Clips: ${clipsDir}`);
  if (opts.rawAll || opts.raw.length) console.log(`Raw: ${rawDir}`);
  console.log(`Bases: ${opts.bases || "none"}; chains: ${chains.length}`);
  console.log(`Entries: ${formatCounts(entries.length)}`);
  console.log("");

  const built = [];
  const failed = [];
  for (let index = 0; index < entries.length; index += 1) {
    const entry = entries[index];
    const tag = `[${index + 1}/${entries.length}]`;
    console.log(`${tag} ${entry.id}`);
    try {
      const result = await buildClip(entry, opts, runDir, reviewDir, ctx);
      built.push(result);
      console.log(`      severity ${result.severity.toFixed(2)} · ${result.kind}${result.raw ? " · raw" : ""}`);
    } catch (error) {
      failed.push({ id: entry.id, file: path.relative(runDir, entry.sourcePath), error: error.message });
      console.log(`      FAILED: ${error.message}`);
    }
  }

  // Keep bookended and raw versions of the same base next to each other.
  const groups = new Map();
  for (const clip of built) {
    if (!groups.has(clip.base)) groups.set(clip.base, []);
    groups.get(clip.base).push(clip);
  }
  const orderedGroups = [...groups.entries()].map(([base, clips]) => {
    clips.sort((a, b) => (a.raw ? 1 : 0) - (b.raw ? 1 : 0) || a.id.localeCompare(b.id));
    const maxSeverity = Math.max(...clips.map((clip) => clip.severity));
    return { base, clips, maxSeverity };
  });
  orderedGroups.sort((a, b) => (b.maxSeverity - a.maxSeverity) || a.base.localeCompare(b.base));

  // Retakes E3b/E3c sit next to E3 regardless of the severity sort.
  const retakes = orderedGroups.filter((group) => /^E3[bcd]_/.test(group.base));
  if (retakes.length) {
    const rest = orderedGroups.filter((group) => !retakes.includes(group));
    const e3Index = rest.findIndex((group) => group.base === "E3_standing");
    const insertAt = e3Index >= 0 ? e3Index + 1 : rest.length;
    rest.splice(insertAt, 0, ...retakes.sort((a, b) => a.base.localeCompare(b.base)));
    orderedGroups.length = 0;
    orderedGroups.push(...rest);
  }
  const ordered = orderedGroups.flatMap((group) => group.clips);

  const byBase = new Map();
  for (const clip of ordered) {
    if (!byBase.has(clip.base)) byBase.set(clip.base, {});
    byBase.get(clip.base)[clip.raw ? "raw" : "bookend"] = clip;
  }
  for (const clip of ordered) {
    const group = byBase.get(clip.base);
    const other = clip.raw ? group.bookend : group.raw;
    if (!other) continue;
    clip.counterpart = {
      id: other.id,
      raw: other.raw,
      kind: other.kind,
      loop: other.loop,
      loopPhone: other.loopPhone,
      transition: other.transition,
      transitionPhone: other.transitionPhone,
    };
  }
  built.length = 0;
  built.push(...ordered);

  // Optional automatic checks from scripts/qa/check_takes.py: colour and plain
  // reasons are shown for sorting only; verdicts and saving are unchanged.
  let autoChecks = null;
  try {
    autoChecks = JSON.parse(await readFile(path.join(runDir, "checks.json"), "utf8"));
  } catch {
    autoChecks = null;
  }
  if (autoChecks && Array.isArray(autoChecks.takes)) {
    const byTake = new Map(autoChecks.takes.map((item) => [String(item.take), item]));
    for (const clip of built) {
      const stem = String(clip.base || "").replace(/__raw$/, "");
      const hit = byTake.get(stem) || byTake.get(String(clip.id).replace(/__raw$/, ""));
      if (!hit) continue;
      clip.autoColor = hit.color || null;
      clip.autoReasons = Array.isArray(hit.reasons) ? hit.reasons : [];
      clip.autoSheet = hit.sheet || null;
      clip.autoChecks = hit.checks || null;
    }
  }

  const rampValues = built
    .filter((clip) => !clip.raw)
    .map((clip) => Number(clip.metrics?.ramp_added_max))
    .filter((value) => Number.isFinite(value))
    .sort((a, b) => a - b);
  if (rampValues.length) {
    const q = (p) => rampValues[Math.min(rampValues.length - 1, Math.max(0, Math.round((rampValues.length - 1) * p)))];
    console.log(`Ramp added max: n=${rampValues.length}, min=${rampValues[0].toFixed(3)}, p50=${q(0.5).toFixed(3)}, p90=${q(0.9).toFixed(3)}, max=${rampValues[rampValues.length - 1].toFixed(3)}; >1.5: ${rampValues.filter((v) => v > 1.5).length}`);
  }

  const indexPayload = {
    version: REVIEW_VERSION,
    run: path.basename(runDir),
    runPath: runDir,
    clipsDir: path.relative(runDir, clipsDir).replaceAll("\\", "/"),
    generatedAt: new Date().toISOString(),
    order: built.map((clip) => clip.id),
    counts: {
      clips: built.length,
      failed: failed.length,
      raw: built.filter((clip) => clip.raw).length,
    },
    rampAdded: {
      threshold: 1.5,
      values: rampValues,
      above: rampValues.filter((value) => value > 1.5).length,
    },
    failed,
    clips: built,
  };
  await writeJson(path.join(reviewDir, "index.json"), indexPayload);

  console.log("");
  console.log(`Built ${built.length} clip(s) into ${reviewDir}`);
  if (failed.length) {
    console.log(`Failed ${failed.length} clip(s):`);
    for (const item of failed) console.log(`  - ${item.id}: ${item.error}`);
  }
  console.log(`Order (bookend/raw adjacent, worst groups first): ${built.map((clip) => clip.id).join(", ")}`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isMain) {
  main().catch((error) => {
    console.error(`build_review: ${error.stack || error.message}`);
    process.exitCode = 1;
  });
}

export {
  CUSHION_BOX,
  CUSHION_ABSOLUTE,
  JERK_ABSOLUTE,
  JERK_SPIKE_RATIO,
  JERK_EDGE_IGNORE,
  JERK_NEIGHBOR_SPAN,
  JERK_STRONG_ABSOLUTE,
  JERK_STRONG_RATIO,
  cushionDiffs,
  detectJerks,
  dogBoxDiffs,
  decodeCropFrames,
  median,
};
