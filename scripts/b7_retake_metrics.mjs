#!/usr/bin/env node
// Rule 24 batch-7 retakes: checks, gates, library takes and the review build.
// No verdicts are written.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import {
  ROOT as LIB_ROOT,
  composePrompt,
  latestVersion,
  loadEntries,
  loadSuffixes,
  readEntryFile,
  today,
  writeEntryFile,
} from "./prompts/lib.mjs";
import { W, H } from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });
fal.config({ credentials: process.env.FAL_KEY ?? "" });
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobe = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return "ffprobe";
  }
})();

const OUT = path.join(ROOT, "out", "base-pack", "b7", "retakes");
const RAW = path.join(OUT, "raw");
const TRIPS_BOOKEND = path.join(OUT, "trips-bookend");
const BOOKEND = path.join(OUT, "bookend");
const CLIPS = path.join(BOOKEND, "clips");
const CUT_RAW = path.join(OUT, "cut-raw");
const WORK = path.join(OUT, "work");
const FRAMES = path.join(WORK, "frames");
const MASKS = path.join(WORK, "masks");
const VISION = path.join(WORK, "vision");
const CUTS = path.join(OUT, "cuts.json");
const METRICS = path.join(OUT, "metrics.json");
const METRICS_CSV = path.join(OUT, "metrics.csv");
const COSTS = path.join(OUT, "costs.csv");
const CANON = path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon");
const DAY_EMPTY = path.join(CANON, "day_empty.png");
const DAY_STANDING = path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon", "day_standing.png");
const CANON_MASK = path.join(ROOT, "out", "base-pack", "b6", "poses", "masks", "standing_canon_dog.png");
const REP_API = "https://api.replicate.com/v1";
const SEG_MODEL = "schananas/grounded_sam";
const SEG_VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const SEG_EST = 0.04;
const VISION_MODEL = "openai/gpt-4o";
const VISION_EST = 0.02;
const CAP = 18.0;
const RUN_TAG = "b7-retakes-metrics";
const MOTION_FRAME = 24;

const EXPECT = {
  "MK-R-06": "the room is empty at first; Mikki's head and front paws peek in from the right edge at floor level, look around and at the viewer, then duck back out; the room is empty again at the end",
  "MK-R-09": "the room is empty at first; Mikki runs in from the right edge, does one fast happy lap around the rug, and runs out past the right edge again; the room is empty again at the end",
  "MK-R-10": "the room is empty at first; Mikki trots in with a soft house slipper in his mouth, drops it on the rug, sniffs it, picks it up and trots out past the right edge with it; the room is empty again at the end and no slipper stays",
};
const PROP_IDS = new Set(["MK-R-10"]);
const CANDIDATES_BY_ID = {
  "MK-R-06": { head: "MK-S-16b", tail: "MK-S-17b" },
  "MK-R-09": { head: "MK-S-16c", tail: "MK-S-17c" },
  "MK-R-10": { head: "MK-S-16d", tail: "MK-S-17d" },
};

let spent = 0;
const now = () => new Date().toISOString();
const money = (value) => Number(value.toFixed(4)).toFixed(4);

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
}

function runProcess(bin, argv, { inherit = false } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true, stdio: inherit ? ["ignore", "inherit", "inherit"] : ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    if (!inherit) {
      child.stdout.on("data", (chunk) => (stdout += chunk));
      child.stderr.on("data", (chunk) => (stderr += chunk));
    }
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2000)}`));
    });
  });
}

async function probe(file) {
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "24/1").split("/").map(Number);
  return {
    width: Number(stream.width),
    height: Number(stream.height),
    fps: den ? num / den : num,
    frames: Number(stream.nb_read_frames ?? 0),
  };
}

async function extractFrame(file, index, outFile) {
  await mkdir(path.dirname(outFile), { recursive: true });
  await runProcess(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error", "-i", file,
    "-vf", `select=eq(n\\,${index})`, "-vsync", "0", "-frames:v", "1", outFile,
  ]);
  if (!(await exists(outFile))) throw new Error(`cannot extract frame ${index} of ${file}`);
}

async function cropPng(srcFile, outFile, box, pad = 30) {
  const meta = await sharp(srcFile).metadata();
  const left = Math.max(0, box.minx - pad);
  const top = Math.max(0, box.miny - pad);
  const width = Math.min(meta.width - left, box.maxx - box.minx + 1 + pad * 2);
  const height = Math.min(meta.height - top, box.maxy - box.miny + 1 + pad * 2);
  await sharp(srcFile).extract({ left, top, width, height }).png().toFile(outFile);
  return { left, top, width, height };
}

async function loadMask(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let max = 0;
  for (let p = 0; p < W * H; p += 1) {
    const o = p * info.channels;
    const luma = info.channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
    if (luma > max) max = luma;
  }
  const threshold = max <= 1 ? 0.5 : 127;
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * info.channels;
    const luma = info.channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
    mask[p] = luma > threshold ? 1 : 0;
  }
  return mask;
}

function bbox(mask) {
  let minx = W;
  let miny = H;
  let maxx = -1;
  let maxy = -1;
  let area = 0;
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      if (!mask[y * W + x]) continue;
      area += 1;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
  }
  if (maxx < 0) return null;
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, area };
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell || row.length) {
    row.push(cell.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows;
}

async function loadSpent() {
  if (!(await exists(COSTS))) return 0;
  const rows = parseCsv(await readFile(COSTS, "utf8"));
  if (rows.length <= 1) return 0;
  let total = 0;
  for (const cells of rows.slice(1)) {
    if (!cells[1]) continue;
    const actual = Number(cells[5]);
    const estimate = Number(cells[4]);
    total += Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
  }
  return total;
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) await writeFile(COSTS, header, "utf8");
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS, `${keys.map((key) => csvCell(row[key])).join(",")}\n`, "utf8");
}

function before(label, estimate) {
  const projected = spent + estimate;
  console.log(`[budget] ${label}: +$${money(estimate)} -> $${money(projected)} / cap $${money(CAP)}`);
  if (projected > CAP + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(CAP)}`);
}

function settle(estimate, actual) {
  spent = Number((spent + (actual ?? estimate)).toFixed(6));
}

function predictionCost(prediction) {
  const metrics = prediction?.metrics ?? {};
  for (const value of [prediction?.cost, prediction?.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function repCreate(kind, input) {
  for (let waits = 0; ; waits += 1) {
    const url = kind.model
      ? `${REP_API}/models/${kind.model}/predictions`
      : `${REP_API}/predictions`;
    const body = kind.version ? { version: kind.version, input } : { input };
    const res = await fetch(url, {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.status === 429 && waits < 8) {
      await sleep(15000 * (waits + 1));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 500)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function repWait(id) {
  const deadline = Date.now() + 15 * 60 * 1000;
  while (Date.now() < deadline) {
    await sleep(4000);
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
    });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status || "");
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${data.error}`);
  }
  throw new Error("replicate timed out");
}

async function uploadImage(file) {
  const buffer = await readFile(file);
  return fal.storage.upload(new Blob([buffer], { type: "image/png" }));
}

async function segmentDog(inputFile, outFile, label) {
  if (await exists(outFile)) return outFile;
  before(`seg ${label}`, SEG_EST);
  let id = null;
  try {
    const image = await uploadImage(inputFile);
    id = await repCreate({ version: SEG_VERSION }, {
      image,
      mask_prompt: "dog",
      negative_mask_prompt: "cushion, armchair, plaid, blanket, room, bowls, door, rug",
      adjustment_factor: 0,
    });
    const prediction = await repWait(id);
    const outputs = Array.isArray(prediction.output) ? prediction.output : [prediction.output];
    const maskUrl = outputs[2];
    if (!maskUrl) throw new Error(`${label}: no mask output`);
    const download = await fetch(maskUrl);
    if (!download.ok) throw new Error(`${label}: download ${download.status}`);
    const maskBuf = Buffer.from(await download.arrayBuffer());
    const { data, info } = await sharp(maskBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
    const bin = Buffer.alloc(info.width * info.height);
    for (let p = 0; p < bin.length; p += 1) {
      const o = p * info.channels;
      const luma = info.channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
      bin[p] = luma > 127 ? 255 : 0;
    }
    await sharp(bin, { raw: { width: info.width, height: info.height, channels: 1 } }).png().toFile(outFile);
    const actual = predictionCost(prediction) ?? SEG_EST;
    settle(SEG_EST, actual);
    await appendCost({
      timestamp: now(), label: `GroundedSAM ${label}`, provider: "replicate", model: SEG_MODEL,
      estimate_usd: SEG_EST, actual_usd: actual, job_id: id, status: "ok",
      output: path.relative(ROOT, outFile).replaceAll("\\", "/"), note: `run=${RUN_TAG}`,
    });
    return outFile;
  } catch (error) {
    settle(SEG_EST, 0);
    await appendCost({
      timestamp: now(), label: `GroundedSAM ${label}`, provider: "replicate", model: SEG_MODEL,
      estimate_usd: SEG_EST, actual_usd: "", job_id: id || "", status: "failed", output: "",
      note: `run=${RUN_TAG}; ${String(error.message || error).slice(0, 300)}`,
    });
    throw error;
  }
}

async function visionCheck(label, imageFiles, prompt, outFile) {
  if (await exists(outFile)) return JSON.parse(await readFile(outFile, "utf8"));
  before(`vision ${label}`, VISION_EST);
  let id = null;
  try {
    const images = [];
    for (const file of imageFiles) images.push(await uploadImage(file));
    id = await repCreate({ model: VISION_MODEL }, {
      prompt,
      image_input: images,
      temperature: 0.1,
      max_completion_tokens: 1200,
    });
    const prediction = await repWait(id);
    const text = Array.isArray(prediction.output) ? prediction.output.map(String).join("") : String(prediction.output ?? "");
    const match = text.match(/\{[\s\S]*\}/);
    const parsed = match ? JSON.parse(match[0]) : null;
    if (!parsed) throw new Error("vision returned no JSON");
    const actual = predictionCost(prediction);
    settle(VISION_EST, actual);
    await appendCost({
      timestamp: now(), label: `GPT-4o ${label}`, provider: "replicate", model: VISION_MODEL,
      estimate_usd: VISION_EST, actual_usd: actual ?? "", job_id: id, status: "ok",
      output: path.relative(ROOT, outFile).replaceAll("\\", "/"), note: `run=${RUN_TAG}; ${text.length} chars`,
    });
    const record = { raw: text, parsed };
    await writeFile(outFile, `${JSON.stringify(record, null, 2)}\n`, "utf8");
    return record;
  } catch (error) {
    settle(VISION_EST, 0);
    await appendCost({
      timestamp: now(), label: `GPT-4o ${label}`, provider: "replicate", model: VISION_MODEL,
      estimate_usd: VISION_EST, actual_usd: "", job_id: id || "", status: "failed", output: "",
      note: `run=${RUN_TAG}; ${String(error.message || error).slice(0, 300)}`,
    });
    throw error;
  }
}

function identityPrompt(id) {
  return `Image 1 is a side-by-side comparison: the LEFT half is the b1 canon Mikki and the RIGHT half is a frame from a generated round trip. Images 2 and 3 are more frames of that generated round trip. Is the generated dog the same individual as Mikki? Check the black-and-tan pattern, long low body, long floppy ears hanging down, black spiked collar, plain blank round silver tag, and a thin smooth short-haired tail. A generic or different dachshund is not the same dog. Answer only with JSON:
{
  "same_dog_as_canon": true,
  "same_ears": true,
  "ears_erect_any_frame": false,
  "tag_blank": true,
  "tail_fluffy": false,
  "notes": ""
}`;
}

function actionPrompt(id, expected) {
  const prop = PROP_IDS.has(id);
  return `These are four frames (first, early, late, last) of a cut clip: ${expected}. The room, furniture, window, door, leash, bowls and striped cushion must stay locked. The dog may enter or leave only past the RIGHT edge. ${prop ? "The soft house slipper may enter or leave only with the dog in his mouth; it must never appear or vanish by itself and must not stay on the rug." : "No prop is expected in this clip."}
Answer only with JSON:
{
  "dog_seen": ${id === "MK-R-06" ? "true" : "true"},
  "dog_enters_or_leaves_only_right_edge": true,
  "room_empty_at_start": true,
  "room_empty_at_end": true,
  "action_visible": true,
  "prop_visible": ${prop ? "true" : "false"},
  "prop_appears_from_nowhere": false,
  "prop_left_in_room": false,
  "room_locked": true,
  "ears_erect_any_frame": false,
  "tag_blank": true,
  "another_animal_or_person": false,
  "notes": ""
}`;
}

function ffmpegBuffer(argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, argv, { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve(Buffer.concat(chunks));
      else reject(new Error(`ffmpeg exited ${code}: ${stderr.slice(-1200)}`));
    });
  });
}

async function firstSecondMotion(file, startFrame, crop) {
  const endFrame = startFrame + MOTION_FRAME;
  const stdout = await ffmpegBuffer([
    "-v", "error", "-i", file,
    "-vf", `select='between(n\\,${startFrame}\\,${endFrame})',crop=${crop}`,
    "-vsync", "0", "-frames:v", String(MOTION_FRAME + 1),
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  const [w, h] = crop.split(":").map(Number);
  const frameBytes = w * h * 3;
  const count = Math.floor(stdout.length / frameBytes);
  if (count < 2) return { value: 0, start: startFrame, end: startFrame, frames: count };
  const base = 0;
  const target = (count - 1) * frameBytes;
  let sum = 0;
  for (let o = 0; o < frameBytes; o += 3) {
    sum += Math.abs(stdout[target + o] - stdout[base + o])
      + Math.abs(stdout[target + o + 1] - stdout[base + o + 1])
      + Math.abs(stdout[target + o + 2] - stdout[base + o + 2]);
  }
  return { value: Number((sum / (w * h * 3)).toFixed(4)), start: startFrame, end: startFrame + count - 1, frames: count };
}

function roomMae(frame, canon) {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const inTop = y < 620;
      const inSide = y >= 620 && (x < 40 || x >= 640);
      if (!inTop && !inSide) continue;
      const o = (y * W + x) * 3;
      let diff = 0;
      for (let c = 0; c < 3; c += 1) diff += Math.abs(frame[o + c] - canon[o + c]);
      diff /= 3;
      sum += diff;
      if (diff > max) max = diff;
      n += 1;
    }
  }
  return { mae: Number((sum / n).toFixed(4)), max: Number(max.toFixed(4)) };
}

async function compositeIdentity(canonCrop, generatedCrop, outFile) {
  const left = await sharp(canonCrop).resize({ height: 380 }).png().toBuffer();
  const right = await sharp(generatedCrop).resize({ height: 380 }).png().toBuffer();
  const lm = await sharp(left).metadata();
  const rm = await sharp(right).metadata();
  const gap = 24;
  const margin = 16;
  const width = margin * 2 + lm.width + gap + rm.width;
  const height = 380 + 58;
  const svg = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
    <text x="${margin}" y="30" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">b1 canon</text>
    <text x="${margin + lm.width + gap}" y="30" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">generated round trip</text>
  </svg>`);
  await sharp({ create: { width, height, channels: 3, background: { r: 20, g: 22, b: 26 } } })
    .composite([
      { input: left, left: margin, top: 48 },
      { input: right, left: margin + lm.width + gap, top: 48 },
      { input: svg, left: 0, top: 0 },
    ])
    .jpeg({ quality: 94 })
    .toFile(outFile);
}

async function main() {
  for (const dir of [WORK, FRAMES, MASKS, VISION]) await mkdir(dir, { recursive: true });
  spent = await loadSpent();
  console.log(`Existing retake spend $${money(spent)} / cap $${money(CAP)}`);
  const cuts = JSON.parse(await readFile(CUTS, "utf8"));
  const records = [];
  const canonMask = await loadMask(CANON_MASK);
  const canonBox = bbox(canonMask);
  const emptyRgb = (await sharp(DAY_EMPTY).removeAlpha().raw().toBuffer({ resolveWithObject: true })).data;

  for (const cut of cuts.records) {
    if (!cut.clean || !cut.output) {
      records.push({ id: cut.id, clean: false, flags: cut.flags, note: "no clean empty run; no cut clip" });
      continue;
    }
    const id = cut.id;
    const clip = path.join(ROOT, cut.output);
    const rawTrip = path.join(ROOT, cut.source);
    const info = await probe(clip);
    const indices = [0, Math.floor(info.frames / 3), Math.floor((info.frames * 2) / 3), info.frames - 1];
    const frameFiles = [];
    for (let k = 0; k < indices.length; k += 1) {
      const outFile = path.join(FRAMES, `${id}_cut_${k}.png`);
      await extractFrame(clip, indices[k], outFile);
      frameFiles.push(outFile);
    }

    const emptyStartMaskFile = path.join(MASKS, `${id}_empty_start_dog.png`);
    const emptyEndMaskFile = path.join(MASKS, `${id}_empty_end_dog.png`);
    let emptyStartBox = null;
    let emptyEndBox = null;
    try {
      await segmentDog(frameFiles[0], emptyStartMaskFile, `${id}_empty_start`);
      emptyStartBox = bbox(await loadMask(emptyStartMaskFile));
    } catch (error) {
      // GroundedSAM returns an empty tensor when there is no dog; that is the
      // expected result for an empty cut frame.
      if (!/0 elements|no mask output/i.test(String(error.message || error))) throw error;
      console.log(`  [${id}] GroundedSAM found no dog in the first cut frame (empty)`);
    }
    try {
      await segmentDog(frameFiles[3], emptyEndMaskFile, `${id}_empty_end`);
      emptyEndBox = bbox(await loadMask(emptyEndMaskFile));
    } catch (error) {
      if (!/0 elements|no mask output/i.test(String(error.message || error))) throw error;
      console.log(`  [${id}] GroundedSAM found no dog in the last cut frame (empty)`);
    }

    const rawInfo = await probe(rawTrip);
    const identityIndex = Math.max(0, rawInfo.frames - 14);
    const identityFile = path.join(FRAMES, `${id}_trip_identity.png`);
    await extractFrame(rawTrip, identityIndex, identityFile);
    const identityMaskFile = path.join(MASKS, `${id}_trip_identity_dog.png`);
    await segmentDog(identityFile, identityMaskFile, `${id}_trip_identity`);
    const identityMask = await loadMask(identityMaskFile);
    const identityBox = bbox(identityMask);

    const canonCropFile = path.join(FRAMES, `${id}_canon_crop.png`);
    const generatedCropFile = path.join(FRAMES, `${id}_generated_crop.png`);
    const canonCropBox = await cropPng(DAY_STANDING, canonCropFile, canonBox, 30);
    const generatedCropBox = identityBox ? await cropPng(identityFile, generatedCropFile, identityBox, 30) : null;
    const identityImage = path.join(FRAMES, `${id}_identity_compare.jpg`);
    if (generatedCropBox) await compositeIdentity(canonCropFile, generatedCropFile, identityImage);

    const identity = await visionCheck(
      `${id}_identity`,
      generatedCropBox ? [identityImage, frameFiles[1], frameFiles[2]] : [frameFiles[1], frameFiles[2]],
      identityPrompt(id),
      path.join(VISION, `${id}_identity.json`),
    );
    const action = await visionCheck(
      `${id}_action`,
      frameFiles,
      actionPrompt(id, EXPECT[id]),
      path.join(VISION, `${id}_action.json`),
    );

    const maskRatio = identityBox && canonBox ? {
      width: Number((identityBox.width / canonBox.width).toFixed(3)),
      height: Number((identityBox.height / canonBox.height).toFixed(3)),
      area: Number((identityBox.area / canonBox.area).toFixed(3)),
    } : null;
    const maskOk = maskRatio ? maskRatio.width >= 0.6 && maskRatio.width <= 1.6 && maskRatio.height >= 0.6 && maskRatio.height <= 1.6 : null;

    const firstNonEmpty = Math.max(0, cut.cut_lead_empty + 1);
    const motionFirstSecond = await firstSecondMotion(clip, 0, "720:850:0:400");
    const motionAfterEnter = await firstSecondMotion(clip, firstNonEmpty, "720:850:0:400");

    const midFile = path.join(FRAMES, `${id}_cut_mid.png`);
    await extractFrame(clip, Math.floor(info.frames / 2), midFile);
    const midRgb = (await sharp(midFile).removeAlpha().raw().toBuffer({ resolveWithObject: true })).data;
    const room = roomMae(midRgb, emptyRgb);

    const candidateChecks = [];
    for (const side of ["head", "tail"]) {
      const candidate = cut.candidates?.[side];
      if (!candidate) continue;
      const candidateFile = path.join(ROOT, candidate.raw);
      if (!(await exists(candidateFile))) {
        candidateChecks.push({ ...candidate, side, exists: false });
        continue;
      }
      const cInfo = await probe(candidateFile);
      const cFrame = path.join(FRAMES, `${id}_${side}_candidate.png`);
      await extractFrame(candidateFile, Math.min(cInfo.frames - 1, Math.floor(cInfo.frames / 2)), cFrame);
      const cVision = await visionCheck(
        `${id}_${side}_candidate`,
        [cFrame],
        `This is one frame from a ${side === "head" ? "cushion-to-exit" : "enter-to-cushion"} candidate cut. Is the room clean, with no slipper or other object left behind, no person, no second animal, and no furniture change? Answer only with JSON: { "clean": true, "slipper_or_extra_object": false, "person_or_animal": false, "room_locked": true, "notes": "" }`,
        path.join(VISION, `${id}_${side}_candidate.json`),
      );
      candidateChecks.push({ ...candidate, side, exists: true, frames: cInfo.frames, vision: cVision.parsed });
    }

    const flags = {
      first_empty_run: cut.first_run,
      last_empty_run: cut.last_run,
      cut_lead_empty: cut.cut_lead_empty,
      cut_tail_empty: cut.cut_tail_empty,
      mask_width_ratio: maskRatio?.width ?? null,
      mask_height_ratio: maskRatio?.height ?? null,
      mask_area_ratio: maskRatio?.area ?? null,
      mask_ratio_ok: maskOk,
      empty_start_dog_px: emptyStartBox?.area ?? 0,
      empty_end_dog_px: emptyEndBox?.area ?? 0,
      empty_start_grounded: (emptyStartBox?.area ?? 0) < 200,
      empty_end_grounded: (emptyEndBox?.area ?? 0) < 200,
      motion_first_second: motionFirstSecond.value,
      first_nonempty_frame: firstNonEmpty,
      motion_first_second_after_enter: motionAfterEnter.value,
      room_mae: room.mae,
      room_max: room.max,
      same_dog_as_canon: identity.parsed?.same_dog_as_canon ?? null,
      ears_erect: identity.parsed?.ears_erect_any_frame ?? null,
      tail_fluffy: identity.parsed?.tail_fluffy ?? null,
      tag_blank: identity.parsed?.tag_blank ?? null,
      dog_enters_or_leaves_only_right_edge: action.parsed?.dog_enters_or_leaves_only_right_edge ?? null,
      room_empty_at_start: action.parsed?.room_empty_at_start ?? null,
      room_empty_at_end: action.parsed?.room_empty_at_end ?? null,
      action_visible: action.parsed?.action_visible ?? null,
      prop_visible: action.parsed?.prop_visible ?? null,
      prop_appears_from_nowhere: action.parsed?.prop_appears_from_nowhere ?? null,
      prop_left_in_room: action.parsed?.prop_left_in_room ?? null,
      room_locked: action.parsed?.room_locked ?? null,
      another_animal_or_person: action.parsed?.another_animal_or_person ?? null,
    };

    const record = {
      id,
      clean: true,
      source: cut.source,
      output: cut.output,
      frames: info.frames,
      empty_runs: cut.empty_runs,
      cut_frames: cut.cut_frames,
      cut_lead_empty: cut.cut_lead_empty,
      cut_tail_empty: cut.cut_tail_empty,
      identity_frame: identityIndex,
      identity_box: identityBox,
      canon_box: canonBox,
      mask_ratio: maskRatio,
      motion: { first_second: motionFirstSecond, after_enter: motionAfterEnter },
      room,
      identity: identity.parsed,
      action: action.parsed,
      empty_validation: { start: emptyStartBox, end: emptyEndBox },
      candidates: candidateChecks,
      flags,
      frame_files: frameFiles.map((file) => path.relative(ROOT, file).replaceAll("\\", "/")),
    };
    records.push(record);
    console.log(`[${id}] ${info.frames} frames; empty ${cut.first_run?.length}/${cut.last_run?.length}; cut ${cut.cut_frames.join("-")}; mask ${JSON.stringify(maskRatio)}; motion1s ${motionFirstSecond.value} / after-enter ${motionAfterEnter.value}; room ${room.mae}/${room.max}; same ${flags.same_dog_as_canon}; prop ${flags.prop_visible}/${flags.prop_appears_from_nowhere}/${flags.prop_left_in_room}`);
  }

  await writeFile(METRICS, `${JSON.stringify({ generated_at: now(), run: RUN_TAG, cap: CAP, records }, null, 2)}\n`, "utf8");
  const header = "id,clean,frames,first_empty_run,cut_frames,cut_lead_empty,cut_tail_empty,mask_width_ratio,mask_height_ratio,mask_area_ratio,mask_ratio_ok,empty_start_dog_px,empty_end_dog_px,empty_start_grounded,empty_end_grounded,motion_first_second,motion_after_enter,room_mae,room_max,same_dog_as_canon,ears_erect,tail_fluffy,tag_blank,only_right_edge,room_empty_start,room_empty_end,action_visible,prop_visible,prop_from_nowhere,prop_left,room_locked,other_animal\n";
  const rows = records.filter((record) => record.clean).map((record) => [
    record.id, true, record.frames, record.empty_runs[0]?.length ?? "", record.cut_frames.join("-"),
    record.cut_lead_empty, record.cut_tail_empty,
    record.flags.mask_width_ratio ?? "", record.flags.mask_height_ratio ?? "", record.flags.mask_area_ratio ?? "",
    record.flags.mask_ratio_ok ?? "", record.flags.empty_start_dog_px, record.flags.empty_end_dog_px,
    record.flags.empty_start_grounded, record.flags.empty_end_grounded,
    record.flags.motion_first_second, record.flags.motion_first_second_after_enter,
    record.flags.room_mae, record.flags.room_max,
    record.flags.same_dog_as_canon ?? "", record.flags.ears_erect ?? "", record.flags.tail_fluffy ?? "",
    record.flags.tag_blank ?? "", record.flags.dog_enters_or_leaves_only_right_edge ?? "",
    record.flags.room_empty_at_start ?? "", record.flags.room_empty_at_end ?? "", record.flags.action_visible ?? "",
    record.flags.prop_visible ?? "", record.flags.prop_appears_from_nowhere ?? "", record.flags.prop_left_in_room ?? "",
    record.flags.room_locked ?? "", record.flags.another_animal_or_person ?? "",
  ].join(","));
  await writeFile(METRICS_CSV, `${header}${rows.join("\n")}\n`, "utf8");

  await updateLibrary(records);
  await runGates(records);
  await copyCandidateRaw(records);
  await buildReview();
  console.log(`wrote ${path.relative(ROOT, METRICS)} and ${path.relative(ROOT, METRICS_CSV)}`);
  console.log(`Total retake spend $${money(await loadSpent())} / cap $${money(CAP)}`);
}

async function readCostRows() {
  if (!(await exists(COSTS))) return [];
  return parseCsv(await readFile(COSTS, "utf8")).slice(1);
}

async function costFor(id, rows) {
  let total = 0;
  for (const cells of rows) {
    if (!String(cells[1] || "").startsWith(`Seedance ${id} round trip`)) continue;
    if (!String(cells[7] || "").includes("ok")) continue;
    const actual = Number(cells[5]);
    const estimate = Number(cells[4]);
    total += Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
  }
  return total || null;
}

async function updateLibrary(records) {
  const suffixes = await loadSuffixes();
  const costRows = await readCostRows();
  for (const entry of await loadEntries()) {
    const record = records.find((item) => item.id === entry.entry.id && item.clean);
    if (!record) continue;
    const promptFile = path.join(RAW, `${entry.entry.id}.prompt.json`);
    if (!(await exists(promptFile))) continue;
    const prompt = JSON.parse(await readFile(promptFile, "utf8"));
    const version = {
      v: 2,
      date: today(),
      action: prompt.action ? `${prompt.action} ${prompt.character} ${prompt.room} ${prompt.edge_rules}`.trim() : prompt.prompt,
      suffix_ids: ["roundtrip@1"],
      full_prompt: composePrompt(prompt.prompt, ["roundtrip@1"], suffixes),
      why: "Rule 24 retake: 15 s round trip from the b1 day_standing canon (first and last frame both show Mikki); the empty middle is cut at the middle of the first and last empty runs and ramped to day_empty.",
    };
    entry.entry.round_trip_cut = true;
    entry.entry.round_trip_source = prompt.file;
    entry.entry.round_trip_cut_frames = record.cut_frames;
    entry.entry.round_trip_anchor = "day_standing";
    entry.entry.versions = entry.entry.versions.filter((item) => Number(item.v) !== 2);
    entry.entry.versions.push(version);
    let prediction = {};
    try {
      prediction = JSON.parse(await readFile(path.join(RAW, `${entry.entry.id}.prediction.json`), "utf8"));
    } catch {
      prediction = {};
    }
    entry.entry.takes = (entry.entry.takes || []).filter((item) => Number(item.v) !== 2);
    entry.entry.takes.push({
      v: 2,
      run: "out/base-pack/b7/retakes",
      file: prompt.file,
      prediction_id: prediction.id ?? null,
      cost: await costFor(entry.entry.id, costRows),
      verdict: null,
      defects: [],
      note: `round-trip retake; cut frames ${record.cut_frames.join("-")} from ${record.source}; ${record.frames} final frames; no verdict`,
      prompt: prompt.prompt,
      processed: record.output,
      flags: record.flags,
      metrics: {
        mask_width_ratio: record.flags.mask_width_ratio,
        mask_height_ratio: record.flags.mask_height_ratio,
        mask_area_ratio: record.flags.mask_area_ratio,
        motion_first_second: record.flags.motion_first_second,
        motion_first_second_after_enter: record.flags.motion_first_second_after_enter,
        room_mae: record.flags.room_mae,
        room_max: record.flags.room_max,
      },
      vision: { identity: record.identity, action: record.action, empty_validation: record.empty_validation, candidates: record.candidates },
    });
    await writeEntryFile(entry.file, entry.entry);
    console.log(`[library] ${entry.entry.id} v2 + take v2`);
  }
}

async function runGates(records) {
  const ids = records.filter((record) => record.clean).map((record) => record.id);
  if (!ids.length) return;
  try {
    console.log("\n[hump]");
    await runProcess(process.execPath, [
      path.join(ROOT, "scripts", "pack", "hump_gate.mjs"),
      path.join(OUT, "hump.json"),
      path.join(CLIPS),
      "--verify", path.join(BOOKEND, "verify.json"),
    ], { inherit: true });
  } catch (error) {
    console.log(`[hump] failed: ${error.message}`);
  }
  try {
    console.log("\n[boundary]");
    await runProcess(process.execPath, [
      path.join(ROOT, "scripts", "b7_boundary_gate.mjs"),
      "--bookend", BOOKEND,
      "--verify", path.join(TRIPS_BOOKEND, "verify.json"),
      "--label", "retakes",
      "--out", path.join(OUT, "boundary.json"),
    ], { inherit: true });
  } catch (error) {
    console.log(`[boundary] failed: ${error.message}`);
  }
  try {
    console.log("\n[lightmap]");
    await runProcess(process.execPath, [
      path.join(ROOT, "scripts", "pack", "lightmap_gate.mjs"),
      "--out", path.join(OUT, "lightmap-gate.json"),
      "--before", CUT_RAW,
      "--after", CLIPS,
      "--verify", path.join(BOOKEND, "verify.json"),
      "--label", "retakes",
      "--only", ids.join(","),
    ], { inherit: true });
  } catch (error) {
    console.log(`[lightmap] failed: ${error.message}`);
  }
}

async function buildReview() {
  console.log("\n[review]");
  try {
    await runProcess(process.execPath, [
      path.join(ROOT, "scripts", "review", "build_review.mjs"),
      OUT,
      "--clips", "bookend/clips",
      "--raw-all",
      "--raw-dir", "raw",
      "--bases", path.join(OUT, "cut.manifest.json"),
      "--chains", path.join(OUT, "cut.manifest.json"),
    ], { inherit: true });
  } catch (error) {
    console.log(`[review] failed: ${error.message}`);
  }
}

async function copyCandidateRaw(records) {
  // Keep the head/tail candidates visible in the review list without turning
  // them into accepted library clips.
  for (const record of records) {
    if (!record.clean) continue;
    for (const candidate of record.candidates) {
      if (!candidate.raw) continue;
      const src = path.join(ROOT, candidate.raw);
      if (!(await exists(src))) continue;
      const dst = path.join(RAW, path.basename(candidate.raw));
      if (!(await exists(dst))) await writeFile(dst, await readFile(src));
    }
  }
}

await main();
