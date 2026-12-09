#!/usr/bin/env node
// Batch 6 stage B: retake the bowls_a eating pose (up to two takes).
// Same pipeline as stage A: Seedance 2.0 6 s first-frame-only from the
// standing canon, ECC dezoom against the static room, dog mask, room paste.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { access, appendFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import sharp from "sharp";
import { fal } from "@fal-ai/client";
import {
  H,
  W,
  affineScale,
  dilate,
  distanceToSeed,
  fitAffineEcc,
  gray,
  readRgb,
  smoothstep,
  warpMask,
  warpRgb,
  writeMask,
  writeRgb,
} from "./lib_ecc.mjs";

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

const OUT = path.join(ROOT, "out", "base-pack", "b7");
const POSES = path.join(OUT, "poses");
const RAW = path.join(POSES, "raw");
const FRAMES = path.join(POSES, "frames");
const MASKS = path.join(POSES, "masks");
const CROPS = path.join(POSES, "crops");
const VISION = path.join(POSES, "vision");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(POSES, "metrics.json");
const METRICS_CSV = path.join(POSES, "metrics.csv");
const CONTACT = path.join(POSES, "contact_sheet.jpg");

const START = "out/base-pack/b1/bookend/canon/day_standing.png";
const PLATE = "out/base-pack/b4/plates/day_empty.png";

const MODEL = "bytedance/seedance-2.0";
const RATE_USD_S = 0.3024;
const CAP_USD = 6.0;
const RUN_TAG = "b7-poses";
const DURATION = 8;
const REP_API = "https://api.replicate.com/v1";
const SEG_MODEL = "schananas/grounded_sam";
const SEG_VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const SEG_EST = 0.01;
const SEG_RATE = 0.01;
const VISION_MODEL = "openai/gpt-4o";
const VISION_EST = 0.005;

const CROP_X0 = 80;
const CROP_X1 = 640;
const CROP_Y0 = 18;
const CROP_Y1 = 1262;
const DOCK_TOP = 1160;
const DOG_DILATE = 30;
const ZONE_CORE = 30;
const ZONE_FEATHER = 12;
const MIN_DOG_AREA = 400;
const STATIC_ECC_DILATE = 30;

const TOY_ACTION =
  "The action starts immediately, in the first second. The dog hops off the blue-and-white striped cushion onto the floor, runs out past the right edge of the frame, then comes back in from the right edge already carrying a small red rope toy in his mouth. He walks back to the cushion, hops up onto it, turns to face the viewer and stands on the cushion holding the small red rope toy in his mouth, looking at the viewer. The red rope toy is already in his mouth when he comes back in; it never appears from nowhere or floats by itself. Only the dog moves, and he leaves the picture only past the right edge. His long floppy ears stay soft and hang down, and his ears never stand upright. His tail stays thin and smooth and never looks fluffy. The collar tag stays plain and blank. No people and no hands.";

const TAKES = [
  { key: "toy_a", action: TOY_ACTION, expect: "standing on the striped cushion holding the small red rope toy in his mouth, looking at the viewer" },
  { key: "toy_b", action: TOY_ACTION, expect: "standing on the striped cushion holding the small red rope toy in his mouth, looking at the viewer" },
];

const CHARACTER =
  "Keep the dog exactly the same dog as in the first image: a small long-bodied black-and-tan dachshund with a black spiked collar and a plain blank round silver tag. The tag stays completely blank, with no text, letters, numbers or logo. His long floppy ears stay soft and hang down; they never stand upright. His tail stays thin and smooth and never looks fluffy. He wears no clothing, harness or other accessory. No people and no hands.";

const STILLNESS =
  "Static tripod shot. Only the dog moves. The room, the armchair, the plaid blanket, the wooden door, the hanging leash, the two bowls and the blue-and-white striped cushion remain completely frozen, rigid, and locked in position. Natural real-time pace, not slow motion, no sudden snaps. Nothing new appears in the room: no people, no hands, no extra objects, and no changes to the furniture, door, leash, bowls or cushion. The dog starts in exactly the first image pose, standing on the cushion, and ends in the pose described above. The camera does not move, zoom, pan, tilt or rotate. Keep the whole dog inside the picture with a margin from the edges and the bottom of the frame, except when he passes out of the right edge.";

let spent = 0;
const now = () => new Date().toISOString();
const money = (value) => Number(value.toFixed(4)).toFixed(4);
const round6 = (value) => Number(value.toFixed(6));
const log = (...parts) => console.log(now(), ...parts);

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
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
  log(`[budget] ${label}: +$${money(estimate)} -> $${money(projected)} / cap $${money(CAP_USD)}`);
  if (projected > CAP_USD + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(CAP_USD)}`);
}

function settle(estimate, actual) {
  spent = round6(spent - estimate + (actual ?? estimate));
}

function runProcess(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stderr, buffer: Buffer.concat(chunks) }));
  });
}

async function probeInfo(file) {
  const { code, buffer, stderr } = await runProcess(ffprobe, [
    "-v", "error",
    "-select_streams", "v:0",
    "-count_frames",
    "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
    "-of", "json",
    file,
  ]);
  if (code !== 0) throw new Error(`ffprobe ${file}: ${stderr.slice(-800)}`);
  const data = JSON.parse(buffer.toString("utf8"));
  const stream = data.streams?.[0] ?? {};
  const rate = String(stream.r_frame_rate ?? "24/1").split("/").map(Number);
  const fps = rate.length === 2 && rate[1] ? rate[0] / rate[1] : rate[0];
  return {
    width: Number(stream.width),
    height: Number(stream.height),
    fps: Number.isFinite(fps) && fps > 0 ? fps : 24,
    frames: Number(stream.nb_read_frames ?? 0),
  };
}

async function extractFrame(file, index, outFile) {
  await runProcess(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", file,
    "-vf", `select=eq(n\\,${index})`,
    "-vsync", "0",
    "-frames:v", "1",
    outFile,
  ]);
  if (!(await exists(outFile))) throw new Error(`cannot extract frame ${index} of ${file}`);
}

async function loadMaskFile(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== W || info.height !== H) throw new Error(`${file}: mask is ${info.width}x${info.height}`);
  const mask = new Uint8Array(W * H);
  let max = 0;
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * info.channels;
    const luma = info.channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
    if (luma > max) max = luma;
  }
  const threshold = max <= 1 ? 0.5 : 127;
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

function keepLargeComponents(mask, minArea) {
  const seen = new Uint8Array(W * H);
  const keep = new Uint8Array(W * H);
  const stack = new Int32Array(W * H);
  const component = new Int32Array(W * H);
  for (let start = 0; start < mask.length; start += 1) {
    if (!mask[start] || seen[start]) continue;
    let top = 0;
    let count = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top) {
      const p = stack[--top];
      component[count++] = p;
      const x = p % W;
      const y = (p - x) / W;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (!dx && !dy) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const q = ny * W + nx;
          if (mask[q] && !seen[q]) {
            seen[q] = 1;
            stack[top++] = q;
          }
        }
      }
    }
    if (count >= minArea) {
      for (let i = 0; i < count; i += 1) keep[component[i]] = 1;
    }
  }
  return keep;
}

function selectDogMask(mask) {
  const kept = keepLargeComponents(mask, MIN_DOG_AREA);
  const box = bbox(kept);
  if (!box) return kept;
  if (box.width <= W * 0.8 && box.height <= H * 0.9) return kept;
  const seen = new Uint8Array(W * H);
  const stack = new Int32Array(W * H);
  const component = new Int32Array(W * H);
  let best = null;
  for (let start = 0; start < mask.length; start += 1) {
    if (!mask[start] || seen[start]) continue;
    let top = 0;
    let count = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top) {
      const p = stack[--top];
      component[count++] = p;
      const x = p % W;
      const y = (p - x) / W;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (!dx && !dy) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const q = ny * W + nx;
          if (mask[q] && !seen[q]) {
            seen[q] = 1;
            stack[top++] = q;
          }
        }
      }
    }
    if (!best || count > best.count) best = { count, pixels: component.slice(0, count) };
  }
  if (!best) return kept;
  const out = new Uint8Array(W * H);
  for (let i = 0; i < best.count; i += 1) out[best.pixels[i]] = 1;
  return out;
}

function areaOf(mask) {
  let area = 0;
  for (let p = 0; p < mask.length; p += 1) if (mask[p]) area += 1;
  return area;
}

function applyGain(data, gain) {
  const out = Buffer.from(data);
  for (let o = 0; o < out.length; o += 3) {
    for (let c = 0; c < 3; c += 1) {
      out[o + c] = Math.max(0, Math.min(255, Math.round(out[o + c] * gain[c])));
    }
  }
  return out;
}

function median(values) {
  if (!values.length) return 0;
  const sorted = Float64Array.from(values).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function computeGain(warped, plate, dogMask) {
  const exclude = dilate(dogMask, W, H, 40);
  const pixels = [];
  for (let y = 120; y < 340; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const p = y * W + x;
      if (p % 7) continue;
      if (!exclude[p]) pixels.push(p);
    }
  }
  for (let y = 380; y < 1050; y += 1) {
    for (let x = 0; x < 25; x += 1) {
      const p = y * W + x;
      if (p % 7) continue;
      if (!exclude[p]) pixels.push(p);
    }
  }
  if (pixels.length < 500) return { gain: [1, 1, 1], samples: pixels.length, warped: [0, 0, 0], plate: [0, 0, 0] };
  const warpedValues = [[], [], []];
  const plateValues = [[], [], []];
  for (const p of pixels) {
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      warpedValues[c].push(warped[o + c]);
      plateValues[c].push(plate[o + c]);
    }
  }
  const warpedMedian = warpedValues.map((values) => median(values));
  const plateMedian = plateValues.map((values) => median(values));
  const gain = plateMedian.map((value, c) => Number(Math.max(0.8, Math.min(1.25, value / Math.max(1, warpedMedian[c]))).toFixed(6)));
  return {
    gain,
    samples: pixels.length,
    warped: warpedMedian.map((value) => Number(value.toFixed(3))),
    plate: plateMedian.map((value) => Number(value.toFixed(3))),
  };
}

function compositeRoom(warped, plate, dogMask) {
  const dist = distanceToSeed(dogMask, W, H);
  const weights = new Float32Array(W * H);
  const out = Buffer.alloc(W * H * 3);
  let zonePixels = 0;
  for (let p = 0; p < weights.length; p += 1) {
    const d = dist[p];
    let weight = 0;
    if (d <= ZONE_CORE) weight = 1;
    else if (d <= ZONE_CORE + ZONE_FEATHER) weight = 1 - smoothstep((d - ZONE_CORE) / ZONE_FEATHER);
    weights[p] = weight;
    if (weight > 0) zonePixels += 1;
    const o = p * 3;
    if (weight <= 0) {
      out[o] = plate[o];
      out[o + 1] = plate[o + 1];
      out[o + 2] = plate[o + 2];
      continue;
    }
    for (let c = 0; c < 3; c += 1) {
      out[o + c] = Math.round(plate[o + c] * (1 - weight) + warped[o + c] * weight);
    }
  }
  return { out, weights, dist, zonePixels };
}

function roomExactCheck(out, plate, weights) {
  let max = 0;
  let sum = 0;
  let pixels = 0;
  for (let p = 0; p < weights.length; p += 1) {
    if (weights[p] > 0) continue;
    const o = p * 3;
    let diff = 0;
    for (let c = 0; c < 3; c += 1) diff = Math.max(diff, Math.abs(out[o + c] - plate[o + c]));
    if (diff > max) max = diff;
    sum += diff;
    pixels += 1;
  }
  return { max, mae: pixels ? Number((sum / pixels).toFixed(6)) : 0, pixels };
}

function insideCrop(box) {
  const insideX = box.minx >= CROP_X0 && box.maxx <= CROP_X1;
  const insideY = box.miny >= CROP_Y0 && box.maxy <= CROP_Y1;
  const dockClear = box.maxy <= DOCK_TOP;
  return {
    crop: { x0: CROP_X0, x1: CROP_X1, y0: CROP_Y0, y1: CROP_Y1, dock_top: DOCK_TOP },
    inside_x: insideX,
    inside_y: insideY,
    dock_clear: dockClear,
    inside_crop: insideX && insideY && dockClear,
    left_margin: box.minx - CROP_X0,
    right_margin: CROP_X1 - box.maxx,
    top_margin: box.miny - CROP_Y0,
    bottom_margin: CROP_Y1 - box.maxy,
    dock_margin: DOCK_TOP - box.maxy,
  };
}

function predictionCost(prediction) {
  const metrics = prediction?.metrics ?? {};
  for (const value of [prediction?.cost, prediction?.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

function outputUrl(prediction) {
  const output = prediction?.output;
  if (typeof output === "string" && output) return output;
  if (Array.isArray(output)) {
    const url = output.find((value) => typeof value === "string" && value);
    if (url) return url;
  }
  throw new Error("replicate returned no output URL");
}

function repHeaders() {
  return { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" };
}

async function repCreate(modelOrVersion, input) {
  const url = modelOrVersion.model ? `${REP_API}/models/${modelOrVersion.model}/predictions` : `${REP_API}/predictions`;
  const body = modelOrVersion.version ? { version: modelOrVersion.version, input } : { input };
  for (let waits = 0; ; waits += 1) {
    const res = await fetch(url, { method: "POST", headers: repHeaders(), body: JSON.stringify(body) });
    if (res.status === 429 && waits < 10) {
      await new Promise((resolve) => setTimeout(resolve, 20000 * (waits + 1)));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 600)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function repWait(id, timeoutMs = 30 * 60 * 1000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 4000));
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, { headers: repHeaders() });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status ?? "").toLowerCase();
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${String(data.error ?? "")}`);
  }
  throw new Error("replicate prediction timed out");
}

async function uploadImage(file, mime = "image/png") {
  const buffer = await readFile(file);
  return fal.storage.upload(new Blob([buffer], { type: mime }));
}

async function generateTake(take) {
  const estimate = Number((DURATION * RATE_USD_S).toFixed(4));
  const rawFile = path.join(RAW, `${take.key}.mp4`);
  const predictionFile = path.join(RAW, `${take.key}.prediction.json`);
  if (await exists(rawFile)) {
    let prediction = null;
    if (await exists(predictionFile)) prediction = JSON.parse(await readFile(predictionFile, "utf8"));
    const actual = prediction ? predictionCost(prediction) : null;
    const cost = actual ?? estimate;
    spent = round6(spent + cost);
    log(`[${take.key}] raw exists, reusing ($${money(cost)})`);
    return { rawFile, cost, estimate, actual, prediction, reused: true };
  }
  let final = null;
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    let predictionId = null;
    let prediction = null;
    try {
      before(take.key, estimate);
      const image = await uploadImage(path.resolve(ROOT, START));
      log(`[${take.key}] Seedance ${DURATION}s first-frame-only attempt ${attempt}`);
      predictionId = await repCreate(
        { model: MODEL },
        {
          image,
          prompt: `${take.action} ${CHARACTER} ${STILLNESS}`,
          duration: DURATION,
          resolution: "720p",
          aspect_ratio: "9:16",
          generate_audio: false,
        },
      );
      prediction = await repWait(predictionId);
      const download = await fetch(outputUrl(prediction));
      if (!download.ok) throw new Error(`download ${download.status}`);
      await writeFile(rawFile, Buffer.from(await download.arrayBuffer()));
      await writeFile(predictionFile, `${JSON.stringify(prediction, null, 2)}\n`, "utf8");
      const actual = predictionCost(prediction);
      settle(estimate, actual);
      const cost = actual ?? estimate;
      await appendCost({
        timestamp: now(),
        label: `Seedance b7 ${take.key}`,
        provider: "replicate",
        model: MODEL,
        estimate_usd: estimate,
        actual_usd: actual == null ? "" : actual,
        job_id: predictionId,
        status: "ok",
        output: path.relative(ROOT, rawFile).replaceAll("\\", "/"),
        note: `run=${RUN_TAG}; duration=${DURATION}s; first_frame_only; no_last_frame; 720p; 9:16; no_audio; attempt=${attempt}`,
      });
      log(`[${take.key}] raw -> ${path.relative(ROOT, rawFile)} cost $${money(cost)}${actual == null ? " (estimate)" : ""}`);
      final = { rawFile, cost, estimate, actual, prediction, reused: false };
      break;
    } catch (error) {
      const actual = prediction ? predictionCost(prediction) : null;
      const cost = actual ?? estimate;
      spent = round6(spent + cost);
      await appendCost({
        timestamp: now(),
        label: `Seedance b7 ${take.key}`,
        provider: "replicate",
        model: MODEL,
        estimate_usd: estimate,
        actual_usd: actual == null ? "" : actual,
        job_id: predictionId || "",
        status: attempt >= 2 ? "rejected" : "retry",
        output: "",
        note: `run=${RUN_TAG}; duration=${DURATION}s; attempt=${attempt}; ${String(error.message || error).slice(0, 400)}`,
      });
      log(`[${take.key}] attempt ${attempt} failed: ${error.message}`);
      if (attempt >= 2) throw error;
      if (spent + estimate > CAP_USD) throw new Error(`${take.key}: retry would exceed the budget cap`);
      await new Promise((resolve) => setTimeout(resolve, 5000));
    }
  }
  if (!final) throw new Error(`${take.key}: no final take`);
  return final;
}

async function segmentDog(inputFile, outFile, label, maskPrompt = "dog") {
  if (await exists(outFile)) {
    log(`[seg] ${label} mask exists`);
    return outFile;
  }
  before(label, SEG_EST);
  const entry = {
    timestamp: now(),
    label: `GroundedSAM ${label}`,
    provider: "replicate",
    model: SEG_MODEL,
    estimate_usd: SEG_EST,
    actual_usd: "",
    job_id: "",
    status: "planned",
    output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
    note: `run=${RUN_TAG}`,
  };
  try {
    const image = await uploadImage(inputFile);
    const id = await repCreate(
      { version: SEG_VERSION },
      {
        image,
        mask_prompt: maskPrompt,
        negative_mask_prompt: "cushion, armchair, plaid, blanket, room, bowls, door",
        adjustment_factor: 0,
      },
    );
    entry.job_id = id;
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
      bin[p] = luma > 64 ? 255 : 0;
    }
    await sharp(bin, { raw: { width: info.width, height: info.height, channels: 1 } }).png().toFile(outFile);
    const predict = Number(prediction.metrics?.predict_time ?? 0);
    const actual = predictionCost(prediction) ?? Number((predict * SEG_RATE).toFixed(4));
    settle(SEG_EST, actual);
    entry.actual_usd = actual;
    entry.status = "ok";
    entry.note = `run=${RUN_TAG}; predict_time=${predict.toFixed(2)}s`;
    await appendCost(entry);
    log(`[seg] ${label} -> ${path.relative(ROOT, outFile)} $${money(actual)}`);
    return outFile;
  } catch (error) {
    settle(SEG_EST, 0);
    entry.status = "failed";
    entry.note = `run=${RUN_TAG}; ${error instanceof Error ? error.message.slice(0, 300) : String(error)}`;
    await appendCost(entry);
    throw error;
  }
}

async function visionCheck(label, imageFiles, outFile, prompt) {
  if (await exists(outFile)) {
    log(`[vision] ${label} exists`);
    return JSON.parse(await readFile(outFile, "utf8"));
  }
  before(`vision ${label}`, VISION_EST);
  const entry = {
    timestamp: now(),
    label: `GPT-4o b7 ${label}`,
    provider: "replicate",
    model: VISION_MODEL,
    estimate_usd: VISION_EST,
    actual_usd: "",
    job_id: "",
    status: "planned",
    output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
    note: `run=${RUN_TAG}`,
  };
  try {
    const images = [];
    for (const file of imageFiles) images.push(await uploadImage(file));
    const id = await repCreate(
      { model: VISION_MODEL },
      { prompt, image_input: images, temperature: 0.1, max_completion_tokens: 1024 },
    );
    entry.job_id = id;
    const prediction = await repWait(id);
    const output = prediction.output;
    const text = Array.isArray(output) ? output.map(String).join("") : String(output ?? "");
    const match = text.match(/\{[\s\S]*\}/);
    const parsed = match ? JSON.parse(match[0]) : null;
    if (!parsed) throw new Error("vision returned no JSON");
    const actual = predictionCost(prediction);
    settle(VISION_EST, actual);
    entry.actual_usd = actual ?? "";
    entry.status = "ok";
    entry.note = `run=${RUN_TAG}; ${text.length} chars`;
    await appendCost(entry);
    await writeFile(outFile, `${JSON.stringify({ raw: text, parsed }, null, 2)}\n`, "utf8");
    log(`[vision] ${label} -> ${path.relative(ROOT, outFile)}`);
    return { raw: text, parsed };
  } catch (error) {
    settle(VISION_EST, 0);
    entry.status = "failed";
    entry.note = `run=${RUN_TAG}; ${error instanceof Error ? error.message.slice(0, 300) : String(error)}`;
    await appendCost(entry);
    log(`[vision] FAILED ${label}: ${entry.note}`);
    return null;
  }
}

async function makeCrop3x(alignedData, box, outFile) {
  const pad = 24;
  const left = Math.max(0, box.minx - pad);
  const top = Math.max(0, box.miny - pad);
  const width = Math.min(W - left, box.width + pad * 2);
  const height = Math.min(H - top, box.height + pad * 2);
  await sharp(alignedData, { raw: { width: W, height: H, channels: 3 } })
    .extract({ left, top, width, height })
    .resize(width * 3, height * 3, { kernel: "lanczos3" })
    .png({ compressionLevel: 6 })
    .toFile(outFile);
  return { left, top, width, height };
}

function unionMask(a, b) {
  const out = new Uint8Array(a.length);
  for (let p = 0; p < out.length; p += 1) out[p] = a[p] || b[p] ? 1 : 0;
  return out;
}

async function processTake(take, gen, standing) {
  const info = await probeInfo(gen.rawFile);
  if (info.width !== W || info.height !== H) throw new Error(`${take.key}: raw is ${info.width}x${info.height}, expected ${W}x${H}`);
  const lastIndex = Math.max(0, info.frames - 1);
  const lastRawFile = path.join(FRAMES, `${take.key}_last_raw.png`);
  await extractFrame(gen.rawFile, lastIndex, lastRawFile);
  const firstRawFile = path.join(FRAMES, `${take.key}_first_raw.png`);
  await extractFrame(gen.rawFile, 0, firstRawFile);

  const rawLast = await readRgb(lastRawFile);
  const canon = await readRgb(path.resolve(ROOT, START));
  const plate = await readRgb(path.resolve(ROOT, PLATE));

  const dogRawFile = path.join(MASKS, `${take.key}_dog_raw.png`);
  await segmentDog(lastRawFile, dogRawFile, `${take.key}_dog_raw`, "dog");
  let dogRaw = await loadMaskFile(dogRawFile);
  dogRaw = selectDogMask(dogRaw);
  const rawArea = areaOf(dogRaw);
  if (rawArea < MIN_DOG_AREA) throw new Error(`${take.key}: dog mask only ${rawArea} px`);
  await writeMask(dogRaw, W, H, dogRawFile);

  const toyRawFile = path.join(MASKS, `${take.key}_toy_raw.png`);
  await segmentDog(lastRawFile, toyRawFile, `${take.key}_toy_raw`, "small red rope toy");
  let toyRaw = await loadMaskFile(toyRawFile);
  toyRaw = selectDogMask(toyRaw);
  const toyRawArea = areaOf(toyRaw);
  const subjectRaw = unionMask(dogRaw, toyRaw);
  await writeMask(subjectRaw, W, H, path.join(MASKS, `${take.key}_subject_raw.png`));

  const exclude = dilate(subjectRaw, W, H, STATIC_ECC_DILATE);
  const staticMask = new Uint8Array(W * H);
  for (let y = 120; y < H - 20; y += 1) {
    for (let x = 5; x < W - 5; x += 1) {
      const p = y * W + x;
      if (!exclude[p]) staticMask[p] = 1;
    }
  }

  const fit = fitAffineEcc(
    gray(canon.data, W, H),
    gray(rawLast.data, W, H),
    staticMask,
    { levels: 4, maxIter: 100 },
  );
  const scale = affineScale(fit.p);
  const warped = warpRgb(rawLast.data, W, H, fit.p);
  let dogAligned = warpMask(dogRaw, W, H, fit.p);
  dogAligned = selectDogMask(dogAligned);
  const dogArea = areaOf(dogAligned);
  if (dogArea < MIN_DOG_AREA) throw new Error(`${take.key}: warped dog mask only ${dogArea} px`);
  let toyAligned = warpMask(toyRaw, W, H, fit.p);
  toyAligned = selectDogMask(toyAligned);
  const toyArea = areaOf(toyAligned);
  const toyUsable = toyArea >= 80 && toyArea <= 20000;
  const subjectAligned = toyUsable ? unionMask(dogAligned, toyAligned) : dogAligned;

  const gainInfo = computeGain(warped, plate.data, subjectAligned);
  const gained = applyGain(warped, gainInfo.gain);
  const comp = compositeRoom(gained, plate.data, subjectAligned);
  const room = roomExactCheck(comp.out, plate.data, comp.weights);

  const alignedFile = path.join(POSES, `${take.key}_aligned.png`);
  await writeRgb(comp.out, W, H, alignedFile);
  const dogMaskFile = path.join(MASKS, `${take.key}_dog_aligned.png`);
  await writeMask(dogAligned, W, H, dogMaskFile);
  const toyMaskFile = path.join(MASKS, `${take.key}_toy_aligned.png`);
  await writeMask(toyAligned, W, H, toyMaskFile);
  const subjectMaskFile = path.join(MASKS, `${take.key}_subject_aligned.png`);
  await writeMask(subjectAligned, W, H, subjectMaskFile);
  const zoneFile = path.join(MASKS, `${take.key}_zone.png`);
  const zone = new Uint8Array(W * H);
  for (let p = 0; p < zone.length; p += 1) zone[p] = comp.weights[p] > 0 ? 1 : 0;
  await writeMask(zone, W, H, zoneFile);

  const dogBox = bbox(dogAligned);
  const subjectBox = bbox(subjectAligned);
  if (!dogBox || !subjectBox) throw new Error(`${take.key}: no aligned subject bbox`);
  const cropInfo = await makeCrop3x(comp.out, subjectBox, path.join(CROPS, `${take.key}_crop3x.png`));
  const cropCheck = insideCrop(subjectBox);

  const standingBox = standing.box;
  const scaleCheck = {
    standing: standingBox,
    dog: dogBox,
    subject: subjectBox,
    width_ratio: round6(dogBox.width / standingBox.width),
    height_ratio: round6(dogBox.height / standingBox.height),
    area_ratio: round6(dogBox.area / standingBox.area),
  };

  const fullPrompt = `This is the last frame of a generated video of a small brown dachshund in a daylit room. The dog is supposed to end like this: ${take.expect}. The dog must keep the same look: black-and-tan dachshund, black spiked collar, a plain blank round silver tag (no text or logo), long floppy ears hanging down and never standing upright, thin smooth tail. The dog must stand on the blue-and-white striped cushion and hold a small red rope toy in his mouth.
Look at the image and answer only with a JSON object and no markdown:
{
  "dog_count": 1,
  "dog_place": "window | door | bowls | cushion | other | none",
  "end_pose_matches": true,
  "paws_on_cushion": true,
  "all_four_paws_on_cushion": true,
  "toy_visible": true,
  "toy_is_red_rope": true,
  "toy_in_mouth": true,
  "toy_clearly_held": true,
  "ears_erect": false,
  "tag_blank": true,
  "dog_fully_inside_frame": true,
  "room_unchanged": true,
  "new_objects_visible": false,
  "notes": ""
}
Ears are erect only if they point upward away from the head; soft floppy ears hanging down are NOT erect. Set paws_on_cushion true only if the paws visibly rest on the striped cushion. Set toy_in_mouth true only if the red rope toy is visibly held in the dog's mouth, not floating or lying separately.`;
  const full = await visionCheck(take.key, [alignedFile], path.join(VISION, `${take.key}.json`), fullPrompt);

  const detailPrompt = `This is a 3x crop of the last frame of a generated video of a small brown dachshund standing on a striped cushion. The dog is supposed to hold a small red rope toy in his mouth and look at the viewer.
Answer only with a JSON object and no markdown:
{
  "paws_on_cushion": true,
  "all_four_paws_on_cushion": true,
  "toy_visible": true,
  "toy_in_mouth": true,
  "toy_clearly_held": true,
  "no_extra_objects": true,
  "notes": ""
}
Set toy_in_mouth true only if the red rope toy is visibly held in the dog's mouth, not floating or lying separately.`;
  const detail = await visionCheck(`${take.key}_detail`, [path.join(CROPS, `${take.key}_crop3x.png`)], path.join(VISION, `${take.key}_detail.json`), detailPrompt);

  return {
    key: take.key,
    action: take.action,
    expect: take.expect,
    prompt: `${take.action} ${CHARACTER} ${STILLNESS}`,
    raw: path.relative(ROOT, gen.rawFile).replaceAll("\\", "/"),
    frames: {
      first_raw: path.relative(ROOT, firstRawFile).replaceAll("\\", "/"),
      last_raw: path.relative(ROOT, lastRawFile).replaceAll("\\", "/"),
      aligned: path.relative(ROOT, alignedFile).replaceAll("\\", "/"),
      crop3x: path.relative(ROOT, path.join(CROPS, `${take.key}_crop3x.png`)).replaceAll("\\", "/"),
    },
    masks: {
      dog_raw: path.relative(ROOT, dogRawFile).replaceAll("\\", "/"),
      toy_raw: path.relative(ROOT, toyRawFile).replaceAll("\\", "/"),
      subject_raw: path.relative(ROOT, path.join(MASKS, `${take.key}_subject_raw.png`)).replaceAll("\\", "/"),
      dog_aligned: path.relative(ROOT, dogMaskFile).replaceAll("\\", "/"),
      toy_aligned: path.relative(ROOT, toyMaskFile).replaceAll("\\", "/"),
      subject_aligned: path.relative(ROOT, subjectMaskFile).replaceAll("\\", "/"),
      zone: path.relative(ROOT, zoneFile).replaceAll("\\", "/"),
    },
    video: { width: info.width, height: info.height, fps: round6(info.fps), frames: info.frames, duration: round6(info.frames / info.fps) },
    dezoom: {
      affine: fit.p.map((value) => round6(value)),
      scale: round6(scale),
      shift_x: Number(fit.p[2].toFixed(3)),
      shift_y: Number(fit.p[5].toFixed(3)),
      cc: round6(fit.cc),
      iterations: fit.iterations,
      expected_scale: 1.0213,
      scale_ok: Math.abs(scale - 1.0213) <= 0.01,
    },
    gain: gainInfo,
    room_exact: room,
    zone_pixels: comp.zonePixels,
    dog: { box: dogBox, subject_box: subjectBox, area: dogArea, raw_area: rawArea, toy_area: toyArea, toy_raw_area: toyRawArea, zone: zoneFile },
    scale_check: scaleCheck,
    crop_check: cropCheck,
    crop: cropInfo,
    vision: full,
    detail,
    cost: { estimate_usd: gen.estimate, actual_usd: gen.actual },
  };
}

function passes(result) {
  const v = result.vision?.parsed;
  if (!v) return false;
  const d = result.detail?.parsed ?? {};
  const paws = d.paws_on_cushion ?? v.paws_on_cushion;
  const toyVisible = d.toy_visible ?? v.toy_visible;
  const toyMouth = d.toy_in_mouth ?? v.toy_in_mouth;
  return Boolean(
    v.end_pose_matches
    && v.dog_place === "cushion"
    && paws
    && toyVisible
    && toyMouth
    && v.room_unchanged
    && v.dog_fully_inside_frame
    && v.ears_erect === false
    && v.tag_blank
    && result.room_exact.max === 0,
  );
}

function score(result) {
  const v = result.vision?.parsed ?? {};
  const d = result.detail?.parsed ?? {};
  const paws = d.paws_on_cushion ?? v.paws_on_cushion;
  const toyVisible = d.toy_visible ?? v.toy_visible;
  const toyMouth = d.toy_in_mouth ?? v.toy_in_mouth;
  const toyClear = d.toy_clearly_held ?? v.toy_clearly_held;
  let value = 0;
  if (v.end_pose_matches) value += 8;
  if (v.dog_place === "cushion") value += 4;
  if (paws) value += 5;
  if (toyMouth) value += 8;
  if (toyVisible) value += 3;
  if (toyClear) value += 2;
  if (v.room_unchanged) value += 2;
  if (v.dog_fully_inside_frame) value += 1;
  if (v.tag_blank) value += 1;
  if (v.ears_erect === false) value += 1;
  if (result.room_exact.max === 0) value += 2;
  if (result.dezoom.scale_ok) value += 1;
  const sizeDev = Math.abs(result.scale_check.width_ratio - 1)
    + Math.abs(result.scale_check.height_ratio - 1)
    + Math.abs(result.scale_check.area_ratio - 1);
  value += Math.max(0, 3 - sizeDev);
  const bottom = result.dog.box.maxy;
  if (bottom >= 1070 && bottom <= 1170) value += 2;
  return value;
}

async function makeContactSheet(results) {
  const tileW = 300;
  const tileH = 533;
  const gap = 12;
  const margin = 20;
  const header = 120;
  const footer = 48;
  const width = margin * 2 + results.length * tileW + (results.length - 1) * gap;
  const height = header + tileH + footer;
  const scaleX = tileW / W;
  const scaleY = tileH / H;
  const composites = [];
  const svg = [];
  svg.push(`<text x="${margin}" y="28" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700">Batch 7 stage A - day_standing_toy pose candidates (last frame, dezoomed + room pasted)</text>`);
  svg.push(`<text x="${margin}" y="50" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="13">green = 20:9 phone crop x 80..640; dashed red = bottom launcher dock top y=1160; yellow = dog mask bbox</text>`);
  svg.push(`<text x="${margin}" y="68" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="13">two candidate takes; score = pose + paws on cushion + toy in mouth + size + room, no verdict</text>`);
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i];
    const left = margin + i * (tileW + gap);
    const top = header;
    const tile = await sharp(path.resolve(ROOT, r.frames.aligned))
      .resize(tileW, tileH, { fit: "fill" })
      .png()
      .toBuffer();
    composites.push({ input: tile, left, top });
    const box = r.dog.box;
    const bx0 = left + box.minx * scaleX;
    const bx1 = left + box.maxx * scaleX;
    const by0 = top + box.miny * scaleY;
    const by1 = top + box.maxy * scaleY;
    const cropColor = r.crop_check.inside_crop ? "#8fb7d8" : "#ff7b7b";
    svg.push(`<text x="${left}" y="${top - 48}" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">${r.key} В· ${passes(r) ? "PASS" : "MISS"}</text>`);
    svg.push(`<text x="${left}" y="${top - 31}" fill="#8fb7d8" font-family="Segoe UI, Arial, sans-serif" font-size="12">bbox ${box.width}x${box.height} В· scale ${r.dezoom.scale.toFixed(6)}</text>`);
    svg.push(`<text x="${left}" y="${top - 15}" fill="${cropColor}" font-family="Segoe UI, Arial, sans-serif" font-size="12">phone crop ${r.crop_check.inside_crop ? "yes" : "NO"} В· dock ${r.crop_check.dock_clear ? "clear" : "UNDER"}</text>`);
    svg.push(`<line x1="${left + CROP_X0 * scaleX}" y1="${top}" x2="${left + CROP_X0 * scaleX}" y2="${top + tileH}" stroke="#38d66b" stroke-width="2"/>`);
    svg.push(`<line x1="${left + CROP_X1 * scaleX}" y1="${top}" x2="${left + CROP_X1 * scaleX}" y2="${top + tileH}" stroke="#38d66b" stroke-width="2"/>`);
    svg.push(`<line x1="${left}" y1="${top + DOCK_TOP * scaleY}" x2="${left + tileW}" y2="${top + DOCK_TOP * scaleY}" stroke="#ff5d5d" stroke-width="2" stroke-dasharray="7 5"/>`);
    svg.push(`<rect x="${bx0}" y="${by0}" width="${Math.max(2, bx1 - bx0)}" height="${Math.max(2, by1 - by0)}" fill="none" stroke="#ffd84d" stroke-width="2"/>`);
  }
  svg.push(`<text x="${margin}" y="${height - 18}" fill="#6f7882" font-family="Segoe UI, Arial, sans-serif" font-size="12">PASS = standing on the cushion looking at the viewer, paws on the cushion, red rope toy clearly in the mouth, room locked (full-frame + 3x crop VLM).</text>`);
  const overlay = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`);
  await sharp({
    create: { width, height, channels: 3, background: { r: 20, g: 22, b: 26 } },
  })
    .composite([...composites, { input: overlay, left: 0, top: 0 }])
    .jpeg({ quality: 92 })
    .toFile(CONTACT);
  return CONTACT;
}

function csvCellRow(values) {
  return values.map((value) => {
    const text = String(value ?? "");
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }).join(",");
}

async function ledgerSpend() {
  if (!(await exists(COSTS))) return 0;
  const text = await readFile(COSTS, "utf8");
  let total = 0;
  for (const line of text.trim().split(/\r?\n/).slice(1)) {
    if (!line.includes(`run=${RUN_TAG}`)) continue;
    const cells = line.split(",");
    const estimate = Number(cells[4]);
    const actual = Number(cells[5]);
    total += Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
  }
  return total;
}

async function writeMetrics(results, best) {
  const out = {
    generated_at: now(),
    run: RUN_TAG,
    model: MODEL,
    start: START,
    plate: PLATE,
    generation: { duration_s: DURATION, resolution: "720p", aspect_ratio: "9:16", audio: false, first_frame_only: true },
    results,
    best: best ? { key: best.key, score: score(best), passes: passes(best), aligned: best.frames.aligned, subject_mask: best.masks.subject_aligned } : null,
    stop: best && passes(best) ? null : "both takes missed the day_standing_toy pose",
    spend: { cap_usd: CAP_USD, spent_usd: round6(await ledgerSpend()) },
  };
  await writeFile(METRICS, `${JSON.stringify(out, null, 2)}\n`, "utf8");
  const header = [
    "key", "pass", "score", "ecc_scale", "shift_x", "shift_y", "ecc_cc",
    "room_max_outside", "room_mae_outside", "dog_w", "dog_h", "dog_area", "toy_area", "subject_w", "subject_h",
    "scale_w_ratio", "scale_h_ratio", "scale_area_ratio",
    "inside_crop", "dock_clear", "place", "end_pose", "paws_on_cushion", "toy_visible", "toy_in_mouth", "toy_clear",
    "ears_erect", "tag_blank", "room_unchanged",
    "aligned", "crop3x",
  ].join(",");
  const rows = results.map((r) => {
    const v = r.vision?.parsed ?? {};
    const d = r.detail?.parsed ?? {};
    return csvCellRow([
      r.key, passes(r), score(r).toFixed(3), r.dezoom.scale, r.dezoom.shift_x, r.dezoom.shift_y, r.dezoom.cc,
      r.room_exact.max, r.room_exact.mae, r.dog.box.width, r.dog.box.height, r.dog.area, r.dog.toy_area,
      r.dog.subject_box.width, r.dog.subject_box.height,
      r.scale_check.width_ratio, r.scale_check.height_ratio, r.scale_check.area_ratio,
      r.crop_check.inside_crop, r.crop_check.dock_clear,
      v.dog_place ?? "", v.end_pose_matches ?? "", d.paws_on_cushion ?? v.paws_on_cushion ?? "",
      d.toy_visible ?? v.toy_visible ?? "", d.toy_in_mouth ?? v.toy_in_mouth ?? "",
      d.toy_clearly_held ?? v.toy_clearly_held ?? "",
      v.ears_erect ?? "", v.tag_blank ?? "", v.room_unchanged ?? "",
      r.frames.aligned, r.frames.crop3x,
    ]);
  });
  await writeFile(METRICS_CSV, `${header}\n${rows.join("\n")}\n`, "utf8");
}

async function main() {
  await Promise.all([RAW, FRAMES, MASKS, CROPS, VISION].map((dir) => mkdir(dir, { recursive: true })));
  if (process.argv.includes("--force")) {
    for (const file of [COSTS]) {
      if (await exists(file)) await rm(file, { force: true });
    }
  }

  const standingMaskFile = path.join(ROOT, "out", "base-pack", "b6", "poses", "masks", "standing_canon_dog.png");
  let standingMask = await loadMaskFile(standingMaskFile);
  standingMask = selectDogMask(standingMask);
  const standingBox = bbox(standingMask);
  if (!standingBox) throw new Error("could not measure the standing dog mask");
  const standing = { box: standingBox };

  const results = [];
  for (const take of TAKES) {
    log(`[take] ${take.key}`);
    const gen = await generateTake(take);
    const result = await processTake(take, gen, standing);
    results.push(result);
    log(`[take] ${take.key}: pass ${passes(result)} score ${score(result).toFixed(2)} scale ${result.dezoom.scale.toFixed(6)} roomMax ${result.room_exact.max} bbox ${result.dog.box.width}x${result.dog.box.height}`);
  }

  const best = [...results].sort((a, b) => score(b) - score(a))[0] ?? null;
  await writeMetrics(results, best);
  await makeContactSheet(results);
  log(`[best] ${best?.key ?? "none"} pass=${best ? passes(best) : false} score=${best ? score(best).toFixed(2) : "n/a"}`);
  log(`[spend] $${money(await ledgerSpend())} / cap $${money(CAP_USD)}`);
  if (!best || !passes(best)) {
    log("[stop] both takes missed the day_standing_toy pose; skip R-02/R-03/R-04 and report");
    process.exitCode = 2;
  }
}

await main();
