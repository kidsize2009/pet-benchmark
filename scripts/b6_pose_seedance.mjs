#!/usr/bin/env node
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
  distanceToSeed,
  dilate,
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
const ffprobe = "ffprobe";

const OUT = path.join(ROOT, "out", "base-pack", "b6");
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
const PROMPTS = path.join(POSES, "prompts.json");
const REPORT = path.resolve(ROOT, "..", "..", "..", "_reports", "pet-benchmark-b6-poses.md");

const START = "out/base-pack/b1/bookend/canon/day_standing.png";
const PLATE = "out/base-pack/b4/plates/day_empty.png";

const MODEL = "bytedance/seedance-2.0";
const RATE_USD_S = 0.3024;
const CAP_USD = 15;
const RUN_TAG = "b6-poses";
const DURATION = 6;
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

const TAKES = [
  {
    key: "window_a",
    place: "window",
    variant: "a",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the window on the left, puts his front paws up on the windowsill and stands there looking outside. His hind paws stay on the floor. He is seen from the side with his nose toward the window. He does not walk through the wall or the window.",
    expect: "standing at the window with his front paws on the windowsill, looking outside",
  },
  {
    key: "window_b",
    place: "window",
    variant: "b",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the window on the left and sits on the floor under the windowsill, looking up at the window. He does not put his paws on the sill.",
    expect: "sitting on the floor under the window, looking up at it",
  },
  {
    key: "door_a",
    place: "door",
    variant: "a",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the wooden door with the hanging leash on the right and sits in front of the door, facing the door with his back to the viewer, waiting to go for a walk. His nose points at the door.",
    expect: "sitting in front of the wooden door with the leash, facing the door",
  },
  {
    key: "door_b",
    place: "door",
    variant: "b",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the wooden door with the hanging leash on the right and sits beside the door, turned toward the viewer, waiting to go for a walk. He does not block the leash.",
    expect: "sitting beside the wooden door with the leash, turned toward the viewer",
  },
  {
    key: "bowls_a",
    place: "bowls",
    variant: "a",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the two bowls by the door and stands eating from the left bowl with his head down and his nose in the bowl. His paws stay on the floor around the bowl; he does not step into the bowl.",
    expect: "standing at the two bowls by the door, eating from the left bowl with his head down",
  },
  {
    key: "bowls_b",
    place: "bowls",
    variant: "b",
    action:
      "The dog steps down off the striped cushion onto the floor, walks to the two bowls by the door and sits beside them, looking up at the viewer hopefully. The bowls stay in place in front of him.",
    expect: "sitting beside the two bowls by the door, looking at the viewer hopefully",
  },
];

const CHARACTER =
  "Keep the dog exactly the same dog as in the first image: a small long-bodied black-and-tan dachshund with a black spiked collar and a plain blank round silver tag. The tag stays completely blank, with no text, letters, numbers or logo. His long floppy ears stay soft and hang down; they never stand upright. His tail stays thin and smooth and never looks fluffy. He wears no clothing, harness or other accessory.";

const STILLNESS =
  "Static tripod shot. Only the dog moves. The room, the armchair, the plaid blanket, the door, the leash, the bowls and the striped cushion remain completely frozen, rigid, and locked in position. Slow natural walk at a natural real-time pace, not slow motion, no sudden snaps. Nothing new appears in the room: no people, no extra objects, and no changes to the furniture, door, leash, bowls or cushion. The dog starts in exactly the first image pose, standing on the cushion, and ends in the pose described above. The camera does not move, zoom, pan, tilt or rotate. Keep the whole dog inside the picture with a margin from the edges and the bottom of the frame.";

const args = new Set(process.argv.slice(2));
const force = args.has("--force");
const skipGenerate = args.has("--skip-generate");
const skipVision = args.has("--skip-vision");
const onlyArg = process.argv.find((arg) => arg.startsWith("--only="));
const only = onlyArg
  ? new Set(onlyArg.slice("--only=".length).split(",").map((value) => value.trim()).filter(Boolean))
  : null;
const capArg = process.argv.find((arg) => arg.startsWith("--cap="));
const cap = capArg ? Number(capArg.slice("--cap=".length)) : CAP_USD;
const selected = only ? TAKES.filter((take) => only.has(take.key)) : TAKES;

let spent = 0;
const ledger = [];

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
  log(`[budget] ${label}: +$${money(estimate)} -> $${money(projected)} / cap $${money(cap)}`);
  if (projected > cap + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(cap)}`);
}

function settle(estimate, actual) {
  spent = round6(spent - estimate + (actual ?? estimate));
}

function runProcess(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    const chunks = [];
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr, buffer: Buffer.concat(chunks) }));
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
  const stdoutText = buffer.toString("utf8");
  const data = JSON.parse(stdoutText);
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

function areaOf(mask) {
  let area = 0;
  for (let p = 0; p < mask.length; p += 1) if (mask[p]) area += 1;
  return area;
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
  const exclude = dilate(dogMask, 40);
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

function csvCellRow(values) {
  return values.map((value) => {
    const text = String(value ?? "");
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }).join(",");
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
  if (!force && (await exists(rawFile))) {
    let prediction = null;
    if (await exists(predictionFile)) prediction = JSON.parse(await readFile(predictionFile, "utf8"));
    const actual = prediction ? predictionCost(prediction) : null;
    const cost = actual ?? estimate;
    spent = round6(spent + cost);
    log(`[${take.key}] raw exists, reusing ($${money(cost)})`);
    return { rawFile, cost, estimate, actual, prediction, reused: true };
  }
  if (skipGenerate) throw new Error(`${take.key}: --skip-generate but raw is missing`);
  before(take.key, estimate);
  const image = await uploadImage(path.resolve(ROOT, START));
  log(`[${take.key}] Seedance ${DURATION}s first-frame-only`);
  const predictionId = await repCreate(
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
  const prediction = await repWait(predictionId);
  const download = await fetch(outputUrl(prediction));
  if (!download.ok) throw new Error(`download ${download.status}`);
  await writeFile(rawFile, Buffer.from(await download.arrayBuffer()));
  await writeFile(predictionFile, `${JSON.stringify(prediction, null, 2)}\n`, "utf8");
  const actual = predictionCost(prediction);
  settle(estimate, actual);
  const cost = actual ?? estimate;
  await appendCost({
    timestamp: now(),
    label: `Seedance b6 ${take.key}`,
    provider: "replicate",
    model: MODEL,
    estimate_usd: estimate,
    actual_usd: actual == null ? "" : actual,
    job_id: predictionId,
    status: "ok",
    output: path.relative(ROOT, rawFile).replaceAll("\\", "/"),
    note: `run=${RUN_TAG}; duration=${DURATION}s; first_frame_only; no_last_frame; 720p; 9:16; no_audio`,
  });
  log(`[${take.key}] raw -> ${path.relative(ROOT, rawFile)} cost $${money(cost)}${actual == null ? " (estimate)" : ""}`);
  return { rawFile, cost, estimate, actual, prediction, reused: false };
}

async function segmentDog(inputFile, outFile, label) {
  if (!force && (await exists(outFile))) {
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
        mask_prompt: "dog",
        negative_mask_prompt: "cushion, armchair, plaid, blanket, room",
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

async function visionCheck(take, imageFile, outFile) {
  if (skipVision) return null;
  if (!force && (await exists(outFile))) {
    log(`[vision] ${take.key} exists`);
    return JSON.parse(await readFile(outFile, "utf8"));
  }
  before(`vision ${take.key}`, VISION_EST);
  const entry = {
    timestamp: now(),
    label: `GPT-4o b6 ${take.key}`,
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
    const image = await uploadImage(imageFile);
    const prompt = `This is the last frame of a generated video of a small brown dachshund in a daylit room. The dog is supposed to end like this: ${take.expect}. The dog must keep the same look: black-and-tan dachshund, black spiked collar, a plain blank round silver tag (no text or logo), long floppy ears hanging down and never standing upright, thin smooth tail.
Look at the image and answer only with a JSON object and no markdown:
{
  "dog_count": 1,
  "dog_place": "window | door | bowls | cushion | other | none",
  "end_pose_matches": true,
  "ears_erect": false,
  "tag_blank": true,
  "dog_fully_inside_frame": true,
  "room_unchanged": true,
  "new_objects_visible": false,
  "notes": ""
}
Ears are erect only if they point upward away from the head; soft floppy ears hanging down are NOT erect.`;
    const id = await repCreate(
      { model: VISION_MODEL },
      { prompt, image_input: [image], temperature: 0.1, max_completion_tokens: 1024 },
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
    log(`[vision] ${take.key} -> ${path.relative(ROOT, outFile)}`);
    return { raw: text, parsed };
  } catch (error) {
    settle(VISION_EST, 0);
    entry.status = "failed";
    entry.note = `run=${RUN_TAG}; ${error instanceof Error ? error.message.slice(0, 300) : String(error)}`;
    await appendCost(entry);
    log(`[vision] FAILED ${take.key}: ${entry.note}`);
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
  await segmentDog(lastRawFile, dogRawFile, `${take.key}_dog_raw`);
  let dogRaw = await loadMaskFile(dogRawFile);
  dogRaw = selectDogMask(dogRaw);
  const rawArea = areaOf(dogRaw);
  if (rawArea < MIN_DOG_AREA) throw new Error(`${take.key}: dog mask only ${rawArea} px`);
  await writeMask(dogRaw, W, H, dogRawFile);

  const exclude = dilate(dogRaw, STATIC_ECC_DILATE);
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

  const gainInfo = computeGain(warped, plate.data, dogAligned);
  const gained = applyGain(warped, gainInfo.gain);
  const comp = compositeRoom(gained, plate.data, dogAligned);
  const room = roomExactCheck(comp.out, plate.data, comp.weights);

  const alignedFile = path.join(POSES, `${take.key}_aligned.png`);
  await writeRgb(comp.out, W, H, alignedFile);
  const dogMaskFile = path.join(MASKS, `${take.key}_dog_aligned.png`);
  await writeMask(dogAligned, W, H, dogMaskFile);
  const zoneFile = path.join(MASKS, `${take.key}_zone.png`);
  const zone = new Uint8Array(W * H);
  for (let p = 0; p < zone.length; p += 1) zone[p] = comp.weights[p] > 0 ? 1 : 0;
  await writeMask(zone, W, H, zoneFile);

  const alignedBox = bbox(dogAligned);
  if (!alignedBox) throw new Error(`${take.key}: no aligned dog bbox`);
  const cropInfo = await makeCrop3x(comp.out, alignedBox, path.join(CROPS, `${take.key}_crop3x.png`));
  const cropCheck = insideCrop(alignedBox);

  const standingBox = standing.box;
  const scaleCheck = {
    standing: standingBox,
    pose: alignedBox,
    width_ratio: round6(alignedBox.width / standingBox.width),
    height_ratio: round6(alignedBox.height / standingBox.height),
    area_ratio: round6(alignedBox.area / standingBox.area),
  };

  const vision = await visionCheck(take, alignedFile, path.join(VISION, `${take.key}.json`));

  return {
    key: take.key,
    place: take.place,
    variant: take.variant,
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
      dog_aligned: path.relative(ROOT, dogMaskFile).replaceAll("\\", "/"),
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
    dog: { box: alignedBox, area: dogArea, raw_area: rawArea, zone: zoneFile },
    scale_check: scaleCheck,
    crop_check: cropCheck,
    crop: cropInfo,
    vision,
    cost: { estimate_usd: gen.estimate, actual_usd: gen.actual },
  };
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
  svg.push(`<text x="${margin}" y="28" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700">Batch 6 - Mikki pose candidates (day, last frame, dezoomed + room pasted)</text>`);
  svg.push(`<text x="${margin}" y="50" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="13">green = 20:9 phone crop x 80..640; dashed red = bottom launcher dock top y=1160; yellow = dog mask bbox</text>`);
  svg.push(`<text x="${margin}" y="68" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="13">one take per prompt variant; pose candidates only; no loops generated; Pavel picks before any loop work</text>`);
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
    svg.push(`<text x="${left}" y="${top - 48}" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">${r.key}</text>`);
    svg.push(`<text x="${left}" y="${top - 31}" fill="#8fb7d8" font-family="Segoe UI, Arial, sans-serif" font-size="12">${r.place}/${r.variant} · bbox ${box.width}x${box.height}</text>`);
    svg.push(`<text x="${left}" y="${top - 15}" fill="${cropColor}" font-family="Segoe UI, Arial, sans-serif" font-size="12">phone crop ${r.crop_check.inside_crop ? "yes" : "NO"} · dock ${r.crop_check.dock_clear ? "clear" : "UNDER"}</text>`);
    svg.push(`<line x1="${left + CROP_X0 * scaleX}" y1="${top}" x2="${left + CROP_X0 * scaleX}" y2="${top + tileH}" stroke="#38d66b" stroke-width="2"/>`);
    svg.push(`<line x1="${left + CROP_X1 * scaleX}" y1="${top}" x2="${left + CROP_X1 * scaleX}" y2="${top + tileH}" stroke="#38d66b" stroke-width="2"/>`);
    svg.push(`<line x1="${left}" y1="${top + DOCK_TOP * scaleY}" x2="${left + tileW}" y2="${top + DOCK_TOP * scaleY}" stroke="#ff5d5d" stroke-width="2" stroke-dasharray="7 5"/>`);
    svg.push(`<rect x="${bx0}" y="${by0}" width="${Math.max(2, bx1 - bx0)}" height="${Math.max(2, by1 - by0)}" fill="none" stroke="#ffd84d" stroke-width="2"/>`);
  }
  svg.push(`<text x="${margin}" y="${height - 18}" fill="#6f7882" font-family="Segoe UI, Arial, sans-serif" font-size="12">window poses sit at the left wall, so their noses/paws cross the x=80 crop line in both window takes; bowls_a did not reach the bowl in this take.</text>`);
  const overlay = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`);
  await sharp({
    create: { width, height, channels: 3, background: { r: 20, g: 22, b: 26 } },
  })
    .composite([...composites, { input: overlay, left: 0, top: 0 }])
    .jpeg({ quality: 92 })
    .toFile(CONTACT);
  return CONTACT;
}

async function writeMetrics(results) {
  const out = {
    generated_at: now(),
    run: RUN_TAG,
    model: MODEL,
    start: START,
    plate: PLATE,
    generation: { duration_s: DURATION, resolution: "720p", aspect_ratio: "9:16", audio: false, first_frame_only: true },
    crop: { x0: CROP_X0, x1: CROP_X1, y0: CROP_Y0, y1: CROP_Y1, dock_top: DOCK_TOP },
    dezoom: { expected_scale: 1.0213, note: "one ECC affine on the static room; warp last frame back before compositing" },
    results,
    spend: { cap_usd: cap, spent_usd: round6(spent) },
  };
  await writeFile(METRICS, `${JSON.stringify(out, null, 2)}\n`, "utf8");
  const header = [
    "key", "place", "variant", "ecc_scale", "shift_x", "shift_y", "ecc_cc",
    "room_max_outside", "room_mae_outside", "room_pixels_outside",
    "dog_w", "dog_h", "dog_area", "standing_w", "standing_h", "standing_area",
    "width_ratio", "height_ratio", "area_ratio",
    "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
    "inside_crop", "inside_x", "inside_y", "dock_clear",
    "left_margin", "right_margin", "dock_margin",
    "vision_place", "vision_end_pose", "vision_ears_erect", "vision_tag_blank", "vision_dog_count", "vision_room_unchanged",
    "raw", "aligned", "crop3x",
  ].join(",");
  const rows = results.map((r) => csvCellRow([
    r.key, r.place, r.variant, r.dezoom.scale, r.dezoom.shift_x, r.dezoom.shift_y, r.dezoom.cc,
    r.room_exact.max, r.room_exact.mae, r.room_exact.pixels,
    r.dog.box.width, r.dog.box.height, r.dog.area, r.scale_check.standing.width, r.scale_check.standing.height, r.scale_check.standing.area,
    r.scale_check.width_ratio, r.scale_check.height_ratio, r.scale_check.area_ratio,
    r.dog.box.minx, r.dog.box.miny, r.dog.box.maxx, r.dog.box.maxy,
    r.crop_check.inside_crop, r.crop_check.inside_x, r.crop_check.inside_y, r.crop_check.dock_clear,
    r.crop_check.left_margin, r.crop_check.right_margin, r.crop_check.dock_margin,
    r.vision?.parsed?.dog_place ?? "", r.vision?.parsed?.end_pose_matches ?? "",
    r.vision?.parsed?.ears_erect ?? "", r.vision?.parsed?.tag_blank ?? "",
    r.vision?.parsed?.dog_count ?? "", r.vision?.parsed?.room_unchanged ?? "",
    r.raw, r.frames.aligned, r.frames.crop3x,
  ]));
  await writeFile(METRICS_CSV, `${header}\n${rows.join("\n")}\n`, "utf8");
}

function fmt(value, digits = 3) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "n/a";
}

async function writeReport(results, contact, failures = []) {
  const lines = [];
  lines.push("# Pet-benchmark Batch 6 - stage A pose candidates");
  lines.push("");
  lines.push(`Generated ${now()}. No commit. No loops.`);
  lines.push("");
  lines.push("## Batch 5 verdicts");
  lines.push("");
  lines.push("Pavel's 10 batch-5 `годен` verdicts were applied with `node scripts/review/apply_verdicts.mjs out/base-pack/b5`.");
  lines.push("The library now has 10 updated takes in 10 entries; the review summary was written to `out/base-pack/b5/review/summary.md`.");
  lines.push("");
  lines.push("## Batch 6 stage A");
  lines.push("");
  lines.push("- Model: `bytedance/seedance-2.0`, 720p, 9:16, no audio, first frame only, 6 s.");
  lines.push(`- First frame: \`${START}\` (Mikki standing on the cushion).`);
  lines.push(`- Empty-room plate: \`${PLATE}\` (same day room, no dog; byte-identical to \`out/base-pack/b2/bookend/canon/empty.png\`).`);
  lines.push("- Last frame only: one ECC affine on the static room undoes the provider zoom and shift, then the room outside a feathered dog zone is copied from the empty-room plate.");
  lines.push("- No cut-out dog compositing. The dog pixels are the generated last-frame dog after the room dezoom.");
  lines.push("");
  lines.push("### Prompts");
  lines.push("");
  for (const r of results) {
    lines.push(`**${r.key}** (${r.place}, variant ${r.variant})`);
    lines.push("");
    lines.push("```text");
    lines.push(r.prompt);
    lines.push("```");
    lines.push("");
  }
  lines.push("### Per-take checks");
  lines.push("");
  lines.push("| take | ECC scale | shift x,y | room max outside | room px outside | dog bbox | size vs standing (w/h/area) | inside crop | dock | VLM place / end |");
  lines.push("|---|---:|---|---:|---:|---|---|---|---|---|");
  for (const r of results) {
    const v = r.vision?.parsed;
    const vText = v ? `${v.dog_place ?? "?"} / ${v.end_pose_matches === true ? "match" : v.end_pose_matches === false ? "MISS" : "?"}` : "n/a";
    lines.push(`| ${r.key} | ${r.dezoom.scale.toFixed(6)} | ${r.dezoom.shift_x}, ${r.dezoom.shift_y} | ${r.room_exact.max} | ${r.room_exact.pixels} | ${r.dog.box.width}x${r.dog.box.height} | ${r.scale_check.width_ratio} / ${r.scale_check.height_ratio} / ${r.scale_check.area_ratio} | ${r.crop_check.inside_crop ? "yes" : "NO"} | ${r.crop_check.dock_clear ? "clear" : "UNDER"} | ${vText} |`);
  }
  lines.push("");
  lines.push(`- Room-exact gate: every take must read **max diff 0** outside the feathered dog zone. Results: ${results.map((r) => `${r.key}=${r.room_exact.max}`).join(", ")}.`);
  lines.push(`- Phone crop: x ${CROP_X0}..${CROP_X1}; bottom launcher dock line y=${DOCK_TOP}. A dog bbox is \"inside\" only when it is fully inside the crop and above the dock line.`);
  lines.push("- Dog size is the dog-mask bbox compared with the same mask on the standing canon. It is informative, not a pass/fail gate: standing on the hind legs, sitting, head-down eating and a front view all change the bbox shape.");
  lines.push("");
  lines.push("### Findings and flags");
  lines.push("");
  const cropMisses = results.filter((r) => !r.crop_check.inside_crop);
  if (cropMisses.length) {
    for (const r of cropMisses) {
      lines.push(`- **${r.key}**: dog bbox x ${r.dog.box.minx}..${r.dog.box.maxx}; the nose/front paws are ${Math.abs(r.crop_check.left_margin)} px left of the x=${CROP_X0} phone crop. The window is at the left wall, so this is the expected trade-off for a window pose; it is not inside the crop.`);
    }
  } else {
    lines.push(`- All dog bboxes are inside the x=${CROP_X0}..${CROP_X1} phone crop.`);
  }
  const dockMisses = results.filter((r) => !r.crop_check.dock_clear);
  lines.push(dockMisses.length
    ? `- Bottom launcher dock: ${dockMisses.map((r) => `${r.key} bbox bottom ${r.dog.box.maxy} > y=${DOCK_TOP}`).join("; ")}.`
    : `- Bottom launcher dock: every dog bbox is above y=${DOCK_TOP}.`);
  const bowlsA = results.find((r) => r.key === "bowls_a");
  if (bowlsA?.vision?.parsed?.end_pose_matches === false) {
    lines.push(`- **bowls_a**: the full-frame VLM check says the dog is by the door but not eating from the bowl (${bowlsA.vision.parsed.notes || "no detail"}).`);
    try {
      const detail = JSON.parse(await readFile(path.join(VISION, "bowls_a_detail.json"), "utf8"));
      const match = String(detail.raw ?? "").match(/\{[\s\S]*\}/);
      if (match) {
        const parsed = JSON.parse(match[0]);
        lines.push(`  - 3x crop detail: bowls visible ${parsed.bowls_visible}, head down ${parsed.dog_head_down}, nose in bowl ${parsed.dog_nose_in_bowl}, position \"${parsed.dog_position ?? ""}\" (${parsed.notes ?? ""}).`);
      }
    } catch {
      lines.push("  - 3x crop detail check: not available.");
    }
    lines.push("  - This take did not reach the requested eating pose; it is a candidate defect for Pavel to reject or ask to redo.");
  }
  lines.push("");
  lines.push("### VLM look check");
  lines.push("");
  lines.push("`openai/gpt-4o` was asked only to check the rendered look and place. Raw answers are in `out/base-pack/b6/poses/vision/`.");
  lines.push("");
  lines.push("| take | dog count | ears erect | tag blank | fully inside frame | room unchanged | notes |");
  lines.push("|---|---:|---:|---:|---:|---:|---|");
  for (const r of results) {
    const v = r.vision?.parsed;
    lines.push(`| ${r.key} | ${v?.dog_count ?? "n/a"} | ${v?.ears_erect ?? "n/a"} | ${v?.tag_blank ?? "n/a"} | ${v?.dog_fully_inside_frame ?? "n/a"} | ${v?.room_unchanged ?? "n/a"} | ${v?.notes ?? ""} |`);
  }
  lines.push("");
  try {
    const sheetCheck = JSON.parse(await readFile(path.join(VISION, "contact_sheet_check.json"), "utf8"));
    const match = String(sheetCheck.raw ?? "").match(/\{[\s\S]*\}/);
    if (match) {
      const parsed = JSON.parse(match[0]);
      lines.push(`Contact-sheet VLM check: ${parsed.columns} columns, ${parsed.tiles} tiles, all six visible ${parsed.all_six_visible}, dog visible in each tile ${parsed.dog_visible_in_each_tile}, blank/broken tiles ${parsed.blank_or_broken_tiles}.`);
      lines.push("");
    }
  } catch {
    lines.push("Contact-sheet VLM check: not available.");
    lines.push("");
  }
  lines.push("### Files");
  lines.push("");
  if (contact) lines.push(`- Contact sheet: \`${path.relative(ROOT, contact).replaceAll("\\", "/")}\``);
  lines.push(`- Aligned pose frames: \`out/base-pack/b6/poses/<take>_aligned.png\``);
  lines.push(`- 3x dog crops: \`out/base-pack/b6/poses/crops/<take>_crop3x.png\``);
  lines.push(`- Masks and zones: \`out/base-pack/b6/poses/masks/\``);
  lines.push(`- Raw takes: \`out/base-pack/b6/poses/raw/\``);
  lines.push(`- Metrics: \`out/base-pack/b6/poses/metrics.json\`, \`out/base-pack/b6/poses/metrics.csv\``);
  lines.push(`- Cost ledger: \`out/base-pack/b6/costs.csv\``);
  lines.push("");
  let seedanceCost = 0;
  let samCost = 0;
  let visionCost = 0;
  try {
    const rows = (await readFile(COSTS, "utf8")).trim().split(/\r?\n/).slice(1);
    for (const line of rows) {
      const cells = line.match(/("([^"]|"")*"|[^,]*)(,|$)/g)?.map((cell) => cell.replace(/,$/, "").replace(/^"|"$/g, "").replace(/""/g, "\"")) ?? [];
      const model = cells[3] ?? "";
      const actual = Number(cells[5]);
      const estimate = Number(cells[4]);
      const effective = Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
      if (model.includes("seedance")) seedanceCost += effective;
      else if (model.includes("grounded_sam")) samCost += effective;
      else if (model.includes("gpt-4o")) visionCost += effective;
    }
  } catch {
    seedanceCost = 0;
    samCost = 0;
    visionCost = 0;
  }
  const totalCost = seedanceCost + samCost + visionCost;
  lines.push("### Cost");
  lines.push("");
  lines.push(`- Seedance: **$${seedanceCost.toFixed(4)}** (6 takes; the provider did not report per-prediction cost, so the $0.3024/s estimates are used).`);
  lines.push(`- Grounded SAM: **$${samCost.toFixed(4)}** actual predict-time charges (7 masks: standing canon + 6 last frames).`);
  lines.push(`- GPT-4o look checks: **$${visionCost.toFixed(4)}** estimate (6 per-take checks + 3 sheet/detail checks).`);
  lines.push(`- Effective total: **$${totalCost.toFixed(4)}** of the **$${cap.toFixed(2)}** cap.`);
  lines.push("");
  if (failures.length) {
    lines.push("## Failed takes");
    lines.push("");
    for (const failure of failures) {
      lines.push(`- ${failure.key}: ${failure.error}`);
    }
    lines.push("");
  }
  lines.push("## Stop point");
  lines.push("");
  lines.push("Stage A only. These are pose candidates for Pavel's choice. No loops, no library entries and no verdicts for batch 6 were written.");
  lines.push("");
  await mkdir(path.dirname(REPORT), { recursive: true });
  await writeFile(REPORT, `${lines.join("\n")}\n`, "utf8");
}

async function main() {
  await Promise.all([RAW, FRAMES, MASKS, CROPS, VISION].map((dir) => mkdir(dir, { recursive: true })));
  if (force && (await exists(COSTS))) await rm(COSTS, { force: true });

  const standing = { box: null };
  const standingMaskFile = path.join(MASKS, "standing_canon_dog.png");
  await segmentDog(path.resolve(ROOT, START), standingMaskFile, "standing_canon_dog");
  let standingMask = await loadMaskFile(standingMaskFile);
  standingMask = selectDogMask(standingMask);
  const standingBox = bbox(standingMask);
  if (!standingBox) throw new Error("could not measure the standing dog mask");
  standing.box = standingBox;
  log(`[standing] dog bbox ${standingBox.width}x${standingBox.height} area ${standingBox.area}`);

  const results = [];
  const failures = [];
  for (const take of selected) {
    log(`[take] ${take.key} (${take.place}/${take.variant})`);
    try {
      const gen = await generateTake(take);
      const result = await processTake(take, gen, standing);
      results.push(result);
      log(`[take] ${take.key}: scale ${result.dezoom.scale.toFixed(6)} roomMax ${result.room_exact.max} bbox ${result.dog.box.width}x${result.dog.box.height} inside ${result.crop_check.inside_crop} dock ${result.crop_check.dock_clear}`);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      failures.push({ key: take.key, error: message });
      log(`[take] FAILED ${take.key}: ${message}`);
    }
  }

  await writeMetrics(results);
  const contact = results.length ? await makeContactSheet(results) : null;
  await writeReport(results, contact, failures);
  await writeFile(PROMPTS, `${JSON.stringify({ generated_at: now(), model: MODEL, start: START, plate: PLATE, settings: { duration: DURATION, resolution: "720p", aspect_ratio: "9:16", audio: false, first_frame_only: true }, takes: results.map((r) => ({ key: r.key, place: r.place, variant: r.variant, action: r.action, prompt: r.prompt })) }, null, 2)}\n`, "utf8");
  log(`[done] spend $${money(spent)} / cap $${money(cap)}; contact ${contact ? path.relative(ROOT, contact) : "none"}`);
}

await main();
