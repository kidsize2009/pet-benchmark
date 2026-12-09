#!/usr/bin/env node
// Batch 6 stage B post metrics + GPT-4o flags + contact sheet.
// Pixel metrics are measured on the processed bookend clips; object and
// dog-in-frame flags come from a four-frame VLM check per clip.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import { W, H, readRgb } from "./lib_ecc.mjs";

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

const OUT = path.join(ROOT, "out", "base-pack", "b6");
const BOOKEND = path.join(OUT, "bookend");
const CLIPS = path.join(BOOKEND, "clips");
const CANON = path.join(BOOKEND, "canon");
const WORK = path.join(BOOKEND, "work", "metrics");
const FRAMES = path.join(WORK, "frames");
const MASKS = path.join(WORK, "masks");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(OUT, "post_metrics.json");
const CSV = path.join(OUT, "post_metrics.csv");
const CONTACT = path.join(OUT, "contact_sheet.jpg");
const MANIFEST = path.join(OUT, "bookend-input.json");
const VERIFY = path.join(BOOKEND, "verify.json");
const REP_API = "https://api.replicate.com/v1";
const VISION_MODEL = "openai/gpt-4o";
const VISION_EST = 0.005;
const RUN_TAG = "b6-metrics";
const GATE_JERK = 3.0;
const GATE_JERK_RATIO = 3.0;

const EXPECT = {
  "MK-S-41": "idle at the window sill, front paws on the sill, looking outside, small ear and tail motion",
  "MK-S-42": "idle at the door, sitting facing the door with his back to the viewer, small head turn and tail sweep",
  "MK-S-43": "idle at the door, sitting beside it and looking at the viewer, slow breathing and one blink",
  "MK-S-44": "idle at the bowls, sitting beside them and looking at the viewer hopefully, small paw shift",
  "MK-H-03": "episode at the window sill: notices something, two silent barks with mouth opens and small body jolts, calms, ends in the sill pose",
  "MK-E-03": "episode at the door: waits facing the door, glances back at the viewer once, sighs, turns back, ends in the start pose",
  "MK-G-14": "episode at the bowls: eats from the left bowl, lifts head, licks nose, returns to eating, ends in the eating pose",
};

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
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
    child.on("close", (code) => resolve({ code, buffer: Buffer.concat(chunks), stderr }));
  });
}

async function probeInfo(file) {
  const { code, buffer, stderr } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0",
    "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
    "-of", "json", file,
  ]);
  if (code !== 0) throw new Error(`ffprobe ${file}: ${stderr.slice(-800)}`);
  const stream = JSON.parse(buffer.toString("utf8")).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  return {
    width: Number(stream.width),
    height: Number(stream.height),
    fps: den ? num / den : num,
    frames: Number(stream.nb_read_frames ?? 0),
  };
}

async function extractFrame(file, index, outFile) {
  await runProcess(ffmpeg, [
    "-y", "-v", "error", "-i", file,
    "-vf", `select=eq(n\\,${index})`, "-vsync", "0", "-frames:v", "1", outFile,
  ]);
  if (!(await exists(outFile))) throw new Error(`extract ${index} failed: ${file}`);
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
  let minx = W, miny = H, maxx = -1, maxy = -1, area = 0;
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

async function jerkMetrics(file, box) {
  const pad = 40;
  const x0 = Math.max(0, (box.minx - pad) & ~1);
  const y0 = Math.max(0, (box.miny - pad) & ~1);
  let x1 = Math.min(W, box.maxx + pad + 1);
  let y1 = Math.min(H, box.maxy + pad + 1);
  if ((x1 - x0) % 2) x1 -= 1;
  if ((y1 - y0) % 2) y1 -= 1;
  const width = x1 - x0;
  const height = y1 - y0;
  const { code, buffer, stderr } = await runProcess(ffmpeg, [
    "-v", "error", "-i", file,
    "-vf", `crop=${width}:${height}:${x0}:${y0}`,
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  if (code !== 0) throw new Error(`jerk crop ${file}: ${stderr.slice(-800)}`);
  const frameBytes = width * height * 3;
  const count = Math.floor(buffer.length / frameBytes);
  if (count < 2) return { max: 0, at: null, spikes: 0, mean: 0, box: [x0, y0, x1, y1] };
  const diffs = new Float64Array(count - 1);
  for (let i = 1; i < count; i += 1) {
    const a = i * frameBytes;
    const b = (i - 1) * frameBytes;
    let sum = 0;
    for (let o = 0; o < frameBytes; o += 3) {
      sum += Math.abs(buffer[a + o] - buffer[b + o])
        + Math.abs(buffer[a + o + 1] - buffer[b + o + 1])
        + Math.abs(buffer[a + o + 2] - buffer[b + o + 2]);
    }
    diffs[i - 1] = sum / (width * height * 3);
  }
  let max = 0;
  let at = null;
  let sum = 0;
  for (let i = 0; i < diffs.length; i += 1) {
    sum += diffs[i];
    if (diffs[i] > max) {
      max = diffs[i];
      at = i + 1;
    }
  }
  let spikes = 0;
  for (let i = 0; i < diffs.length; i += 1) {
    const local = [];
    for (let k = Math.max(0, i - 2); k <= Math.min(diffs.length - 1, i + 2); k += 1) {
      if (k !== i) local.push(diffs[k]);
    }
    local.sort((a, b) => a - b);
    const neighbor = local[local.length >> 1] ?? 0;
    if (diffs[i] > GATE_JERK && diffs[i] > Math.max(0.01, neighbor) * GATE_JERK_RATIO) spikes += 1;
  }
  return { max: Number(max.toFixed(4)), at, spikes, mean: Number((sum / diffs.length).toFixed(4)), box: [x0, y0, x1, y1] };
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
  return { mae: Number((sum / n).toFixed(4)), max: Number(max.toFixed(4)), pixels: n };
}

async function uploadImage(file) {
  const buffer = await readFile(file);
  return fal.storage.upload(new Blob([buffer], { type: "image/png" }));
}

async function repCreate(input) {
  for (let waits = 0; ; waits += 1) {
    const res = await fetch(`${REP_API}/models/${VISION_MODEL}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 8) {
      await new Promise((resolve) => setTimeout(resolve, 15000 * (waits + 1)));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 500)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("vision create returned no id");
    return data.id;
  }
}

async function repWait(id) {
  const deadline = Date.now() + 10 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 4000));
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
    });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status || "");
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${data.error}`);
  }
  throw new Error("vision timed out");
}

function predictionCost(prediction) {
  const metrics = prediction?.metrics ?? {};
  for (const value of [prediction?.cost, prediction?.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) await writeFile(COSTS, header, "utf8");
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  const cells = keys.map((key) => {
    const text = String(row[key] ?? "");
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  });
  await appendFile(COSTS, `${cells.join(",")}\n`, "utf8");
}

async function visionCheck(id, frameFiles) {
  const outFile = path.join(WORK, "vision", `${id}.json`);
  if (await exists(outFile)) return JSON.parse(await readFile(outFile, "utf8"));
  const images = [];
  for (const file of frameFiles) images.push(await uploadImage(file));
  const prompt = `These are four frames (first, early, late, last) of a generated clip of a small black-and-tan dachshund in a daylit room. The clip is: ${EXPECT[id]}. The dog must keep the same look: black spiked collar, a plain blank round silver tag with no text or logo, long floppy ears hanging down and never standing upright, thin smooth tail. The room, furniture, window, door, leash, bowls and striped cushion must stay locked.
Answer only with a JSON object and no markdown:
{
  "dog_count": 1,
  "dog_fully_inside_all_frames": true,
  "dog_leaves_frame": false,
  "window_intact": true,
  "door_intact": true,
  "bowls_intact": true,
  "leash_intact": true,
  "striped_cushion_intact": true,
  "furniture_moved": false,
  "new_objects_visible": false,
  "ears_erect_any_frame": false,
  "tag_blank": true,
  "first_and_last_pose_match": true,
  "action_visible": true,
  "notes": ""
}
If an object is not visible in a frame, set its *_intact field true and say so in notes. Ears are erect only if they point upward away from the head; soft floppy ears hanging down are NOT erect. Set first_and_last_pose_match false only if the dog's body pose at the start and end is clearly different.`;
  const idJob = await repCreate({ prompt, image_input: images, temperature: 0.1, max_completion_tokens: 1024 });
  const prediction = await repWait(idJob);
  const text = Array.isArray(prediction.output) ? prediction.output.map(String).join("") : String(prediction.output ?? "");
  const match = text.match(/\{[\s\S]*\}/);
  const parsed = match ? JSON.parse(match[0]) : null;
  if (!parsed) throw new Error("vision returned no JSON");
  const actual = predictionCost(prediction);
  await appendCost({
    timestamp: new Date().toISOString(),
    label: `GPT-4o b6 ${id}`,
    provider: "replicate",
    model: VISION_MODEL,
    estimate_usd: VISION_EST,
    actual_usd: actual ?? "",
    job_id: idJob,
    status: "ok",
    output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
    note: `run=${RUN_TAG}; ${text.length} chars`,
  });
  const record = { raw: text, parsed };
  await writeFile(outFile, `${JSON.stringify(record, null, 2)}\n`, "utf8");
  return record;
}

async function contactSheet(records) {
  const tileW = 240;
  const tileH = 427;
  const gap = 10;
  const margin = 18;
  const cols = 4;
  const rows = Math.ceil(records.length / cols);
  const width = margin * 2 + cols * tileW + (cols - 1) * gap;
  const height = 92 + rows * (tileH + 34) + 18;
  const composites = [];
  const svg = [];
  svg.push(`<text x="${margin}" y="30" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="700">Batch 6 stage B - room-place loops and episodes</text>`);
  svg.push(`<text x="${margin}" y="52" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="12">middle frame of each processed clip; canon bookend + dezoom + rule-23 light map + rule-21 ramp; no verdicts</text>`);
  for (let i = 0; i < records.length; i += 1) {
    const r = records[i];
    const col = i % cols;
    const row = Math.floor(i / cols);
    const left = margin + col * (tileW + gap);
    const top = 92 + row * (tileH + 34);
    const tile = await sharp(r.midFile).resize(tileW, tileH, { fit: "fill" }).png().toBuffer();
    composites.push({ input: tile, left, top });
    svg.push(`<text x="${left}" y="${top + tileH + 18}" fill="#f2f4f7" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">${r.id}</text>`);
    svg.push(`<text x="${left}" y="${top + tileH + 31}" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="10">${r.place} · jerk ${r.jerk.max} · zoom ${r.zoom.scale}</text>`);
  }
  const overlay = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`);
  await sharp({ create: { width, height, channels: 3, background: { r: 20, g: 22, b: 26 } } })
    .composite([...composites, { input: overlay, left: 0, top: 0 }])
    .jpeg({ quality: 92 })
    .toFile(CONTACT);
}

async function main() {
  await Promise.all([WORK, FRAMES, MASKS, path.join(WORK, "vision")].map((dir) => mkdir(dir, { recursive: true })));
  const manifest = JSON.parse(await readFile(MANIFEST, "utf8"));
  const verify = JSON.parse(await readFile(VERIFY, "utf8"));
  const verifyById = new Map(verify.clips.map((clip) => [clip.id, clip]));
  const records = [];

  for (const clip of manifest.clips) {
    const id = clip.id;
    const file = path.join(CLIPS, `${id}.mp4`);
    const info = await probeInfo(file);
    const indices = [0, Math.floor(info.frames / 3), Math.floor((info.frames * 2) / 3), info.frames - 1];
    const frameFiles = [];
    for (let k = 0; k < indices.length; k += 1) {
      const outFile = path.join(FRAMES, `${id}_${k}.png`);
      await extractFrame(file, indices[k], outFile);
      frameFiles.push(outFile);
    }
    const midFile = frameFiles[1];
    const canon = await readRgb(path.join(CANON, `${clip.start}.png`));
    const dogMask = await loadMask(path.join(CANON, "masks", `${clip.start}_dog.png`));
    const dogBox = bbox(dogMask);
    if (!dogBox) throw new Error(`${id}: no canon dog box`);
    const jerk = await jerkMetrics(file, dogBox);
    const mid = await readRgb(midFile);
    const room = roomMae(mid.data, canon.data);
    const vision = await visionCheck(id, frameFiles);
    const v = vision.parsed ?? {};
    const det = verifyById.get(id) ?? {};
    const zoom = det.dezoom ?? {};
    const ramp = det.ramp ?? {};

    const objectsMoving = Boolean(v.furniture_moved || v.new_objects_visible
      || v.window_intact === false || v.door_intact === false || v.bowls_intact === false
      || v.leash_intact === false || v.striped_cushion_intact === false);
    const dogLeaves = Boolean(v.dog_leaves_frame || v.dog_fully_inside_all_frames === false);
    const record = {
      id,
      place: clip.start,
      file: path.relative(ROOT, file).replaceAll("\\", "/"),
      frames: info.frames,
      midFile,
      jerk,
      room,
      zoom: { scale: zoom.scale ?? null, cc: zoom.cc ?? null, ok: zoom.scale == null ? null : Math.abs(Number(zoom.scale) - 1) < 0.002 },
      ramp: { headMax: ramp.headMax ?? null, tailMax: ramp.tailMax ?? null, max: ramp.max ?? null, outsideMax: ramp.outsideMax ?? null },
      vision: v,
      flags: {
        jerks: jerk.max,
        jerks_count: jerk.spikes,
        return_to_anchor: v.first_and_last_pose_match ?? null,
        objects_moving: objectsMoving,
        dog_leaves_frame: dogLeaves,
        window_intact: v.window_intact ?? null,
        door_intact: v.door_intact ?? null,
        bowls_intact: v.bowls_intact ?? null,
        leash_intact: v.leash_intact ?? null,
        cushion_intact: v.striped_cushion_intact ?? null,
        furniture_moved: v.furniture_moved ?? null,
        new_objects_visible: v.new_objects_visible ?? null,
        ears_erect: v.ears_erect_any_frame ?? null,
        tag_blank: v.tag_blank ?? null,
        action_visible: v.action_visible ?? null,
        room_mae: room.mae,
        room_max: room.max,
        zoom_scale: zoom.scale ?? null,
      },
    };
    records.push(record);
    console.log(`${id}: jerk ${record.flags.jerks} spikes ${record.flags.jerks_count} return ${record.flags.return_to_anchor} objects ${record.flags.objects_moving} leaves ${record.flags.dog_leaves_frame} room ${record.flags.room_mae}/${record.flags.room_max} zoom ${record.flags.zoom_scale}`);
  }

  await contactSheet(records);
  await writeFile(METRICS, `${JSON.stringify({ generated_at: new Date().toISOString(), run: RUN_TAG, gate: { jerk: GATE_JERK, jerk_ratio: GATE_JERK_RATIO }, records }, null, 2)}\n`, "utf8");
  const header = "id,place,jerks,jerks_count,return_to_anchor,objects_moving,dog_leaves_frame,window_intact,door_intact,bowls_intact,leash_intact,cushion_intact,furniture_moved,new_objects,ears_erect,tag_blank,action_visible,room_mae,room_max,zoom_scale\n";
  const rows = records.map((r) => [
    r.id, r.place, r.flags.jerks, r.flags.jerks_count, r.flags.return_to_anchor, r.flags.objects_moving,
    r.flags.dog_leaves_frame, r.flags.window_intact, r.flags.door_intact, r.flags.bowls_intact,
    r.flags.leash_intact, r.flags.cushion_intact, r.flags.furniture_moved, r.flags.new_objects_visible,
    r.flags.ears_erect, r.flags.tag_blank, r.flags.action_visible, r.flags.room_mae, r.flags.room_max, r.flags.zoom_scale,
  ].join(","));
  await writeFile(CSV, `${header}${rows.join("\n")}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, METRICS)} and ${path.relative(ROOT, CONTACT)}`);
}

await main();
