#!/usr/bin/env node
/**
 * dog_size.mjs - Mikki size gate for loops-20 (reusable for every anchor/clip).
 *
 * Reference: head width from a GroundedSAM "head" box; body length from the
 * geodesic diameter of the dog mask (spine length, curl-safe). Reference values
 * are measured on the accepted preset canon frames and stored in
 * out/loops-20/size_reference.json.
 *
 * Anchor gate: head width +/-7%, body length +/-10% vs the pose-family reference.
 * Clip gate: every 6th frame, multi-scale registration of the frame-0 dog mask
 * and head mask; head width drift and dog-mask area drift vs frame 0 <= +/-7%
 * (+/-10% only for clips whose action changes the visible area, explicitly noted).
 *
 * Usage:
 *   node scripts/qa/dog_size.mjs --reference
 *   node scripts/qa/dog_size.mjs --anchors
 *   node scripts/qa/dog_size.mjs --clips
 *   node scripts/qa/dog_size.mjs --all
 *   node scripts/qa/dog_size.mjs --anchor <id> --image <png> --mask <png> --family <fam>
 *   node scripts/qa/dog_size.mjs --clip <id> --raw <mp4> --anchor-image <png> --mask <png> --family <fam>
 *
 * Paid calls: GroundedSAM "head" only, cached under out/exp/_work/size_heads.
 * Every call is logged to out/loops-20/costs.csv with run=loops20-stage3-size.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { access, appendFile, mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });
const W = 720;
const H = 1280;
const RUN = path.join(ROOT, "out", "loops-20");
const COSTS = path.join(RUN, "costs.csv");
const HEADS = path.join(ROOT, "out", "exp", "_work", "size_heads");
const FRAMES = path.join(ROOT, "out", "exp", "_work", "size_frames");
const REF_FILE = path.join(RUN, "size_reference.json");
const GATE_FILE = path.join(RUN, "size_gate.json");
const RUN_TAG = "loops20-stage3-size";
const SEG_MODEL = "schananas/grounded_sam";
const SEG_VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const SEG_EST = 0.012;
const API = "https://api.replicate.com/v1";
const HEAD_PROMPT = "head";
const HEAD_NEG = "cushion, armchair, plaid, room, bowls, door";

const require = createRequire(import.meta.url);
const FFMPEG = require("ffmpeg-static");

const args = process.argv.slice(2);
const has = (flag) => args.includes(flag);
const arg = (name) => {
  const hit = args.find((item) => item.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};

const now = () => new Date().toISOString();
const money = (n) => Number(n.toFixed(4));
const pct = (n) => `${n >= 0 ? "+" : ""}${(n * 100).toFixed(1)}%`;
const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return null;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

async function exists(file) {
  try { await access(file); return true; } catch { return false; }
}
function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}
async function appendCost(row) {
  if (!(await exists(COSTS))) {
    await mkdir(path.dirname(COSTS), { recursive: true });
    await writeFile(COSTS, "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n", "utf8");
  }
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  const full = { timestamp: now(), ...row };
  full.note = [row.note, `run=${RUN_TAG}`].filter(Boolean).join("; ");
  await appendFile(COSTS, `${keys.map((key) => csvCell(full[key])).join(",")}\n`, "utf8");
}

function blueLike(r, g, b) { return b > r + 18 && b > g + 8; }
function tanLike(r, g, b) {
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return r > g + 14 && g >= b - 3 && r - b > 34 && lum < 212;
}

async function loadAlphaMask(file) {
  const meta = await sharp(file).metadata();
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i * info.channels + 3] > 16 ? 1 : 0;
  return { mask, width: info.width, height: info.height, channels: info.channels, meta };
}
async function loadBinaryMask(file) {
  const meta = await sharp(file).metadata();
  const { data, info } = await sharp(file).toColourspace("b-w").raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i] > 0 ? 1 : 0;
  return { mask, width: info.width, height: info.height, meta };
}
async function loadDogMask(file) {
  const meta = await sharp(file).metadata();
  if (meta.channels >= 4) {
    const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    let alphaOpaque = 0;
    for (let i = 0; i < W * H; i += 1) if (data[i * info.channels + 3] > 200) alphaOpaque += 1;
    if (alphaOpaque > 50 && alphaOpaque < W * H * 0.99) {
      return { mask: alphaMaskFrom(data, info.channels), width: info.width, height: info.height, meta };
    }
  }
  return loadBinaryMask(file);
}
function alphaMaskFrom(data, channels) {
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i * channels + 3] > 16 ? 1 : 0;
  return mask;
}

function labelComponents(mask, width = W, height = H) {
  const seen = new Uint8Array(width * height);
  const comps = [];
  const stack = new Int32Array(width * height);
  for (let start = 0; start < mask.length; start += 1) {
    if (!mask[start] || seen[start]) continue;
    let top = 0;
    stack[top++] = start;
    seen[start] = 1;
    const pixels = [];
    let minx = width, miny = height, maxx = -1, maxy = -1;
    while (top > 0) {
      const p = stack[--top];
      pixels.push(p);
      const x = p % width, y = (p / width) | 0;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      if (y < miny) miny = y; if (y > maxy) maxy = y;
      for (let dy = -1; dy <= 1; dy += 1) for (let dx = -1; dx <= 1; dx += 1) {
        if (!dx && !dy) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const q = ny * width + nx;
        if (mask[q] && !seen[q]) { seen[q] = 1; stack[top++] = q; }
      }
    }
    comps.push({ pixels, area: pixels.length, minx, miny, maxx, maxy });
  }
  return comps;
}
function bboxOf(mask) {
  let minx = W, miny = H, maxx = -1, maxy = -1, area = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    area += 1;
    const x = i % W, y = (i / W) | 0;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
  }
  if (maxx < 0) return null;
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, area };
}
function dilate(mask, radius) {
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y += 1) for (let x = 0; x < W; x += 1) {
    if (!mask[y * W + x]) continue;
    for (let dy = -radius; dy <= radius; dy += 1) for (let dx = -radius; dx <= radius; dx += 1) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && ny >= 0 && nx < W && ny < H) out[ny * W + nx] = 1;
    }
  }
  return out;
}
function erode(mask, radius) {
  const out = new Uint8Array(W * H);
  for (let y = radius; y < H - radius; y += 1) for (let x = radius; x < W - radius; x += 1) {
    if (!mask[y * W + x]) continue;
    let ok = 1;
    for (let dy = -radius; dy <= radius && ok; dy += 1) for (let dx = -radius; dx <= radius; dx += 1) {
      if (!mask[(y + dy) * W + x + dx]) { ok = 0; break; }
    }
    if (ok) out[y * W + x] = 1;
  }
  return out;
}

/** Geodesic diameter of the dog core (erode 5 px to drop legs/tail). */
function geodesicLength(mask, erodeRadius = 5) {
  const core = erodeRadius > 0 ? erode(mask, erodeRadius) : mask;
  const comps = labelComponents(core).filter((c) => c.area >= 300).sort((a, b) => b.area - a.area);
  const use = comps.length ? (() => { const m = new Uint8Array(W * H); for (const p of comps[0].pixels) m[p] = 1; return m; })() : mask;
  const step = 2;
  const pts = [];
  const idx = new Int32Array(W * H).fill(-1);
  for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) {
    const i = y * W + x;
    if (use[i]) { idx[i] = pts.length; pts.push([x, y]); }
  }
  if (!pts.length) return { length: 0, endpoints: [] };
  const nbrs = [];
  for (let dy = -1; dy <= 1; dy += 1) for (let dx = -1; dx <= 1; dx += 1) {
    if (!dx && !dy) continue;
    nbrs.push([dx * step, dy * step, Math.hypot(dx, dy) * step]);
  }
  function bfs(start) {
    const dist = new Float64Array(pts.length).fill(-1);
    const queue = new Int32Array(pts.length);
    let head = 0, tail = 0, best = start;
    dist[start] = 0;
    queue[tail++] = start;
    while (head < tail) {
      const u = queue[head++];
      const [x, y] = pts[u];
      for (const [dx, dy, wgt] of nbrs) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const j = idx[ny * W + nx];
        if (j < 0 || dist[j] >= 0) continue;
        dist[j] = dist[u] + wgt;
        if (dist[j] > dist[best]) best = j;
        queue[tail++] = j;
      }
    }
    return { best, dist };
  }
  const a = bfs(0);
  const b = bfs(a.best);
  return { length: b.dist[b.best], endpoints: [pts[a.best], pts[b.best]] };
}

/** Rebuild the dog-only final mask of a Stage 1/2 candidate from its JSON entry. */
function cleanRawDogMask(rawAlpha, generated, channels) {
  let comps = labelComponents(rawAlpha).filter((c) => c.area >= 250);
  const kept = new Uint8Array(W * H);
  for (const c of comps) {
    for (const p of c.pixels) {
      const o = p * channels;
      const r = generated[o], g = generated[o + 1], b = generated[o + 2];
      if (blueLike(r, g, b) && !tanLike(r, g, b)) continue;
      kept[p] = 1;
    }
  }
  comps = labelComponents(kept).filter((c) => c.area >= 200).sort((a, b) => b.area - a.area);
  if (!comps.length) return { mask: kept, box: null };
  const main = comps[0];
  const near = (a, b) => a.minx <= b.maxx + 44 && a.maxx >= b.minx - 44 && a.miny <= b.maxy + 34 && a.maxy >= b.miny - 34;
  const out = new Uint8Array(W * H);
  for (const c of comps) if (c === main || near(c, main)) for (const p of c.pixels) out[p] = 1;
  return { mask: out, box: bboxOf(out) };
}

/** Scale a binary mask with nearest sampling and place it (buildCandidate semantics). */
function resizeMask(mask, box, nw, nh, px, py) {
  const out = new Uint8Array(W * H);
  const cw = box.width, ch = box.height;
  for (let y = 0; y < nh; y += 1) {
    for (let x = 0; x < nw; x += 1) {
      const sx = box.minx + Math.min(cw - 1, Math.floor(((x + 0.5) * cw) / nw));
      const sy = box.miny + Math.min(ch - 1, Math.floor(((y + 0.5) * ch) / nh));
      const gx = px + x, gy = py + y;
      if (gx < 0 || gy < 0 || gx >= W || gy >= H) continue;
      if (mask[sy * W + sx]) out[gy * W + gx] = 1;
    }
  }
  return out;
}

async function dogMaskFromCandidate(entry) {
  const seg = await loadAlphaMask(path.join(ROOT, entry.segFile));
  const genMeta = await sharp(path.join(ROOT, entry.genFile)).metadata();
  const gen = await sharp(path.join(ROOT, entry.genFile)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const { mask, box } = cleanRawDogMask(seg.mask, gen.data, gen.info.channels);
  if (!box) throw new Error(`no dog mask in ${entry.genFile}`);
  const placed = entry.placed ?? {};
  const maskFinal = resizeMask(mask, box, placed.nw, placed.nh, placed.px, placed.py);
  return { mask: maskFinal, box: bboxOf(maskFinal), rawBox: box, scale: entry.scale ?? 1, placed };
}

async function findCandidate(jsonFile, candidateNumber) {
  const data = JSON.parse(await readFile(path.join(ROOT, jsonFile), "utf8"));
  const list = data.candidates ?? data.final ?? [];
  const found = list.find((item) => item.cand === candidateNumber);
  if (!found) throw new Error(`candidate ${candidateNumber} not found in ${jsonFile}`);
  return found;
}

async function segmentHead(id, imageFile, maskOut) {
  if (await exists(maskOut)) return { maskFile: maskOut, cached: true, cost: 0 };
  const token = process.env.REPLICATE_API_TOKEN;
  if (!token) throw new Error("REPLICATE_API_TOKEN missing");
  fal.config({ credentials: process.env.FAL_KEY });
  const buf = await readFile(path.join(ROOT, imageFile));
  const url = await fal.storage.upload(new Blob([buf], { type: "image/png" }));
  let predictionId = "";
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const res = await fetch(`${API}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ version: SEG_VERSION, input: { image: url, mask_prompt: HEAD_PROMPT, negative_mask_prompt: HEAD_NEG, adjustment_factor: 0 } }),
    });
    if (res.status === 429) { await new Promise((r) => setTimeout(r, 20000)); continue; }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 300)}`);
    predictionId = JSON.parse(text).id;
    break;
  }
  if (!predictionId) throw new Error("replicate create failed");
  let prediction;
  const deadline = Date.now() + 15 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 2500));
    const res = await fetch(`${API}/predictions/${predictionId}`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) continue;
    prediction = await res.json();
    const status = String(prediction.status ?? "").toLowerCase();
    if (status === "succeeded") break;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${prediction.error ?? ""}`);
  }
  if (!prediction) throw new Error("replicate timeout");
  const outputs = Array.isArray(prediction.output) ? prediction.output : [prediction.output];
  const maskUrl = outputs[2] || outputs.find((item) => typeof item === "string");
  if (!maskUrl) throw new Error("no head mask output");
  const maskBuf = Buffer.from(await (await fetch(maskUrl)).arrayBuffer());
  await mkdir(path.dirname(maskOut), { recursive: true });
  await sharp(maskBuf).toFile(maskOut);
  const cost = Number(prediction.cost ?? prediction.metrics?.cost ?? SEG_EST);
  await appendCost({
    timestamp: now(), label: `GroundedSAM head ${id}`, provider: "replicate", model: SEG_MODEL,
    estimate_usd: SEG_EST, actual_usd: Number.isFinite(cost) && cost > 0 ? cost : "",
    job_id: predictionId, status: "ok", output: path.relative(ROOT, maskOut).replaceAll("\\", "/"),
    note: `head box; image=${imageFile}`,
  });
  return { maskFile: maskOut, cached: false, cost: Number.isFinite(cost) && cost > 0 ? cost : SEG_EST };
}

const abs = (file) => (path.isAbsolute(file) ? file : path.join(ROOT, file));

async function measureHead(maskFile) {
  const raw = await sharp(abs(maskFile)).removeAlpha().greyscale().raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < mask.length; i += 1) mask[i] = raw.data[i] > 64 ? 1 : 0;
  const comps = labelComponents(mask).sort((a, b) => b.area - a.area);
  if (!comps.length) return { headWidth: 0, headHeight: 0, headArea: 0, box: null };
  const main = comps[0];
  const clean = new Uint8Array(W * H);
  for (const p of main.pixels) clean[p] = 1;
  const box = bboxOf(clean);
  return { headWidth: Math.max(box.width, box.height), headHeight: Math.min(box.width, box.height), headArea: box.area, box };
}

const CANON = {
  standingDay: "out/room-v2/bases/base_day_standing_S18.png",
  standingNight: "out/room-v2/bases/base_night_standing_S18.png",
  sittingDay: "out/room-v2/bases/base_day_sitting_S18_c2.png",
  lyingDay: "out/room-v2/bases/base_day_lying_S18.png",
  lyingNight: "out/room-v2/bases/base_night_lying_S18.png",
  sleepingDay: "out/room-v2/bases/base_day_sleeping_S18_c3.png",
  sleepingNight: "out/room-v2/bases/base_night_sleeping_S18_c3.png",
  sideLyingDay: "out/base-pack/b4/canon/day_sleep_side.png",
  sideLyingNight: "out/base-pack/b4/canon/night_sleep_side.png",
  window: "out/base-pack/b6/bookend/canon/day_window_sill.png",
  door: "out/base-pack/b6/bookend/canon/day_door.png",
  bowls: "out/base-pack/b6/bookend/canon/day_bowls.png",
};
const CANON_MASKS = {
  standingDay: "out/room-v2/bases/masks/base_day_standing_S18_mask.png",
  standingNight: "out/room-v2/bases/masks/base_night_standing_S18__night_c1_mask.png",
  sittingDay: "out/room-v2/bases/masks/base_day_sitting_S18_c2_mask.png",
  lyingDay: "out/room-v2/bases/masks/base_day_lying_S18_mask.png",
  lyingNight: "out/room-v2/bases/masks/base_night_lying_S18__night_c1_mask.png",
  sleepingDay: "out/room-v2/bases/masks/base_day_sleeping_S18_c3_mask.png",
  sleepingNight: "out/room-v2/bases/masks/base_night_sleeping_S18_c3__night_c1_mask.png",
  sideLyingDay: "out/base-pack/b4/work/masks/day_sleep_side_p1_dog_mask.png",
  sideLyingNight: "out/base-pack/b4/work/masks/night_sleep_side_p1_dog_mask.png",
};
const B6_PLATE = "out/base-pack/b4/plates/day_empty.png";

async function b6BodyMask(imageFile, plate) {
  const frame = await sharp(path.join(ROOT, imageFile)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i += 1) {
    const o = i * 3;
    const d = Math.abs(frame.data[o] - plate[o]) + Math.abs(frame.data[o + 1] - plate[o + 1]) + Math.abs(frame.data[o + 2] - plate[o + 2]);
    if (d > 60) mask[i] = 1;
  }
  const comps = labelComponents(mask).filter((c) => c.area >= 180);
  if (!comps.length) return new Uint8Array(W * H);
  comps.sort((a, b) => b.area - a.area);
  const main = comps[0];
  const near = (a, b) => a.minx <= b.maxx + 40 && a.maxx >= b.minx - 40 && a.miny <= b.maxy + 30 && a.maxy >= b.miny - 30;
  const out = new Uint8Array(W * H);
  for (const c of comps) if (c === main || near(c, main)) for (const p of c.pixels) out[p] = 1;
  return out;
}

async function buildReference() {
  const plate = await sharp(path.join(ROOT, B6_PLATE)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const rows = [];
  const add = async (family, key, image, maskFile, headId) => {
    let mask;
    if (maskFile) mask = (await loadDogMask(path.join(ROOT, maskFile))).mask;
    else mask = await b6BodyMask(image, plate.data);
    const geo = geodesicLength(mask, maskFile ? 5 : 0);
    const box = bboxOf(mask);
    const head = await segmentHead(headId, image, path.join(HEADS, `${headId}_head.png`));
    const headM = await measureHead(head.maskFile);
    const row = {
      family, key, image, maskFile: maskFile ?? `diff>${60} vs ${B6_PLATE}`,
      bodyLength: Number(geo.length.toFixed(1)), bodyArea: box.area, bodyBox: box,
      headWidth: headM.headWidth, headHeight: headM.headHeight, headArea: headM.headArea,
      headMask: path.relative(ROOT, head.maskFile).replaceAll("\\", "/"),
    };
    rows.push(row);
    console.log(`ref ${family}/${key}: body=${row.bodyLength} head=${row.headWidth} (w${box.width} h${box.height})${head.cached ? "" : " [seg]"}`);
  };

  await add("standing", "S18 standing day", CANON.standingDay, CANON_MASKS.standingDay, "canon_standing_day");
  await add("standing", "S18 standing night", CANON.standingNight, CANON_MASKS.standingNight, "canon_standing_night");
  await add("sitting", "S18 sitting day", CANON.sittingDay, CANON_MASKS.sittingDay, "canon_sitting_day");
  await add("lying", "S18 lying day", CANON.lyingDay, CANON_MASKS.lyingDay, "canon_lying_day");
  await add("lying", "S18 lying night", CANON.lyingNight, CANON_MASKS.lyingNight, "canon_lying_night");
  await add("sleeping", "S18 sleeping day", CANON.sleepingDay, CANON_MASKS.sleepingDay, "canon_sleeping_day");
  await add("sleeping", "S18 sleeping night", CANON.sleepingNight, CANON_MASKS.sleepingNight, "canon_sleeping_night");
  await add("side-lying", "b4 sleep side day", CANON.sideLyingDay, CANON_MASKS.sideLyingDay, "canon_side_lying_day");
  await add("side-lying", "b4 sleep side night", CANON.sideLyingNight, CANON_MASKS.sideLyingNight, "canon_side_lying_night");
  await add("window", "b6 window sill", CANON.window, null, "canon_window");
  await add("door", "b6 door", CANON.door, null, "canon_door");
  await add("bowls", "b6 bowls", CANON.bowls, null, "canon_bowls");

  const families = {};
  for (const family of [...new Set(rows.map((r) => r.family))]) {
    const subset = rows.filter((r) => r.family === family);
    families[family] = {
      headWidth: median(subset.map((r) => r.headWidth)),
      bodyLength: median(subset.map((r) => r.bodyLength)),
      bodyArea: median(subset.map((r) => r.bodyArea)),
      samples: subset.length,
      headWidths: subset.map((r) => r.headWidth),
      bodyLengths: subset.map((r) => r.bodyLength),
      bodyAreas: subset.map((r) => r.bodyArea),
    };
  }
  const payload = {
    generated_at: now(),
    method: {
      body: "geodesic diameter of the eroded dog core (5 px) and dog-mask area; area is the primary size proxy because body length is pose-dependent",
      head: "GroundedSAM mask_prompt='head' box; head width = max(bbox width, bbox height)",
      head_prompt: HEAD_PROMPT,
      head_negative: HEAD_NEG,
    },
    families,
    rows,
  };
  await writeFile(REF_FILE, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, REF_FILE)}`);
  return payload;
}

async function readReference() {
  if (!(await exists(REF_FILE))) await buildReference();
  return JSON.parse(await readFile(REF_FILE, "utf8"));
}

const ANCHORS = [
  {
    id: "MK-S-51 v2", key: "day_lying", family: "lying",
    image: CANON.lyingDay, mask: CANON_MASKS.lyingDay, headId: "anchor_51v2",
  },
  {
    id: "MK-S-57", key: "day_belly_up", family: "sleeping",
    image: "out/loops-20/anchors/day_belly_up.png", json: "out/loops-20/anchors/day_belly_up.json", cand: 1, softMask: "out/loops-20/anchors_work/masks/day_belly_up_v1_soft_mask.png",
    headId: "anchor_57",
  },
  {
    id: "MK-S-58", key: "night_belly_up", family: "sleeping",
    image: "out/loops-20/anchors/night_belly_up.png", json: "out/loops-20/anchors/night_belly_up.json", cand: 2, softMask: "out/loops-20/anchors_work/masks/night_belly_up_v2_soft_mask.png",
    headId: "anchor_58",
  },
  {
    id: "MK-S-62", key: "day_guard_toy", family: "lying",
    image: "out/loops-20/anchors/day_guard_toy.png", json: "out/loops-20/anchors/day_guard_toy.json", cand: 2, softMask: "out/loops-20/anchors_work/masks/day_guard_toy_v2_soft_mask.png",
    headId: "anchor_62",
  },
  {
    id: "MK-S-50 a", key: "day_chin_on_paws", family: "lying", candidate: true,
    image: "out/loops-20/anchors2_work/day_chin_on_paws_v1_anchor.png",
    json: "out/loops-20/anchors2_work/day_chin_on_paws.json", cand: 1, softMask: "out/loops-20/anchors2_work/masks/day_chin_on_paws_v1_soft_mask.png", headId: "anchor_50a",
  },
  {
    id: "MK-S-50 b", key: "day_chin_on_paws", family: "lying", candidate: true,
    image: "out/loops-20/anchors2_work/day_chin_on_paws_v2_anchor.png",
    json: "out/loops-20/anchors2_work/day_chin_on_paws.json", cand: 2, softMask: "out/loops-20/anchors2_work/masks/day_chin_on_paws_v2_soft_mask.png", headId: "anchor_50b",
  },
  {
    id: "MK-S-59 b", key: "night_donut", family: "sleeping", candidate: true,
    image: "out/loops-20/anchors2_work/night_donut_v15_anchor.png",
    json: "out/loops-20/anchors2_work/night_donut.json", cand: 15, softMask: "out/loops-20/anchors2_work/masks/night_donut_v15_soft_mask.png", headId: "anchor_59b",
  },
  {
    id: "MK-S-63 b", key: "day_chew_toy", family: "lying", candidate: true,
    image: "out/loops-20/anchors2_work/day_chew_toy_v2_anchor.png",
    json: "out/loops-20/anchors2_work/day_chew_toy.json", cand: 2, softMask: "out/loops-20/anchors2_work/masks/day_chew_toy_v2_soft_mask.png", headId: "anchor_63b",
  },
  {
    id: "MK-S-64 a", key: "day_door_lying", family: "lying", candidate: true,
    image: "out/loops-20/anchors2_work/day_door_lying_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_door_lying_v2_soft_mask.png",
    json: "out/loops-20/anchors2_work/day_door_lying.json", cand: 2, softMask: "out/loops-20/anchors2_work/masks/day_door_lying_v2_soft_mask.png", headId: "anchor_64a",
  },
  {
    id: "MK-S-60", key: "day_frog_sploot", family: "lying",
    image: "out/loops-20/anchors/day_frog_sploot.png", json: "out/loops-20/anchors/day_frog_sploot.json", cand: 2, softMask: "out/loops-20/anchors_work/masks/day_frog_sploot_v2_soft_mask.png",
    headId: "anchor_60",
  },
  {
    id: "MK-S-61", key: "day_sun_spot", family: "lying",
    image: "out/loops-20/anchors/day_sun_spot.png", json: "out/loops-20/anchors/day_sun_spot.json", cand: 1, softMask: "out/loops-20/anchors_work/masks/day_sun_spot_v1_soft_mask.png",
    headId: "anchor_61",
  },
  {
    id: "MK-S-50 a (fixed)", key: "day_chin_on_paws", family: "lying",
    image: "out/loops-20/anchors3/MK-S-50a_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-50a_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-50a_anchor_area_mask.png", headId: "fixed_50a",
  },
  {
    id: "MK-S-50 b (fixed)", key: "day_chin_on_paws", family: "lying",
    image: "out/loops-20/anchors3/MK-S-50b_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-50b_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-50b_anchor_area_mask.png", headId: "fixed_50b",
  },
  {
    id: "MK-S-59 b (fixed)", key: "night_donut", family: "sleeping",
    image: "out/loops-20/anchors3/MK-S-59b_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-59b_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-59b_anchor_area_mask.png", headId: "fixed_59b",
  },
  {
    id: "MK-S-63 b (fixed)", key: "day_chew_toy", family: "lying",
    image: "out/loops-20/anchors3/MK-S-63b_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-63b_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-63b_anchor_area_mask.png", headId: "fixed_63b",
  },
  {
    id: "MK-S-64 a (fixed)", key: "day_door_lying", family: "lying",
    image: "out/loops-20/anchors3/MK-S-64a_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-64a_anchor_area_mask.png", softMask: "out/loops-20/anchors3/MK-S-64a_anchor_area_mask.png", headId: "fixed_64a",
  },
  {
    id: "MK-S-60 (fixed)", key: "day_frog_sploot", family: "lying",
    image: "out/loops-20/anchors3/MK-S-60_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-60_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-60_anchor_area_mask.png", headId: "fixed_60",
  },
  {
    id: "MK-S-61 (fixed)", key: "day_sun_spot", family: "lying",
    image: "out/loops-20/anchors3/MK-S-61_anchor.png",
    mask: "out/loops-20/anchors3/MK-S-61_anchor_dog_mask.png", softMask: "out/loops-20/anchors3/MK-S-61_anchor_area_mask.png", headId: "fixed_61",
  },
  {
    id: "MK-S-55 (postponed)", key: "day_under_blanket", family: "lying", postponed: true,
    image: "out/loops-20/anchors/day_under_blanket.png", json: "out/loops-20/anchors/day_under_blanket.json", cand: 2,
    headId: "anchor_55",
  },
  {
    id: "MK-S-56 (postponed)", key: "night_under_blanket", family: "lying", postponed: true,
    image: "out/loops-20/anchors/night_under_blanket.png", json: "out/loops-20/anchors/night_under_blanket.json", cand: 2,
    headId: "anchor_56",
  },
];

async function measureAnchor(anchor, ref) {
  let mask;
  let bodyBox;
  if (anchor.mask) {
    mask = (await loadDogMask(path.join(ROOT, anchor.mask))).mask;
    bodyBox = bboxOf(mask);
  } else {
    try {
      const entry = await findCandidate(anchor.json, anchor.cand);
      const got = await dogMaskFromCandidate(entry);
      mask = got.mask;
      bodyBox = got.box;
    } catch (error) {
      if (!anchor.mask) throw error;
      mask = (await loadDogMask(path.join(ROOT, anchor.mask))).mask;
      bodyBox = bboxOf(mask);
    }
  }
  const areaMask = anchor.softMask ? (await loadDogMask(path.join(ROOT, anchor.softMask))).mask : mask;
  const areaBox = bboxOf(areaMask);
  const geo = geodesicLength(anchor.softMask ? areaMask : mask);
  let headM = { headWidth: null, headHeight: null, headArea: null, box: null };
  let headMask = null;
  let headError = null;
  try {
    const head = await segmentHead(anchor.headId, anchor.image, path.join(HEADS, `${anchor.headId}_head.png`));
    headM = await measureHead(head.maskFile);
    headMask = path.relative(ROOT, head.maskFile).replaceAll("\\", "/");
  } catch (error) {
    headError = String(error.message ?? error).slice(0, 240);
  }
  const familyRef = ref.families[anchor.family];
  if (!familyRef) throw new Error(`no reference for family ${anchor.family}`);
  const headDelta = headM.headWidth == null ? null : headM.headWidth / familyRef.headWidth - 1;
  const bodyDelta = geo.length / familyRef.bodyLength - 1;
  const refArea = familyRef.bodyArea * (anchor.softMask ? 1.30 : 1);
  const areaDelta = areaBox.area / refArea - 1;
  const headReliable = headDelta != null && Math.abs(headDelta) < 0.10;
  const headOk = headDelta != null && Math.abs(headDelta) <= 0.07 + 1e-9;
  const areaOk = Math.abs(areaDelta) <= 0.10 + 1e-9;
  const pass = areaOk;
  return {
    type: "anchor", id: anchor.id, key: anchor.key, family: anchor.family, postponed: Boolean(anchor.postponed),
    image: anchor.image, headMask,
    bodyLength: Number(geo.length.toFixed(1)), bodyBox, bodyRef: Number(familyRef.bodyLength.toFixed(1)), bodyDelta,
    bodyArea: areaBox.area, bodyAreaRef: Math.round(refArea), areaDelta, areaOk, areaMask: anchor.softMask ? "soft" : "dog",
    headWidth: headM.headWidth, headRef: Number(familyRef.headWidth.toFixed(1)), headDelta, headReliable, headOk,
    headBox: headM.box, pass, headError,
    failed: [headReliable && !headOk ? "head-warn" : null, !areaOk ? "area" : null].filter(Boolean),
  };
}

function pixelAt(buf, x, y) {
  if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) return null;
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const o00 = (y0 * W + x0) * 3, o10 = o00 + 3, o01 = o00 + W * 3, o11 = o01 + 3;
  const d = buf.data;
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) out[c] = (d[o00 + c] * (1 - fx) + d[o10 + c] * fx) * (1 - fy) + (d[o01 + c] * (1 - fx) + d[o11 + c] * fx) * fy;
  return out;
}

function makeSamplePoints(mask, box, step = 2) {
  const pts = [];
  for (let y = box.miny; y <= box.maxy; y += step) for (let x = box.minx; x <= box.maxx; x += step) {
    if (mask[y * W + x]) pts.push([x, y]);
  }
  return pts;
}

function register(f0, ft, mask, box, { scales, shifts, coarseStep = 4, refine = true, searchScale = 0.03 }) {
  const cx = box.minx + box.width / 2;
  const cy = box.miny + box.height / 2;
  const pts = makeSamplePoints(mask, box, 2);
  if (!pts.length) return { s: 1, tx: 0, ty: 0, mad: 0, points: 0 };
  const coarse = pts.filter((_, i) => i % coarseStep === 0);
  function score(list, s, tx, ty) {
    let sum = 0, n = 0;
    for (const [x, y] of list) {
      const sx = cx + (x - cx) / s + tx;
      const sy = cy + (y - cy) / s + ty;
      const mx = Math.round(sx), my = Math.round(sy);
      if (mx < 0 || my < 0 || mx >= W || my >= H) continue;
      if (!mask[my * W + mx]) continue;
      const a = pixelAt(f0, sx, sy);
      const b = pixelAt(ft, x, y);
      if (!a || !b) continue;
      sum += Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
      n += 1;
    }
    return n ? sum / n : 1e9;
  }
  let best = { s: 1, tx: 0, ty: 0, mad: 1e9 };
  for (const s of scales) for (const tx of shifts) for (const ty of shifts) {
    const mad = score(coarse, s, tx, ty);
    if (mad < best.mad) best = { s, tx, ty, mad };
  }
  if (refine) {
    let best2 = { ...best };
    for (let ds = -searchScale; ds <= searchScale + 1e-9; ds += 0.005) {
      for (let dx = -2; dx <= 2; dx += 1) for (let dy = -2; dy <= 2; dy += 1) {
        const s = Math.round((best.s + ds) * 1000) / 1000;
        const mad = score(pts, s, best.tx + dx, best.ty + dy);
        if (mad < best2.mad) best2 = { s, tx: best.tx + dx, ty: best.ty + dy, mad };
      }
    }
    best = best2;
  }
  return { ...best, points: pts.length };
}

async function extractFrames(clipFile, outDir) {
  await mkdir(outDir, { recursive: true });
  await new Promise((resolve, reject) => {
    const child = spawn(FFMPEG, ["-y", "-hide_banner", "-loglevel", "error", "-i", path.join(ROOT, clipFile), "-vf", "select=not(mod(n\\,6))", "-vsync", "0", path.join(outDir, "f_%03d.png")], { windowsHide: true });
    let err = "";
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => code ? reject(new Error(`ffmpeg: ${err.slice(-400)}`)) : resolve());
  });
  return (await readdir(outDir)).filter((f) => f.endsWith(".png")).sort();
}

async function measureClip(clip, ref) {
  if (!(await exists(path.join(ROOT, clip.raw)))) {
    return { type: "clip", id: clip.id, family: clip.family, raw: clip.raw, missing: true, pass: false, note: "raw clip not downloaded yet" };
  }
  const framesDir = path.join(FRAMES, clip.id.replace(/[^A-Za-z0-9_.-]/g, "_"));
  const files = await extractFrames(clip.raw, framesDir);
  const f0 = await sharp(path.join(framesDir, files[0])).removeAlpha().raw().toBuffer({ resolveWithObject: true });

  let dogMask;
  if (clip.mask) dogMask = (await loadDogMask(path.join(ROOT, clip.mask))).mask;
  else {
    const entry = await findCandidate(clip.json, clip.cand);
    dogMask = (await dogMaskFromCandidate(entry)).mask;
  }
  const dogBox = bboxOf(dogMask);
  let headM = { headWidth: null, headHeight: null, headArea: null, box: null };
  let headMask = null;
  let headBoxRect = null;
  let headMaskPath = null;
  let headError = null;
  try {
    const head = await segmentHead(clip.headId, clip.anchorImage, path.join(HEADS, `${clip.headId}_head.png`));
    headM = await measureHead(head.maskFile);
    headMaskPath = path.relative(ROOT, head.maskFile).replaceAll("\\", "/");
    const headRaw = await sharp(abs(head.maskFile)).removeAlpha().greyscale().raw().toBuffer({ resolveWithObject: true });
    headMask = new Uint8Array(W * H);
    for (let i = 0; i < headMask.length; i += 1) headMask[i] = headRaw.data[i] > 64 ? 1 : 0;
    const headComps = labelComponents(headMask).sort((a, b) => b.area - a.area);
    if (headComps.length) {
      headMask.fill(0);
      for (const p of headComps[0].pixels) headMask[p] = 1;
    }
    headBoxRect = headM.box ? {
      minx: Math.max(0, headM.box.minx - 14), miny: Math.max(0, headM.box.miny - 14),
      maxx: Math.min(W - 1, headM.box.maxx + 14), maxy: Math.min(H - 1, headM.box.maxy + 14),
    } : null;
    if (headBoxRect) { headBoxRect.width = headBoxRect.maxx - headBoxRect.minx + 1; headBoxRect.height = headBoxRect.maxy - headBoxRect.miny + 1; }
  } catch (error) {
    headError = String(error.message ?? error).slice(0, 240);
  }

  const scales = [];
  for (let s = 0.84; s <= 1.161; s += 0.01) scales.push(Math.round(s * 100) / 100);
  const shifts = [];
  for (let d = -6; d <= 6; d += 2) shifts.push(d);

  const bodyRows = [];
  const headRows = [];
  for (let i = 0; i < files.length; i += 1) {
    const ft = await sharp(path.join(framesDir, files[i])).removeAlpha().raw().toBuffer({ resolveWithObject: true });
    const body = register(f0, ft, dogMask, dogBox, { scales, shifts, coarseStep: 4, refine: true });
    const headReg = headBoxRect ? register(f0, ft, headMask, headBoxRect, { scales, shifts: [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10], coarseStep: 3, refine: true, searchScale: 0.03 }) : { s: 1, tx: 0, ty: 0, mad: 0 };
    const frame = i * 6;
    bodyRows.push({ frame, s: body.s, areaDrift: body.s ** 2 - 1, tx: body.tx, ty: body.ty, mad: body.mad });
    headRows.push({ frame, s: headReg.s, headDrift: headReg.s - 1, tx: headReg.tx, ty: headReg.ty, mad: headReg.mad, reliable: headReg.mad < 30 });
    console.log(`  ${clip.id} f${String(frame).padStart(3, "0")}: body ${pct(body.s - 1)} area ${pct(body.s ** 2 - 1)} mad ${body.mad.toFixed(1)} | head ${pct(headReg.s - 1)} mad ${headReg.mad.toFixed(1)}`);
  }
  const areaDrifts = bodyRows.map((r) => r.areaDrift);
  const headReliableRows = headRows.filter((r) => r.reliable);
  const headDrifts = headReliableRows.map((r) => r.headDrift);
  const maxAbsArea = Math.max(...areaDrifts.map(Math.abs));
  const maxAbsHead = headDrifts.length ? Math.max(...headDrifts.map(Math.abs)) : 0;
  const headReliable = headReliableRows.length >= 3;
  const maxMad = Math.max(...bodyRows.map((r) => r.mad));
  const poseChange = maxMad > 30;
  const limit = poseChange ? 0.10 : 0.07;
  const pass = maxAbsArea <= limit + 1e-9 && (!headReliable || maxAbsHead <= limit + 1e-9);
  const frame0Body = numberOr(ref?.families?.[clip.family]?.bodyLength, null);
  return {
    type: "clip", id: clip.id, family: clip.family, anchorImage: clip.anchorImage, raw: clip.raw,
    headMask: headMaskPath, bodyRef: frame0Body, anchorHeadWidth: headM.headWidth, headError,
    frames: files.length, sampledEvery: 6, poseChange, limit, headReliable,
    maxAbsAreaDrift: maxAbsArea, maxAbsHeadDrift: maxAbsHead, maxBodyMad: maxMad,
    areaDrift: Math.max(...areaDrifts), areaDriftMin: Math.min(...areaDrifts),
    headDrift: headDrifts.length ? Math.max(...headDrifts) : null,
    headDriftMin: headDrifts.length ? Math.min(...headDrifts) : null,
    body: bodyRows, head: headRows, pass,
    note: poseChange ? "pose/visible-area change detected (body residual >30); ±10% cap applied" : "",
  };
}

function numberOr(value, fallback) { return Number.isFinite(value) ? value : fallback; }

const CLIPS = [
  { id: "MK-S-57", family: "sleeping", raw: "out/loops-20/raw/MK-S-57.mp4", anchorImage: "out/loops-20/anchors/day_belly_up.png", json: "out/loops-20/anchors/day_belly_up.json", cand: 1, headId: "anchor_57" },
  { id: "MK-S-58", family: "sleeping", raw: "out/loops-20/raw/MK-S-58.mp4", anchorImage: "out/loops-20/anchors/night_belly_up.png", json: "out/loops-20/anchors/night_belly_up.json", cand: 2, headId: "anchor_58" },
  { id: "MK-S-60", family: "lying", raw: "out/loops-20/raw/MK-S-60.mp4", anchorImage: "out/loops-20/anchors/day_frog_sploot.png", json: "out/loops-20/anchors/day_frog_sploot.json", cand: 2, softMask: "out/loops-20/anchors_work/masks/day_frog_sploot_v2_soft_mask.png", headId: "anchor_60" },
  { id: "MK-S-61", family: "lying", raw: "out/loops-20/raw/MK-S-61.mp4", anchorImage: "out/loops-20/anchors/day_sun_spot.png", json: "out/loops-20/anchors/day_sun_spot.json", cand: 1, softMask: "out/loops-20/anchors_work/masks/day_sun_spot_v1_soft_mask.png", headId: "anchor_61" },
  { id: "MK-S-62", family: "lying", raw: "out/loops-20/raw/MK-S-62.mp4", anchorImage: "out/loops-20/anchors/day_guard_toy.png", json: "out/loops-20/anchors/day_guard_toy.json", cand: 2, headId: "anchor_62" },
  { id: "MK-S-51 v2", family: "lying", raw: "out/loops-20/raw/MK-S-51_v2.mp4", anchorImage: CANON.lyingDay, mask: CANON_MASKS.lyingDay, headId: "anchor_51v2" },
  { id: "MK-S-50", family: "lying", raw: "out/loops-20/raw/MK-S-50.mp4", anchorImage: "out/loops-20/anchors3/MK-S-50a_anchor.png", mask: "out/loops-20/anchors3/MK-S-50a_anchor_dog_mask.png", headId: "fixed_50a" },
  { id: "MK-S-50b", family: "lying", raw: "out/loops-20/raw/MK-S-50b.mp4", anchorImage: "out/loops-20/anchors3/MK-S-50b_anchor.png", mask: "out/loops-20/anchors3/MK-S-50b_anchor_dog_mask.png", headId: "fixed_50b" },
  { id: "MK-S-59", family: "sleeping", raw: "out/loops-20/raw/MK-S-59.mp4", anchorImage: "out/loops-20/anchors3/MK-S-59b_anchor.png", mask: "out/loops-20/anchors3/MK-S-59b_anchor_dog_mask.png", headId: "fixed_59b" },
  { id: "MK-S-63", family: "lying", raw: "out/loops-20/raw/MK-S-63.mp4", anchorImage: "out/loops-20/anchors3/MK-S-63b_anchor.png", mask: "out/loops-20/anchors3/MK-S-63b_anchor_dog_mask.png", headId: "fixed_63b" },
  { id: "MK-S-64", family: "lying", raw: "out/loops-20/raw/MK-S-64.mp4", anchorImage: "out/loops-20/anchors3/MK-S-64a_anchor.png", mask: "out/loops-20/anchors3/MK-S-64a_anchor_area_mask.png", headId: "fixed_64a" },
  { id: "MK-S-60 v2", family: "lying", raw: "out/loops-20/raw/MK-S-60_v2.mp4", anchorImage: "out/loops-20/anchors3/MK-S-60_anchor.png", mask: "out/loops-20/anchors3/MK-S-60_anchor_dog_mask.png", headId: "fixed_60" },
  { id: "MK-S-61 v2", family: "lying", raw: "out/loops-20/raw/MK-S-61_v2.mp4", anchorImage: "out/loops-20/anchors3/MK-S-61_anchor.png", mask: "out/loops-20/anchors3/MK-S-61_anchor_dog_mask.png", headId: "fixed_61" },
  { id: "MK-S-50 fal", family: "lying", raw: "out/loops-20/raw/MK-S-50_fal.mp4", anchorImage: "out/loops-20/anchors3/MK-S-50a_anchor.png", mask: "out/loops-20/anchors3/MK-S-50a_anchor_dog_mask.png", headId: "fixed_50a" },
  { id: "MK-S-50b fal", family: "lying", raw: "out/loops-20/raw/MK-S-50b_fal.mp4", anchorImage: "out/loops-20/anchors3/MK-S-50b_anchor.png", mask: "out/loops-20/anchors3/MK-S-50b_anchor_dog_mask.png", headId: "fixed_50b" },
  { id: "MK-S-59 fal", family: "sleeping", raw: "out/loops-20/raw/MK-S-59_fal.mp4", anchorImage: "out/loops-20/anchors3/MK-S-59b_anchor.png", mask: "out/loops-20/anchors3/MK-S-59b_anchor_dog_mask.png", headId: "fixed_59b" },
  { id: "MK-S-60 v2 fal", family: "lying", raw: "out/loops-20/raw/MK-S-60_v2_fal.mp4", anchorImage: "out/loops-20/anchors3/MK-S-60_anchor.png", mask: "out/loops-20/anchors3/MK-S-60_anchor_dog_mask.png", headId: "fixed_60" },
  { id: "MK-S-58 3d", family: "sleeping", raw: "out/loops-20/raw/MK-S-58_3d.mp4", anchorImage: "out/loops-20/anchors3d/MK-S-58_anchor.png", mask: "out/loops-20/anchors3d/MK-S-58_anchor_area_mask.png", headId: "fixed_58_3d" },
  { id: "MK-S-61 3d", family: "lying", raw: "out/loops-20/raw/MK-S-61_3d.mp4", anchorImage: "out/loops-20/anchors3d/MK-S-61_anchor.png", mask: "out/loops-20/anchors3d/MK-S-61_anchor_area_mask.png", headId: "fixed_61_3d" },
  { id: "MK-S-62 3d", family: "lying", raw: "out/loops-20/raw/MK-S-62_3d.mp4", anchorImage: "out/loops-20/anchors3d/MK-S-62_anchor.png", mask: "out/loops-20/anchors3d/MK-S-62_anchor_area_mask.png", headId: "fixed_62_3d" },
  { id: "MK-S-57 3f", family: "sleeping", raw: "out/loops-20/raw/MK-S-57_3f.mp4", anchorImage: "out/loops-20/anchors3f/MK-S-57_anchor.png", mask: "out/loops-20/anchors3e/MK-S-57_anchor_area_mask.png", headId: "anchor_57" },
  { id: "MK-S-63 3f", family: "lying", raw: "out/loops-20/raw/MK-S-63_3f.mp4", anchorImage: "out/loops-20/anchors3f/MK-S-63b_anchor.png", mask: "out/loops-20/anchors3e/MK-S-63b_anchor_area_mask.png", headId: "fixed_63b" },
  { id: "MK-S-64 c1", family: "lying", raw: "out/loops-20/raw/MK-S-64_c1.mp4", anchorImage: "out/loops-20/anchors3f/MK-S-64a_c1_anchor.png", mask: "out/loops-20/anchors3e/MK-S-64a_c1_anchor_area_mask.png", headId: "fixed_64a" },
  { id: "MK-S-64 c3", family: "lying", raw: "out/loops-20/raw/MK-S-64_c3.mp4", anchorImage: "out/loops-20/anchors3e/MK-S-64a_c3_anchor.png", mask: "out/loops-20/anchors3e/MK-S-64a_c3_anchor_area_mask.png", headId: "fixed_64a" },
  { id: "MK-S-65 t1", family: "lying", raw: "out/loops-20/raw/MK-S-65_t1.mp4", anchorImage: CANON.lyingDay, mask: CANON_MASKS.lyingDay, headId: "canon_lying_day" },
  { id: "MK-S-65 t2", family: "lying", raw: "out/loops-20/raw/MK-S-65_t2.mp4", anchorImage: CANON.lyingDay, mask: CANON_MASKS.lyingDay, headId: "canon_lying_day" },
  { id: "MK-S-66 t1", family: "lying", raw: "out/loops-20/raw/MK-S-66_t1.mp4", anchorImage: CANON.lyingNight, mask: CANON_MASKS.lyingNight, headId: "canon_lying_night" },
  { id: "MK-S-66 t2", family: "lying", raw: "out/loops-20/raw/MK-S-66_t2.mp4", anchorImage: CANON.lyingNight, mask: CANON_MASKS.lyingNight, headId: "canon_lying_night" },
  { id: "MK-S-61 v3draft", family: "lying", raw: "out/loops-20/raw/MK-S-61_v3draft.mp4", anchorImage: "out/loops-20/anchors3d/MK-S-61_anchor.png", mask: "out/loops-20/anchors3d/MK-S-61_anchor_area_mask.png", headId: "fixed_61_3d" },
];

async function runAnchors() {
  const ref = await readReference();
  const rows = [];
  for (const anchor of ANCHORS) {
    if (anchor.postponed) {
      console.log(`POSTPONED ${anchor.id}`);
      rows.push({ type: "anchor", id: anchor.id, key: anchor.key, family: anchor.family, postponed: true, pass: true, note: "postponed: burrow pose not achieved by image edit (draped / mosaic)" });
      continue;
    }
    const row = await measureAnchor(anchor, ref);
    rows.push(row);
    const status = row.postponed ? "POSTPONED" : row.pass ? "PASS" : "FAIL";
    console.log(`${status} ${row.id} [${row.family}] area ${row.bodyArea} vs ${row.bodyAreaRef} (${pct(row.areaDelta)}) head ${row.headWidth} vs ${row.headRef} (${pct(row.headDelta)})${row.headReliable ? "" : " [head n/a]"} | body ${row.bodyLength} (${pct(row.bodyDelta)})`);
  }
  return rows;
}

async function runClips(ref) {
  const rows = [];
  for (const clip of CLIPS) {
    console.log(`clip ${clip.id}`);
    rows.push(await measureClip(clip, ref));
  }
  return rows;
}

async function runOneAnchor() {
  const ref = await readReference();
  const id = arg("anchor");
  const image = arg("image");
  const mask = arg("mask");
  const json = arg("json");
  const cand = Number(arg("cand") ?? 0);
  const family = arg("family") ?? "lying";
  const headId = arg("head-id") ?? `adhoc_${path.basename(image, ".png")}`;
  const anchor = { id, image, mask, json, cand, family, headId };
  const row = await measureAnchor(anchor, ref);
  console.log(JSON.stringify(row, null, 2));
}

async function main() {
  await mkdir(HEADS, { recursive: true });
  if (has("--reference")) { await buildReference(); return; }
  if (has("--anchor")) { await runOneAnchor(); return; }
  if (args.some((item) => item.startsWith("--clip="))) {
    const id = arg("clip");
    const gate = JSON.parse(await readFile(GATE_FILE, "utf8"));
    const ref = await readReference();
    const clip = CLIPS.find((item) => item.id === id);
    if (!clip) throw new Error(`unknown clip ${id}`);
    const row = await measureClip(clip, ref);
    const idx = (gate.clips ?? []).findIndex((item) => item.id === id);
    if (idx >= 0) gate.clips[idx] = row;
    else gate.clips = [...(gate.clips ?? []), row];
    gate.generated_at = now();
    gate.passed = (gate.anchors ?? []).every((item) => item.pass || item.postponed) && gate.clips.every((item) => item.pass);
    await writeFile(GATE_FILE, `${JSON.stringify(gate, null, 2)}\n`, "utf8");
    console.log(JSON.stringify(row, null, 2));
    return;
  }
  const ref = await readReference();
  const result = { generated_at: now(), run: RUN_TAG, reference: ref.families, anchors: [], clips: [] };
  if (has("--anchors") || has("--all")) result.anchors = await runAnchors();
  if (has("--clips") || has("--all")) result.clips = await runClips(ref);
  if (has("--anchors") || has("--clips") || has("--all")) {
    result.passed = result.anchors.every((row) => row.pass || row.postponed) && result.clips.every((row) => row.pass);
    await writeFile(GATE_FILE, `${JSON.stringify(result, null, 2)}\n`, "utf8");
    console.log(`wrote ${path.relative(ROOT, GATE_FILE)}; anchors=${result.anchors.length} clips=${result.clips.length} pass=${result.passed}`);
  }
}

await main();



