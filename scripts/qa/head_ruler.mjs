#!/usr/bin/env node
/**
 * head_ruler.mjs - pose-independent size ruler for loops-20 (Stage 4c).
 *
 * Ruler = the dog head box from Grounding DINO (query "dog head"); size is the
 * longer side of the head box. Where a bright round collar tag is visible, its
 * longest axis is logged as a secondary ruler.
 *
 * The model returns two "dog head" detections on these companion shots: the
 * whole dog and the head. The head is the smaller detection nested inside the
 * larger one. If only the whole-dog box comes back, a "head" query is used and
 * the fallback is recorded.
 *
 * The cushion canon is the median head size over the four accepted preset
 * frames. Floor places scale linearly with the contact-line y; the line is fit
 * through the cushion floor depth (y=1160, centre of the footprint on the floor)
 * and the b6 day_door canon. The ruler is valid only for frontal sit/stand heads;
 * other poses are checked on same-scale sheets by eye. Window/armchair have
 * their own canon only if an accepted frame exists.
 *
 * Usage:
 *   node scripts/qa/head_ruler.mjs --canon
 *   node scripts/qa/head_ruler.mjs --audit
 *   node scripts/qa/head_ruler.mjs --all
 *   node scripts/qa/head_ruler.mjs --image <png> --key <id> [--place cushion|floor|window] [--mask <png>]
 *
 * Paid calls: Grounding DINO "dog head" only, cached in build/head_ruler/heads/.
 * Every call is logged to out/loops-20/costs.csv with run=loops20-stage4c.
 * Temporary files live under build/head_ruler/.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { access, appendFile, mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { spawnSync } from "node:child_process";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });
const W = 720;
const H = 1280;
const RUN = path.join(ROOT, "out", "loops-20");
const COSTS = path.join(RUN, "costs.csv");
const WORK = path.join(ROOT, "build", "head_ruler");
const HEADS = path.join(WORK, "heads");
const FRAMES = path.join(WORK, "frames");
const CANON_FILE = path.join(RUN, "head_ruler_canon.json");
const AUDIT_FILE = path.join(RUN, "head_ruler_audit.json");
const FIXED_FILE = path.join(RUN, "head_ruler_fixed4c.json");
const MAP_FILE = path.join(WORK, "take_anchor.json");
const RUN_TAG = "loops20-stage4c";
const DINO_MODEL = "adirik/grounding-dino";
const DINO_VERSION = "efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa";
const DINO_EST = 0.005;
const API = "https://api.replicate.com/v1";
const HEAD_PROMPT = "dog head";
const HEAD_FALLBACK = "head";
const BOX_THRESHOLD = 0.1;
const HEAD_MIN_AREA = 4000;
const HEAD_MAX_AREA = 22000;
const HEAD_MIN_WIDTH = 70;
const HEAD_MAX_WIDTH = 200;
const HEAD_MIN_HEIGHT = 50;
const HEAD_MAX_HEIGHT = 160;
const TAG_MIN_AREA = 12;
const TAG_MAX_AREA = 2500;

const require = createRequire(import.meta.url);
const FFMPEG = require("ffmpeg-static");

const args = process.argv.slice(2);
const has = (flag) => args.includes(flag);
const arg = (name) => {
  const hit = args.find((item) => item.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};

const now = () => new Date().toISOString();
const median = (values) => {
  const sorted = [...values].filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};
const round = (v, d = 1) => (v == null ? null : Number(v.toFixed(d)));
const pct = (v) => (v == null ? "n/a" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`);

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

const abs = (file) => (path.isAbsolute(file) ? file : path.join(ROOT, file));
const rel = (file) => path.relative(ROOT, abs(file)).replaceAll("\\", "/");

async function loadMask(file, threshold = 64) {
  const meta = await sharp(abs(file)).metadata();
  if (meta.channels >= 4) {
    const { data, info } = await sharp(abs(file)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const mask = new Uint8Array(info.width * info.height);
    for (let i = 0; i < mask.length; i += 1) mask[i] = data[i * info.channels + 3] > threshold ? 1 : 0;
    return { mask, width: info.width, height: info.height };
  }
  const { data, info } = await sharp(abs(file)).toColourspace("b-w").raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(info.width * info.height);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i] > threshold ? 1 : 0;
  return { mask, width: info.width, height: info.height };
}

function labelComponents(mask, width, height) {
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
    comps.push({ pixels, area: pixels.length, minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 });
  }
  return comps;
}

/** Bottom-centre of a binary mask. */
function contactFromMask(mask, width, height) {
  let maxy = -1;
  for (let i = 0; i < mask.length; i += 1) if (mask[i]) {
    const y = (i / width) | 0;
    if (y > maxy) maxy = y;
  }
  if (maxy < 0) return null;
  let sum = 0, count = 0;
  for (let y = Math.max(0, maxy - 2); y <= maxy; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (mask[y * width + x]) { sum += x; count += 1; }
    }
  }
  return { x: count ? sum / count : width / 2, y: maxy };
}

function boxFromDino(bbox) {
  const [x1, y1, x2, y2] = bbox.map((v) => Math.round(v));
  return { minx: x1, miny: y1, maxx: x2, maxy: y2, width: x2 - x1 + 1, height: y2 - y1 + 1, area: (x2 - x1 + 1) * (y2 - y1 + 1) };
}
function boxesOverlap(a, b) {
  const ix = Math.max(0, Math.min(a.maxx, b.maxx) - Math.max(a.minx, b.minx) + 1);
  const iy = Math.max(0, Math.min(a.maxy, b.maxy) - Math.max(a.miny, b.miny) + 1);
  return ix * iy;
}

async function dinoPredict(key, imageFile, query) {
  const cacheFile = path.join(HEADS, `${key}__${query.replaceAll(" ", "_")}_${String(BOX_THRESHOLD).replace(".", "")}.json`);
  if (await exists(cacheFile)) {
    const data = JSON.parse(await readFile(cacheFile, "utf8"));
    return { detections: data.detections, cached: true, cost: 0, predictionId: data.predictionId };
  }
  const token = process.env.REPLICATE_API_TOKEN;
  if (!token) throw new Error("REPLICATE_API_TOKEN missing");
  fal.config({ credentials: process.env.FAL_KEY });
  const buf = await readFile(abs(imageFile));
  const url = await fal.storage.upload(new Blob([buf], { type: "image/png" }));
  let predictionId = "";
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const res = await fetch(`${API}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ version: DINO_VERSION, input: { image: url, query, box_threshold: BOX_THRESHOLD, text_threshold: BOX_THRESHOLD, show_visualisation: false } }),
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
    await new Promise((r) => setTimeout(r, 2000));
    const res = await fetch(`${API}/predictions/${predictionId}`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) continue;
    prediction = await res.json();
    const status = String(prediction.status ?? "").toLowerCase();
    if (status === "succeeded") break;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${prediction.error ?? ""}`);
  }
  if (!prediction) throw new Error("replicate timeout");
  const output = prediction.output ?? {};
  const detections = Array.isArray(output.detections) ? output.detections : [];
  await mkdir(path.dirname(cacheFile), { recursive: true });
  await writeFile(cacheFile, `${JSON.stringify({ query, predictionId, detections, generated_at: now() }, null, 2)}\n`, "utf8");
  const cost = Number(prediction.cost ?? prediction.metrics?.cost ?? DINO_EST);
  await appendCost({
    timestamp: now(), label: `GroundingDINO ${query} ${key}`, provider: "replicate", model: DINO_MODEL,
    estimate_usd: DINO_EST, actual_usd: Number.isFinite(cost) && cost > 0 ? cost : "",
    job_id: predictionId, status: "ok", output: rel(cacheFile),
    note: `query=${query}; image=${rel(imageFile)}`,
  });
  return { detections, cached: false, cost: Number.isFinite(cost) && cost > 0 ? cost : DINO_EST, predictionId };
}

/**
 * Pick the head box from low-threshold detections. The largest box is the
 * whole dog; the head is a head-sized box nested in it. If the "dog head"
 * query yields no head-sized box, a "head" query is used and recorded.
 */
function pickHeadBox(detections, tailCenter = null) {
  const dets = detections
    .filter((d) => Array.isArray(d.bbox) && d.bbox.length === 4)
    .map((d) => ({ ...d, box: boxFromDino(d.bbox) }))
    .sort((a, b) => b.box.area - a.box.area);
  if (!dets.length) return { head: null, dogBox: null, dets };
  const pairs = [];
  for (const head of dets) {
    const h = head.box;
    if (h.area < HEAD_MIN_AREA || h.area > HEAD_MAX_AREA) continue;
    if (h.width < HEAD_MIN_WIDTH || h.width > HEAD_MAX_WIDTH) continue;
    if (h.height < HEAD_MIN_HEIGHT || h.height > HEAD_MAX_HEIGHT) continue;
    const aspect = h.width / h.height;
    if (aspect < 0.65 || aspect > 2.8) continue;
    const dogs = dets.filter((d) => {
      const b = d.box;
      if (b === h) return false;
      if (b.area < 1.3 * h.area) return false;
      if (h.area > 0.8 * b.area) return false;
      return boxesOverlap(h, b) >= 0.6 * h.area;
    }).sort((a, b) => b.box.area - a.box.area);
    if (!dogs.length) continue;
    const dog = dogs[0];
    const cx = (h.minx + h.maxx) / 2, cy = (h.miny + h.maxy) / 2;
    const distTail = tailCenter ? Math.hypot(cx - tailCenter.x, cy - tailCenter.y) : 0;
    pairs.push({ head, dog, distTail, score: head.confidence + 0.15 * dog.confidence });
  }
  if (!pairs.length) return { head: null, dogBox: dets[0].box, dets };
  if (tailCenter) {
    pairs.sort((a, b) => {
      if (Math.abs(a.distTail - b.distTail) > 12) return b.distTail - a.distTail;
      return b.head.confidence - a.head.confidence;
    });
  } else {
    pairs.sort((a, b) => {
      if (Math.abs(a.head.confidence - b.head.confidence) > 0.003) return b.head.confidence - a.head.confidence;
      return b.head.box.area - a.head.box.area;
    });
  }
  return { head: pairs[0].head.box, dogBox: pairs[0].dog.box, dets, headConfidence: pairs[0].head.confidence };
}

/** Highest-confidence small "tail" box, used only to orient the head search. */
function pickTailBox(detections) {
  const dets = detections
    .filter((d) => Array.isArray(d.bbox) && d.bbox.length === 4)
    .map((d) => ({ ...d, box: boxFromDino(d.bbox) }))
    .filter((d) => d.box.area >= 300 && d.box.area <= 12000)
    .sort((a, b) => b.confidence - a.confidence);
  return dets[0]?.box ?? null;
}

async function detectHead(key, imageFile, orientTail = false) {
  const first = await dinoPredict(key, imageFile, HEAD_PROMPT);
  let tailBox = null;
  let tailDetections = [];
  let tailCenter = null;
  if (orientTail) {
    const tail = await dinoPredict(key, imageFile, "tail");
    tailDetections = tail.detections ?? [];
    tailBox = pickTailBox(tailDetections);
    tailCenter = tailBox ? { x: (tailBox.minx + tailBox.maxx) / 2, y: (tailBox.miny + tailBox.maxy) / 2 } : null;
  }
  let picked = pickHeadBox(first.detections, tailCenter);
  let used = HEAD_PROMPT;
  if (!picked.head) {
    const fallback = await dinoPredict(key, imageFile, HEAD_FALLBACK);
    used = HEAD_FALLBACK;
    picked = pickHeadBox(fallback.detections, tailCenter);
  }
  if (!picked.head) return null;
  const head = picked.head;
  const size = Math.max(head.width, head.height);
  return {
    box: head,
    dogBox: picked.dogBox,
    tailBox,
    width: head.width,
    height: head.height,
    size,
    diagonal: Math.hypot(head.width, head.height),
    area: head.area,
    prompt: used,
    detections: picked.dets.map((d) => ({ bbox: d.bbox, confidence: round(d.confidence, 4), label: d.label })),
    tailDetections: tailDetections.map((d) => ({ bbox: d.bbox, confidence: round(d.confidence, 4), label: d.label })),
    cached: first.cached,
  };
}

/** Bright round blob on the collar: longest axis of the best circular bright component near the head. */
function detectTag(imageRaw, width, height, headBox, dogMask) {
  const { data, channels } = imageRaw;
  const x0 = Math.max(0, headBox.minx - 45);
  const x1 = Math.min(width - 1, headBox.maxx + 45);
  const y0 = Math.max(0, headBox.miny + Math.round(headBox.height * 0.25));
  const y1 = Math.min(height - 1, headBox.maxy + 110);
  const mask = new Uint8Array(width * height);
  for (let y = y0; y <= y1; y += 1) for (let x = x0; x <= x1; x += 1) {
    const o = (y * width + x) * channels;
    const r = data[o], g = data[o + 1], b = data[o + 2];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const sat = mx ? (mx - mn) / mx : 0;
    if (lum >= 175 && sat <= 0.32 && mx - mn <= 40) mask[y * width + x] = 1;
  }
  const comps = labelComponents(mask, width, height).filter((c) => {
    if (c.area < TAG_MIN_AREA || c.area > TAG_MAX_AREA) return false;
    if (c.width < 4 || c.height < 4) return false;
    const aspect = c.width / c.height;
    if (aspect < 0.62 || aspect > 1.61) return false;
    const fill = c.area / (c.width * c.height);
    if (fill < 0.52) return false;
    let perim = 0;
    for (const p of c.pixels) {
      const x = p % width, y = (p / width) | 0;
      if (x === 0 || y === 0 || x === width - 1 || y === height - 1) { perim += 1; continue; }
      if (!mask[p - 1] || !mask[p + 1] || !mask[p - width] || !mask[p + width]) perim += 1;
    }
    const circ = perim ? (4 * Math.PI * c.area) / (perim * perim) : 0;
    if (circ < 0.45) return false;
    const cx = Math.round((c.minx + c.maxx) / 2), cy = Math.round((c.miny + c.maxy) / 2);
    if (dogMask && !dogMask[cy * width + cx]) {
      let near = false;
      for (let dy = -4; dy <= 4 && !near; dy += 1) for (let dx = -4; dx <= 4; dx += 1) {
        const nx = cx + dx, ny = cy + dy;
        if (nx >= 0 && ny >= 0 && nx < width && ny < height && dogMask[ny * width + nx]) { near = true; break; }
      }
      if (!near) return false;
    }
    return true;
  });
  if (!comps.length) return null;
  const target = { x: (headBox.minx + headBox.maxx + 1) / 2, y: headBox.maxy };
  comps.sort((a, b) => {
    const da = Math.hypot((a.minx + a.maxx) / 2 - target.x, (a.miny + a.maxy) / 2 - target.y);
    const db = Math.hypot((b.minx + b.maxx) / 2 - target.x, (b.miny + b.maxy) / 2 - target.y);
    return da - db;
  });
  const tag = comps[0];
  return {
    diameter: Math.max(tag.width, tag.height),
    width: tag.width,
    height: tag.height,
    center: { x: Math.round((tag.minx + tag.maxx) / 2), y: Math.round((tag.miny + tag.maxy) / 2) },
    area: tag.area,
  };
}

async function measureImage({ key, image, place, mask }) {
  await mkdir(HEADS, { recursive: true });
  const orientTail = /^fixed4c_/.test(key)
    ? /MK-S-58/.test(key)
    : /MK-S-57|MK-S-58|belly_up/i.test(`${key} ${image}`);
  const head = await detectHead(key, image, orientTail);
  if (!head) throw new Error(`no head detection for ${image}`);
  let dog = null;
  let contact = null;
  if (mask && await exists(mask)) {
    dog = await loadMask(mask, 64);
    contact = contactFromMask(dog.mask, dog.width, dog.height);
  }
  const raw = await sharp(abs(image)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const tag = detectTag(raw, raw.info.width, raw.info.height, head.box, dog?.mask);
  return {
    key,
    image: rel(image),
    place: place ?? null,
    maskFile: mask ? rel(mask) : null,
    headBox: head.box,
    dogBox: head.dogBox,
    headSize: round(head.size),
    headWidth: head.width,
    headHeight: head.height,
    headDiagonal: round(head.diagonal, 2),
    headCenter: { x: Math.round((head.box.minx + head.box.maxx + 1) / 2), y: Math.round((head.box.miny + head.box.maxy + 1) / 2) },
    tagDiameter: tag ? round(tag.diameter) : null,
    tag: tag ? { width: tag.width, height: tag.height, center: tag.center } : null,
    contact: contact ? { x: Math.round(contact.x), y: contact.y } : null,
    detection: { query: head.prompt, model: DINO_MODEL, detections: head.detections, cached: head.cached },
  };
}

const CUSHION_CANON = [
  { key: "canon_standing", image: "out/room-v2/bases/base_day_standing_S18.png", mask: "out/room-v2/bases/masks/base_day_standing_S18_mask.png" },
  { key: "canon_sitting", image: "out/room-v2/bases/base_day_sitting_S18_c2.png", mask: "out/room-v2/bases/masks/base_day_sitting_S18_c2_mask.png" },
  { key: "canon_lying_day", image: "out/room-v2/bases/base_day_lying_S18.png", mask: "out/room-v2/bases/masks/base_day_lying_S18_mask.png" },
  { key: "canon_lying_night", image: "out/room-v2/bases/base_night_lying_S18.png", mask: "out/room-v2/bases/masks/base_night_lying_S18__night_c1_mask.png" },
];
/** Stage 4d: floor-plane fit uses the centre of the cushion footprint on the floor, not the top contact. */
const CUSHION_FLOOR_Y = 1160;
const DOOR_CANON = {
  key: "canon_door", image: "out/base-pack/b6/bookend/canon/day_door.png", mask: "out/base-pack/b6/bookend/canon/masks/day_door_dog.png", place: "floor",
};
const WINDOW_CANON = {
  key: "canon_window", image: "out/base-pack/b6/bookend/canon/day_window_sill.png", mask: "out/base-pack/b6/bookend/canon/masks/day_window_sill_dog.png", place: "window",
};
const ARMCHAIR_CANDIDATES = [
  "out/armchair-sleep-test/bookend/canon/day_armchair_sleep.png",
  "out/armchair-sleep-test/room_armchair.png",
  "out/base-pack/b5/canon/day_armchair.png",
  "out/base-pack/b6/bookend/canon/day_armchair.png",
];

async function buildCanon() {
  const rows = [];
  for (const item of CUSHION_CANON) rows.push(await measureImage({ ...item, place: "cushion" }));
  const door = await measureImage({ ...DOOR_CANON });
  const window = await measureImage({ ...WINDOW_CANON });
  let armchair = null;
  for (const candidate of ARMCHAIR_CANDIDATES) {
    if (await exists(candidate)) { armchair = await measureImage({ key: "canon_armchair", image: candidate, place: "armchair" }); break; }
  }
  const cushionContact = median(rows.map((r) => r.contact?.y));
  const cushionHead = median(rows.map((r) => r.headSize));
  const doorContact = door.contact?.y ?? 990;
  const doorHead = door.headSize;
  const slope = (cushionHead - doorHead) / (CUSHION_FLOOR_Y - doorContact);
  const intercept = cushionHead - slope * CUSHION_FLOOR_Y;
  const payload = {
    generated_at: now(),
    method: {
      head: "Grounding DINO query='dog head'; head = the smaller nested detection, size = longer box side",
      tag: "bright round blob on the collar, longest axis; null when not found",
      perspective: "floor-plane linear fit through the cushion floor-depth point (centre of the cushion footprint on the floor, y=1160) and the b6 day_door canon",
    },
    cushion: {
      frames: rows,
      contactY: round(cushionContact),
      floorContactY: CUSHION_FLOOR_Y,
      floorContactNote: "Stage 4d: the floor fit uses y=1160 (centre of the cushion footprint on the floor), not the top contact y=1099. The per-frame contact.y values above remain the measured top contacts.",
      headSize: round(cushionHead),
      headSizes: rows.map((r) => r.headSize),
      spreadPct: round(((Math.max(...rows.map((r) => r.headSize)) - Math.min(...rows.map((r) => r.headSize))) / cushionHead) * 100),
    },
    door: { image: door.image, contactY: doorContact, headSize: doorHead, headBox: door.headBox },
    window: { image: window.image, contactY: window.contact?.y ?? null, headSize: window.headSize, headBox: window.headBox },
    armchair: armchair ? { image: armchair.image, headSize: armchair.headSize, contactY: armchair.contact?.y ?? null } : { headSize: null, note: "no canon" },
    fit: {
      slope: Number(slope.toFixed(5)),
      intercept: Number(intercept.toFixed(3)),
      cushionPoint: { y: CUSHION_FLOOR_Y, size: round(cushionHead) },
      doorPoint: { y: doorContact, size: doorHead },
      formula: `expected = ${slope.toFixed(5)} * contactY + ${intercept.toFixed(3)}`,
      note: "Stage 4d ruler fix: the cushion floor-depth point replaces the top contact 1099. Valid only for frontal sit/stand heads; other poses are checked by eye on same-scale sheets.",
    },
  };
  await writeFile(CANON_FILE, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  return payload;
}

async function loadCanon() {
  if (await exists(CANON_FILE)) return JSON.parse(await readFile(CANON_FILE, "utf8"));
  return buildCanon();
}

function expectedFor(canon, place, contactY) {
  if (place === "cushion") {
    if (!canon.cushion?.headSize) return { expected: null, note: "no canon" };
    return { expected: canon.cushion.headSize, note: "cushion canon (median)" };
  }
  if (place === "window" || place === "windowsill") {
    if (!canon.window?.headSize) return { expected: null, note: "no canon" };
    return { expected: canon.window.headSize, note: "window canon" };
  }
  if (place === "armchair") {
    if (!canon.armchair?.headSize) return { expected: null, note: "no canon" };
    return { expected: canon.armchair.headSize, note: "armchair canon" };
  }
  if (contactY == null) return { expected: null, note: "no contact y" };
  const { slope, intercept } = canon.fit;
  return { expected: slope * contactY + intercept, note: "floor-plane fit" };
}

async function exactFrame0(mp4, out) {
  if (await exists(out)) return out;
  await mkdir(path.dirname(out), { recursive: true });
  const res = spawnSync(FFMPEG, ["-y", "-hide_banner", "-loglevel", "error", "-i", abs(mp4), "-frames:v", "1", out], { encoding: "utf8" });
  if (res.status !== 0) throw new Error(`ffmpeg frame0 failed: ${res.stderr?.slice(0, 300)}`);
  return out;
}

async function smallFingerprint(file) {
  const { data } = await sharp(abs(file)).resize(90, 160, { fit: "fill" }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return data;
}

async function listAnchorImages() {
  const dirs = ["anchors", "anchors3", "anchors3b", "anchors3c", "anchors3d", "anchors3e", "anchors3f"];
  const out = [];
  for (const dir of dirs) {
    const absDir = path.join(RUN, dir);
    if (!(await exists(absDir))) continue;
    for (const name of await readdir(absDir)) {
      if (!name.endsWith(".png")) continue;
      if (/_(alpha|area_mask|dog_mask|soft_mask|shadow_alpha)\.png$/.test(name)) continue;
      out.push({ folder: dir, name, file: path.join(absDir, name) });
    }
  }
  return out;
}

/** Contact y from the anchor alpha when available, else from the anchor JSON. */
async function anchorContact(anchor) {
  const folder = path.dirname(anchor.file);
  const fileBase = anchor.name.replace(/\.png$/, "");
  const base = anchor.name.replace(/_anchor\.png$/, "");
  const alpha = path.join(folder, `${fileBase}_alpha.png`);
  if (await exists(alpha)) {
    const mask = await loadMask(alpha, 64);
    const c = contactFromMask(mask.mask, mask.width, mask.height);
    if (c) return { y: c.y, x: Math.round(c.x), source: rel(alpha) };
  }
  const normalized = (text) => String(text ?? "").replace(/\s+/g, "");
  const jsonFiles = (await exists(folder)) ? (await readdir(folder)).filter((n) => n.endsWith(".json")) : [];
  for (const name of jsonFiles) {
    let data;
    try { data = JSON.parse(await readFile(path.join(folder, name), "utf8")); } catch { continue; }
    if (data.contact && (normalized(data.id) === normalized(base) || path.basename(data.out ?? "", ".png") === `${base}_anchor`)) {
      return { y: data.contact.y, x: data.contact.x, source: rel(path.join(folder, name)) };
    }
  }
  const direct = path.join(folder, `${base}.json`);
  if (await exists(direct)) {
    const data = JSON.parse(await readFile(direct, "utf8"));
    if (data.contact) return { y: data.contact.y, x: data.contact.x, source: rel(direct) };
    const chosen = (data.candidates ?? []).find((c) => c.chosen) ?? data.candidates?.[0];
    if (chosen?.placed?.bottom != null) {
      return { y: chosen.placed.bottom, x: chosen.placed.cx ?? chosen.placed.px, source: `${rel(direct)} candidates[].placed` };
    }
  }
  if (anchor.folder === "anchors") {
    const key = base;
    for (const name of await readdir(path.join(RUN, "anchors3b"))) {
      if (!name.endsWith(".json")) continue;
      const data = JSON.parse(await readFile(path.join(RUN, "anchors3b", name), "utf8"));
      if (data.based_on && path.basename(data.based_on, ".png") === key && data.contact) {
        return { y: data.contact.y, x: data.contact.x, source: `out/loops-20/anchors3b/${name}` };
      }
    }
  }
  if (/^MK-S-64a/i.test(base)) return { y: 1005, x: 528, source: "stage3d/MK-S-64a_c1 alpha (door contact)" };
  return null;
}

async function resolveTakeAnchors(takes) {
  let map = {};
  if (await exists(MAP_FILE)) map = JSON.parse(await readFile(MAP_FILE, "utf8"));
  const anchors = await listAnchorImages();
  for (const take of takes) {
    if (take.anchor) {
      map[take.id] = { file: take.anchor, via: "index.anchor" };
      continue;
    }
    if (map[take.id]?.file && await exists(map[take.id].file)) continue;
    const fp = await smallFingerprint(take.frame);
    let best = null;
    for (const anchor of anchors) {
      const afp = await smallFingerprint(anchor.file);
      let sum = 0;
      for (let i = 0; i < fp.length; i += 1) sum += Math.abs(fp[i] - afp[i]);
      const mae = sum / fp.length;
      if (!best || mae < best.mae) best = { file: anchor.file, mae };
    }
    map[take.id] = { file: rel(best.file), mae: Number(best.mae.toFixed(2)), via: "frame0 similarity" };
    console.log(`anchor ${take.id} -> ${rel(best.file)} (mae ${best.mae.toFixed(2)})`);
  }
  await writeFile(MAP_FILE, `${JSON.stringify(map, null, 2)}\n`, "utf8");
  return map;
}

function placeForTake(id) {
  if (id.includes("MK-S-61") || id.includes("MK-S-60") || id.includes("MK-S-64")) return "floor";
  if (id.includes("MK-S-54")) return "window";
  return "cushion";
}

function defaultContact(place) {
  if (place === "cushion") return 1108;
  if (place === "floor") return 1143;
  return null;
}

async function measureFixed() {
  const canon = await loadCanon();
  const dir = path.join(RUN, "anchors4c");
  if (!(await exists(dir))) throw new Error("out/loops-20/anchors4c missing");
  const rows = [];
  for (const name of (await readdir(dir)).filter((n) => n.endsWith("_anchor.png")).sort()) {
    const image = path.join(dir, name);
    const id = name.replace(/_anchor\.png$/, "");
    const alpha = path.join(dir, `${id}_anchor_alpha.png`);
    const place = id.includes("MK-S-61") ? "floor" : "cushion";
    const contact = (await exists(alpha)) ? contactFromMask((await loadMask(alpha, 64)).mask, W, H) : null;
    const measured = await measureImage({ key: `fixed4c_${id}`, image, place, mask: (await exists(alpha)) ? alpha : null });
    const { expected, note } = expectedFor(canon, place, contact?.y ?? null);
    const deviation = expected ? ((measured.headSize - expected) / expected) * 100 : null;
    rows.push({
      kind: "anchor", id, group: "anchors4c", place, image: rel(image), contactY: contact?.y ?? null,
      headBox: measured.headBox, headSize: measured.headSize, headWidth: measured.headWidth, headHeight: measured.headHeight,
      headDiagonal: measured.headDiagonal, headCenter: measured.headCenter, tagDiameter: measured.tagDiameter,
      expectedSize: round(expected), expectedNote: note, deviationPct: round(deviation),
    });
    console.log(`${id}: head ${measured.headSize} expected ${round(expected)} ${pct(deviation)} at y${contact?.y ?? "null"}`);
  }
  await writeFile(FIXED_FILE, `${JSON.stringify({ generated_at: now(), rows }, null, 2)}\n`, "utf8");
  return rows;
}

async function audit() {  const canon = await loadCanon();
  const index = JSON.parse(await readFile(path.join(RUN, "review", "index.json"), "utf8"));
  const takes = [];
  for (const clip of index.clips) {
    const frame = await exactFrame0(path.join(RUN, clip.file), path.join(FRAMES, `${clip.id}.png`));
    takes.push({ id: clip.id, frame });
  }
  const map = await resolveTakeAnchors(takes);
  const rows = [];
  for (const take of takes) {
    const anchor = map[take.id]?.file ? abs(map[take.id].file) : null;
    const contact = anchor ? await anchorContact({ file: anchor, name: path.basename(anchor), folder: path.relative(RUN, path.dirname(anchor)).split(path.sep)[0] }) : null;
    const place = placeForTake(take.id);
    const measured = await measureImage({ key: `take_${take.id}`, image: take.frame, place, mask: null });
    const contactY = contact?.y ?? defaultContact(place);
    const { expected, note } = expectedFor(canon, place, contactY);
    const deviation = expected ? ((measured.headSize - expected) / expected) * 100 : null;
    rows.push({
      kind: "take", id: take.id, group: "takes", place, image: rel(take.frame),
      anchor: map[take.id]?.file ?? null, contactY, contactSource: contact?.source ?? null,
      headBox: measured.headBox, headSize: measured.headSize, headWidth: measured.headWidth, headHeight: measured.headHeight,
      headDiagonal: measured.headDiagonal, headCenter: measured.headCenter, tagDiameter: measured.tagDiameter,
      expectedSize: round(expected), expectedNote: note, deviationPct: round(deviation),
    });
    console.log(`take ${take.id}: head ${measured.headSize} expected ${round(expected)} ${pct(deviation)} at y${contactY}`);
  }

  for (const folder of ["anchors3", "anchors3b", "anchors3d", "anchors3e", "anchors3f"]) {
    const dir = path.join(RUN, folder);
    if (!(await exists(dir))) continue;
    for (const name of (await readdir(dir)).filter((n) => n.endsWith("_anchor.png")).sort()) {
      const image = path.join(dir, name);
      const id = name.replace(/_anchor\.png$/, "");
      const contact = await anchorContact({ file: image, name, folder });
      const place = id.includes("MK-S-61") || id.includes("MK-S-60") || id.includes("MK-S-64") ? "floor" : "cushion";
      const contactY = contact?.y ?? defaultContact(place);
      const measured = await measureImage({ key: `${folder}_${id}`, image, place, mask: null });
      const { expected, note } = expectedFor(canon, place, contactY);
      const deviation = expected ? ((measured.headSize - expected) / expected) * 100 : null;
      rows.push({
        kind: "anchor", id, group: folder, place, image: rel(image),
        contactY, contactSource: contact?.source ?? null,
        headBox: measured.headBox, headSize: measured.headSize, headWidth: measured.headWidth, headHeight: measured.headHeight,
        headDiagonal: measured.headDiagonal, headCenter: measured.headCenter, tagDiameter: measured.tagDiameter,
        expectedSize: round(expected), expectedNote: note, deviationPct: round(deviation),
      });
      console.log(`${folder} ${id}: head ${measured.headSize} expected ${round(expected)} ${pct(deviation)} at y${contact?.y}`);
    }
  }

  const outOfTolerance = rows.filter((r) => r.deviationPct != null && Math.abs(r.deviationPct) > 10)
    .map((r) => ({ kind: r.kind, id: r.id, group: r.group, place: r.place, headSize: r.headSize, expectedSize: r.expectedSize, deviationPct: r.deviationPct }));
  const payload = {
    generated_at: now(),
    canon,
    note: "size = longer side of the Grounding DINO 'dog head' box; deviation vs the place canon (cushion median or floor-plane fit at the measured contact y)",
    rows,
    over10pct: outOfTolerance,
  };
  await writeFile(AUDIT_FILE, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  console.log(`\nrows ${rows.length}; |deviation| > 10%: ${outOfTolerance.length}`);
  for (const row of outOfTolerance) console.log(`  ${row.group} ${row.id} ${row.place} ${row.headSize} vs ${row.expectedSize} (${pct(row.deviationPct)})`);
  return payload;
}

async function single() {
  const image = arg("image");
  const key = arg("key") ?? path.basename(image ?? "image").replace(/\.png$/, "");
  if (!image) throw new Error("--image required");
  const canon = await loadCanon();
  const mask = arg("mask");
  const place = arg("place") ?? "cushion";
  const measured = await measureImage({ key, image, place, mask });
  let contact = measured.contact;
  if (!contact && mask) {
    const dog = await loadMask(mask, 64);
    const c = contactFromMask(dog.mask, dog.width, dog.height);
    contact = c ? { x: Math.round(c.x), y: c.y } : null;
  }
  const { expected, note } = expectedFor(canon, place, contact?.y ?? null);
  const deviation = expected ? ((measured.headSize - expected) / expected) * 100 : null;
  console.log(JSON.stringify({ ...measured, contact, expectedSize: round(expected), expectedNote: note, deviationPct: round(deviation) }, null, 2));
}

async function main() {
  await mkdir(HEADS, { recursive: true });
  await mkdir(FRAMES, { recursive: true });
  if (has("--canon")) { const canon = await buildCanon(); console.log(JSON.stringify(canon.fit, null, 2)); return; }
  if (has("--audit")) { await audit(); return; }
  if (has("--fixed")) { await measureFixed(); return; }
  if (has("--all")) { const canon = await buildCanon(); console.log(JSON.stringify(canon.fit, null, 2)); await audit(); return; }
  if (arg("image")) { await single(); return; }
  if (arg("contact")) {
    const file = arg("contact");
    const folder = path.relative(RUN, path.dirname(abs(file))).split(path.sep)[0];
    console.log(JSON.stringify(await anchorContact({ file: abs(file), name: path.basename(file), folder }), null, 2));
    return;
  }
  console.log("usage: --canon | --audit | --all | --image <png> [--place ...] [--mask <png>]");
}

main().catch((err) => { console.error(err.stack ?? String(err)); process.exit(1); });
