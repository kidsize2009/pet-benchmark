/**
 * b4 sleep_side redo: composite a newly generated dog onto an EMPTY room plate.
 *
 * Plates:
 *   day   = out/base-pack/b2/bookend/canon/empty.png (matches the b1 bookend canons)
 *   night = built from b1 night_sleeping + room_v2_night registered/gain-matched
 *
 * Frames: out/base-pack/b4/poses/{day,night}_sleep_side_p{1,2,3}.png
 * Review: out/base-pack/b4/review/{day,night}_sleep_side_plate_review.jpg
 *
 * No VLM. No commit. No clip prompts.
 */

import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import { access, appendFile, copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(root, ".env") });
const FAL_KEY = process.env.FAL_KEY ?? "";
const REPLICATE_TOKEN = process.env.REPLICATE_API_TOKEN ?? "";
if (!FAL_KEY) throw new Error("FAL_KEY missing in .env");
if (!REPLICATE_TOKEN) throw new Error("REPLICATE_API_TOKEN missing in .env");
fal.config({ credentials: FAL_KEY });

const W = 720, H = 1280;
const OUT = path.join(root, "out", "base-pack", "b4");
const POSES_DIR = path.join(OUT, "poses");
const PLATES_DIR = path.join(OUT, "plates");
const WORK = path.join(OUT, "work");
const PLATE_WORK = path.join(WORK, "plate");
const GEN_DIR = path.join(WORK, "generated");
const MASK_DIR = path.join(WORK, "masks");
const PROMPT_DIR = path.join(WORK, "prompts");
const REVIEW_DIR = path.join(OUT, "review");
const CROP_DIR = path.join(REVIEW_DIR, "crops");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(OUT, "plate_metrics.json");
const REPORT = path.join(OUT, "PLATE_REPORT.md");

const NANO_MODEL = "fal-ai/nano-banana/edit";
const NANO_EST = 0.039;
const BIREfNET_MODEL = "men1scus/birefnet";
const BIREfNET_VERSION = "f74986db0355b58403ed20963af156525e2891ea3c2d499bfbfb2a28cd87c5d7";
const BIREfNET_RATE = 0.0014;
const BIREfNET_EST = 0.01;
const REP_API = "https://api.replicate.com/v1";
const RUN_TAG = "plate-sleep";
const CAP_USD = 2.0;

// The visible round bed contact ellipse (from the b4 report / task).
const BED = { cx: 219, cy: 1107.5, rx: 189, ry: 84.5 };
// S18 scale range from out/room-v2/bases: sleeping 189x99, lying 196x173, standing 190x230.
// The stretched sleep-side dog is longer than the S18 sleeping base but shorter than standing.
const S18 = { hMin: 90, hMax: 150, wMin: 220, wMax: 420, targetW: 318, targetH: 112 };

const B1 = path.join(root, "out", "base-pack", "b1", "bookend", "canon");
const DAY_CANON = path.join(B1, "day_sleeping.png");
const NIGHT_CANON = path.join(B1, "night_sleeping.png");
const DAY_PLATE_SRC = path.join(root, "out", "base-pack", "b2", "bookend", "canon", "empty.png");
const ROOM_NIGHT = path.join(root, "out", "room-v2", "room_v2_night.png");
const DAY_PLATE = path.join(PLATES_DIR, "day_empty.png");
const NIGHT_PLATE = path.join(PLATES_DIR, "night_empty.png");
const NIGHT_DOG_SEG = path.join(MASK_DIR, "night_sleep_side_source_seg.png");
const REF = path.join(root, "inputs", "taksa2.jpeg");

const CHARACTER = [
  "a black-and-tan smooth dachshund, stylised 3D animated character",
  "short glossy near-black coat with warm tan markings: two tan eyebrow dots, tan muzzle, cheeks, chin and throat, a tan chest patch, tan socks up to mid-foreleg and mid-hind-leg, black tail",
  "long rounded floppy ears, large round brown eyes, large rounded black nose",
  "a black leather collar with evenly spaced silver spikes and a plain round silver metal tag",
  "the tag is smooth, reflective and completely blank: no text, letters, numbers or logo",
  "dachshund proportions: long body, very short legs, broad chest, head about one third of body length",
  "smooth stylised 3D render with fine fur texture, soft studio shading, no outline",
].join("; ");
const NO_EXTRA = "No scarf, no harness, no clothing, no hat, no bandana and no accessory other than the black spiked collar and the plain blank round silver tag.";
const COMMON = `Edit image 1. Image 1 is the room scene with the dog on the round dog cushion. Image 2 is the character reference for the dog: ${CHARACTER}.

Replace only the dog. There must be exactly ONE dog in the final image: remove the old dog completely and do not leave a second dog, a duplicate head, or leftover dog parts. Keep the exact same room, camera, framing, lighting, cushion, armchair, plaid, window, floor and background as image 1. Only the dog changes: the armchair, the plaid hanging above the cushion, and the cushion itself must stay exactly as they are in image 1. Do not repaint, move, crop, repeat or duplicate any part of the armchair, plaid, cushion or furniture, and do not draw any furniture, plaid or cushion inside the dog area or above the dog. The dog must match the character in image 2 and the existing dog in image 1: same black-and-tan markings, same spiked collar, same plain blank round tag. ${NO_EXTRA} The round tag must stay completely blank with no text, letters, numbers or logo.

Keep the same dog size as the existing dog in image 1 and the same place on the cushion. All four paws must be on the cushion, and the dog lies on top of the cushion, not floating above it. The whole dog, including ears and tail, must be inside the frame and not cropped. The area above the cushion must stay exactly the original background. Do not change the cushion, armchair, plaid, window, lamp or room. Natural soft contact shadow on the cushion. Match the existing rendered style.

The dog is NOT looking at the viewer or camera. There is no eye contact. The muzzle points toward the LEFT edge of the image, toward the window on the left.`;

const SLEEP_POSE = `Pose: replace the curled sleeping dog in image 1 with the same dog sleeping on his side, NOT curled up. His body is long and straight, lying flat on his side directly on top of the cushion. All four legs are stretched out straight and relaxed along the cushion, and the tail is extended. Do not curl the body or tuck the legs. All four paws stay on the cushion. Eyes fully closed. His head is resting on the cushion, muzzle toward the LEFT edge of the image. He is NOT looking at the camera. Do not draw any armchair, plaid, cushion or furniture around or above the dog; that background is already in image 1 and must stay exactly as it is.`;
const VARIANTS = {
  day: [
    "Take 1. Calm, deeply sleeping pose exactly as described.",
    "Take 2. Natural variation: the legs are stretched a little more and the head is resting lower; keep the eyes fully closed and all paws on the cushion.",
    "Take 3. Natural variation: the head is turned slightly toward the cushion and one hind leg is a little more relaxed; keep the eyes fully closed and the whole body on the cushion.",
  ],
  night: [
    "Take 1. Calm, deeply sleeping pose exactly as described, in the night room with the warm floor lamp.",
    "Take 2. Natural variation: the legs are stretched a little more and the head is resting lower; keep the eyes fully closed, all paws on the cushion, and keep the night room unchanged.",
    "Take 3. Natural variation: the head is turned slightly toward the cushion and one hind leg is a little more relaxed; keep the eyes fully closed, the whole body on the cushion, and keep the warm night lighting unchanged.",
  ],
};

const args = new Set(process.argv.slice(2));
const force = args.has("--force");
const platesOnly = args.has("--plates-only");
const checkPicksOnly = args.has("--check-picks");
const reportOnly = args.has("--report-only");
const onlyDay = args.has("--only-day");
const onlyNight = args.has("--only-night");
const varArg = process.argv.find((a) => a.startsWith("--var="));
const onlyVars = varArg ? varArg.slice("--var=".length).split(",").map((v) => Number(v.trim())).filter((n) => Number.isFinite(n)) : null;

const now = () => new Date().toISOString();
const money = (n) => Number(n.toFixed(4)).toFixed(4);
const clamp = (v, lo = 0, hi = 255) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smoothstep = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const lum = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;
const blueLike = (r, g, b) => b > r + 18 && b > g + 8;
const dogTan = (r, g, b) => { const l = lum(r, g, b), rg = r - g, gb = g - b, rb = r - b; return rg >= 12 && rg <= 48 && gb >= 5 && gb <= 38 && rb >= 25 && rb <= 85 && l < 180; };
const dogLike = (r, g, b) => !blueLike(r, g, b) && (lum(r, g, b) < 70 || dogTan(r, g, b));

async function ensureDir(d) { await mkdir(d, { recursive: true }); }
async function exists(p) { try { await access(p); return true; } catch { return false; } }
function log(...a) { console.log(now(), ...a); }

function csvCell(v) { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
let spent = 0;
async function loadSpent() {
  if (!(await exists(COSTS))) return;
  const lines = (await readFile(COSTS, "utf8")).trim().split(/\r?\n/).slice(1);
  for (const line of lines) {
    if (!line.includes(`run=${RUN_TAG}`)) continue;
    const p = line.split(",");
    spent += p[5] ? Number(p[5]) : Number(p[4]) || 0;
  }
}
function before(label, est) {
  const projected = spent + est;
  if (projected > CAP_USD + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(CAP_USD)}`);
  spent = projected;
}
function settle(est, actual) { spent = spent - est + (actual ?? est); }
async function recordCost(row) {
  await ensureDir(OUT);
  if (!(await exists(COSTS))) await writeFile(COSTS, "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n", "utf8");
  const full = { timestamp: now(), ...row };
  full.note = [row.note, `run=${RUN_TAG}`].filter(Boolean).join("; ");
  await appendFile(COSTS, Object.values(full).map(csvCell).join(",") + "\n", "utf8");
  log(`[cost] ${row.label} est=$${money(row.estimate_usd)} actual=${row.actual_usd == null ? "n/a" : "$" + money(row.actual_usd)} ${row.status}`);
}

async function download(url, dest) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status}`);
  await ensureDir(path.dirname(dest));
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
}
async function uploadToFal(file, mime = "image/png") {
  const buf = await readFile(file);
  return fal.storage.upload(new Blob([buf], { type: mime }));
}
async function loadRgb(file) { const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true }); return { data, w: info.width, h: info.height, channels: 3 }; }
async function loadRgba(file) { const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true }); return { data, w: info.width, h: info.height, channels: 4 }; }
async function saveRgb(data, w, h, file) { await ensureDir(path.dirname(file)); await sharp(data, { raw: { width: w, height: h, channels: 3 } }).png().toFile(file); }
async function saveMask(mask, w, h, file) { await ensureDir(path.dirname(file)); await sharp(mask, { raw: { width: w, height: h, channels: 1 } }).png().toFile(file); }

async function nanoEdit(label, prompt, imageUrls, outFile) {
  before(label, NANO_EST);
  const entry = { label, provider: "fal", model: NANO_MODEL, estimate_usd: NANO_EST, actual_usd: null, job_id: "", status: "planned", output: outFile, note: "" };
  try {
    const res = await fal.subscribe(NANO_MODEL, { input: { prompt, image_urls: imageUrls, aspect_ratio: "9:16", output_format: "png", num_images: 1 }, logs: false });
    const url = res.data?.images?.[0]?.url;
    if (!url) throw new Error("nano returned no image");
    await download(url, outFile);
    entry.job_id = res.requestId ?? "";
    entry.status = "ok";
    entry.note = `prompt_chars=${prompt.length}`;
    await recordCost(entry);
    log(`[nano] ${label} -> ${outFile}`);
    return outFile;
  } catch (e) {
    settle(NANO_EST, 0);
    entry.status = "failed";
    entry.note = e instanceof Error ? e.message.slice(0, 300) : String(e);
    await recordCost(entry);
    throw e;
  }
}

function repHeaders() { return { Authorization: `Bearer ${REPLICATE_TOKEN}`, "Content-Type": "application/json" }; }
function repOutputUrl(p) { const o = p.output; if (typeof o === "string" && o) return o; if (Array.isArray(o)) { const s = o.find((x) => typeof x === "string"); if (s) return s; } throw new Error("replicate returned no output URL"); }
function repCost(p) { const m = p.metrics; for (const c of [p.cost, p.billing, p.billing_cost, m?.cost]) { if (typeof c === "number" && Number.isFinite(c)) return c; if (typeof c === "string") { const n = Number(c.replace(/[^0-9.]/g, "")); if (Number.isFinite(n) && n > 0) return n; } } return null; }
async function repCreate(modelOrVersion, input) {
  const url = modelOrVersion.model ? `${REP_API}/models/${modelOrVersion.model}/predictions` : `${REP_API}/predictions`;
  const body = modelOrVersion.version ? { version: modelOrVersion.version, input } : { input };
  for (let waits = 0; ; waits++) {
    const res = await fetch(url, { method: "POST", headers: repHeaders(), body: JSON.stringify(body) });
    if (res.status === 429 && waits < 8) { await new Promise((r) => setTimeout(r, 25000)); continue; }
    const txt = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${txt.slice(0, 400)}`);
    const j = JSON.parse(txt);
    if (!j.id) throw new Error("replicate create returned no id");
    return j.id;
  }
}
async function repWait(id, timeoutMs = 20 * 60 * 1000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 2500));
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, { headers: { Authorization: `Bearer ${REPLICATE_TOKEN}` } });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const p = await res.json();
    const st = String(p.status ?? "").toLowerCase();
    if (st === "succeeded") return p;
    if (st === "failed" || st === "canceled") throw new Error(`replicate ${st}: ${String(p.error ?? "")}`);
  }
  throw new Error("replicate prediction timed out");
}
async function segment(label, inputFile, outFile) {
  if (!force && await exists(outFile)) { log(`[seg] skip ${outFile}`); return outFile; }
  before(label, BIREfNET_EST);
  const entry = { label, provider: "replicate", model: BIREfNET_MODEL, estimate_usd: BIREfNET_EST, actual_usd: null, job_id: "", status: "planned", output: outFile, note: "" };
  try {
    const url = await uploadToFal(inputFile);
    const id = await repCreate({ version: BIREfNET_VERSION }, { image: url });
    entry.job_id = id;
    const p = await repWait(id);
    const predict = Number(p.metrics?.predict_time ?? 0);
    const actual = repCost(p) ?? Number((predict * BIREfNET_RATE).toFixed(6));
    settle(BIREfNET_EST, actual);
    entry.actual_usd = actual;
    entry.status = "ok";
    entry.note = `predict_time=${predict.toFixed(2)}s`;
    await download(repOutputUrl(p), outFile);
    await recordCost(entry);
    log(`[seg] ${label} -> ${outFile}`);
    return outFile;
  } catch (e) {
    settle(BIREfNET_EST, 0);
    entry.status = "failed";
    entry.note = e instanceof Error ? e.message.slice(0, 300) : String(e);
    await recordCost(entry);
    throw e;
  }
}

function dilate(mask, r) {
  const tmp = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) { const row = y * W; for (let x = 0; x < W; x++) { let hit = 0; for (let dx = -r; dx <= r; dx++) { const xx = x + dx; if (xx >= 0 && xx < W && mask[row + xx]) { hit = 1; break; } } tmp[row + x] = hit; } }
  const out = new Uint8Array(W * H);
  for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) { let hit = 0; for (let dy = -r; dy <= r; dy++) { const yy = y + dy; if (yy >= 0 && yy < H && tmp[yy * W + x]) { hit = 1; break; } } out[y * W + x] = hit; }
  return out;
}
function erode(mask, r) { const inv = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) inv[p] = mask[p] ? 0 : 1; const d = dilate(inv, r); const out = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) out[p] = d[p] ? 0 : 1; return out; }
function chamfer(region) {
  const INF = 1e9, D2 = Math.SQRT2; const d = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) d[p] = region[p] ? INF : 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = y * W + x; if (!region[p]) continue; let v = d[p]; if (x > 0) v = Math.min(v, d[p - 1] + 1); if (y > 0) v = Math.min(v, d[p - W] + 1); if (x > 0 && y > 0) v = Math.min(v, d[p - W - 1] + D2); if (x < W - 1 && y > 0) v = Math.min(v, d[p - W + 1] + D2); d[p] = v; }
  for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) { const p = y * W + x; if (!region[p]) continue; let v = d[p]; if (x < W - 1) v = Math.min(v, d[p + 1] + 1); if (y < H - 1) v = Math.min(v, d[p + W] + 1); if (x < W - 1 && y < H - 1) v = Math.min(v, d[p + W + 1] + D2); if (x > 0 && y < H - 1) v = Math.min(v, d[p + W - 1] + D2); d[p] = v; }
  return d;
}
function labelComponents(mask) {
  const ids = new Int32Array(W * H).fill(-1); const comps = [];
  for (let p = 0; p < W * H; p++) {
    if (!mask[p] || ids[p] !== -1) continue;
    const id = comps.length, st = [p]; ids[p] = id;
    let n = 0, minx = W, miny = H, maxx = -1, maxy = -1, sx = 0, sy = 0;
    while (st.length) {
      const q = st.pop(), x = q % W, y = (q / W) | 0; n++; sx += x; sy += y;
      if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue; const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const r = ny * W + nx; if (mask[r] && ids[r] === -1) { ids[r] = id; st.push(r); }
      }
    }
    comps.push({ id, n, minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, cx: sx / n, cy: sy / n });
  }
  return { ids, comps };
}
function fillHoles(mask) {
  const inv = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) inv[p] = mask[p] ? 0 : 1;
  const reach = new Uint8Array(W * H); const st = [];
  for (let x = 0; x < W; x++) for (const y of [0, H - 1]) { const p = y * W + x; if (inv[p] && !reach[p]) { reach[p] = 1; st.push(p); } }
  for (let y = 0; y < H; y++) for (const x of [0, W - 1]) { const p = y * W + x; if (inv[p] && !reach[p]) { reach[p] = 1; st.push(p); } }
  while (st.length) { const q = st.pop(), x = q % W, y = (q / W) | 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { if (!dx && !dy) continue; const nx = x + dx, ny = y + dy; if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue; const r = ny * W + nx; if (inv[r] && !reach[r]) { reach[r] = 1; st.push(r); } } }
  const out = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) out[p] = mask[p] || (inv[p] && !reach[p]) ? 1 : 0;
  return out;
}
const inBed = (x, y, k = 1) => { const dx = (x - BED.cx) / (BED.rx * k), dy = (y - BED.cy) / (BED.ry * k); return dx * dx + dy * dy <= 1; };

function bboxOf(mask) { let minx = W, miny = H, maxx = -1, maxy = -1, n = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[y * W + x]) { n++; if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y; } return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, area: n }; }

/* ---------------- similarity fit for the night plate ---------------- */
function blurGray(img, sigma = 1.8) {
  const r = Math.ceil(sigma * 3); const k = []; let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const g = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) { const o = p * 3; g[p] = lum(img.data[o], img.data[o + 1], img.data[o + 2]); }
  const tmp = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let i = -r; i <= r; i++) { const xx = Math.min(W - 1, Math.max(0, x + i)); v += g[y * W + xx] * k[i + r]; } tmp[y * W + x] = v; }
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let i = -r; i <= r; i++) { const yy = Math.min(H - 1, Math.max(0, y + i)); v += tmp[yy * W + x] * k[i + r]; } out[y * W + x] = v; }
  return out;
}
function gradMag(g) {
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const x0 = x > 0 ? x - 1 : x, x1 = x < W - 1 ? x + 1 : x, y0 = y > 0 ? y - 1 : y, y1 = y < H - 1 ? y + 1 : y;
    const gx = (g[y * W + x1] - g[y * W + x0]) / (x1 - x0), gy = (g[y1 * W + x] - g[y0 * W + x]) / (y1 - y0);
    out[y * W + x] = Math.hypot(gx, gy);
  }
  return out;
}
function sampleGray(g, fx, fy) { if (fx < 0 || fy < 0 || fx > W - 1.001 || fy > H - 1.001) return 0; const x = Math.floor(fx), y = Math.floor(fy), tx = fx - x, ty = fy - y; const a = g[y * W + x], b = g[y * W + x + 1], c = g[(y + 1) * W + x], d = g[(y + 1) * W + x + 1]; return a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + d * tx * ty; }
function nccScore(canonG, roomG, sel, scale, ox, oy) {
  const cx = W / 2, cy = H / 2; let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {
    const p = y * W + x; if (!sel[p]) continue;
    const fx = (x - cx - ox) / scale + cx, fy = (y - cy - oy) / scale + cy;
    if (fx < 1 || fy < 1 || fx > W - 2 || fy > H - 2) continue;
    const a = canonG[p], b = sampleGray(roomG, fx, fy);
    n++; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
  }
  if (n < 100) return -1;
  const ma = sa / n, mb = sb / n, va = saa / n - ma * ma, vb = sbb / n - mb * mb;
  if (va <= 0 || vb <= 0) return -1;
  return (sab / n - ma * mb) / Math.sqrt(va * vb);
}
function fitSimilarity(canonRgb, roomRgb, dogMask) {
  const canonG = gradMag(blurGray(canonRgb, 1.8)), roomG = gradMag(blurGray(roomRgb, 1.8));
  const excl = dilate(dogMask, 35);
  const sel = new Uint8Array(W * H);
  for (let y = 200; y < 1200; y++) for (let x = 20; x < 700; x++) if (!excl[y * W + x]) sel[y * W + x] = 1;
  let best = { score: -2, scale: 1, ox: 0, oy: 0 };
  for (const scale of [0.94, 0.96, 0.98, 1.0, 1.02, 1.04]) for (let ox = -24; ox <= 24; ox += 6) for (let oy = -24; oy <= 24; oy += 6) {
    const s = nccScore(canonG, roomG, sel, scale, ox, oy);
    if (s > best.score) best = { score: s, scale, ox, oy };
  }
  for (let it = 0; it < 3; it++) {
    const step = [1.5, 1, 0.5][it]; const b0 = { ...best };
    for (const scale of [b0.scale - step * 0.01, b0.scale, b0.scale + step * 0.01]) for (let ox = b0.ox - step * 2; ox <= b0.ox + step * 2; ox += step) for (let oy = b0.oy - step * 2; oy <= b0.oy + step * 2; oy += step) {
      const s = nccScore(canonG, roomG, sel, scale, ox, oy);
      if (s > best.score) best = { score: s, scale, ox, oy };
    }
  }
  return best;
}
function transformRgb(src, scale, ox, oy) {
  const cx = W / 2, cy = H / 2; const out = Buffer.alloc(W * H * 3);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const fx = (x - cx - ox) / scale + cx, fy = (y - cy - oy) / scale + cy; const o = (y * W + x) * 3;
    if (fx < 0 || fy < 0 || fx > W - 1.001 || fy > H - 1.001) { out[o] = src.data[o]; out[o + 1] = src.data[o + 1]; out[o + 2] = src.data[o + 2]; continue; }
    const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    for (let c = 0; c < 3; c++) { const a = src.data[(y0 * W + x0) * 3 + c], b = src.data[(y0 * W + x0 + 1) * 3 + c], d = src.data[((y0 + 1) * W + x0) * 3 + c], e = src.data[((y0 + 1) * W + x0 + 1) * 3 + c]; out[o + c] = clamp(a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + d * (1 - tx) * ty + e * tx * ty); }
  }
  return out;
}
function highPassRatio(buf, ringMask, surroundMask, rad = 12) {
  const g = new Float32Array(W * H); for (let p = 0; p < W * H; p++) { const o = p * 3; g[p] = lum(buf[o], buf[o + 1], buf[o + 2]); }
  const tmp = new Float32Array(W * H); const low = new Float32Array(W * H);
  for (let y = 0; y < H; y++) { let s = 0; for (let x = -rad; x <= rad; x++) s += g[y * W + Math.min(W - 1, Math.max(0, x))]; for (let x = 0; x < W; x++) { tmp[y * W + x] = s / (2 * rad + 1); s += g[y * W + Math.min(W - 1, x + rad + 1)] - g[y * W + Math.max(0, x - rad)]; } }
  for (let x = 0; x < W; x++) { let s = 0; for (let y = -rad; y <= rad; y++) s += tmp[Math.min(H - 1, Math.max(0, y)) * W + x]; for (let y = 0; y < H; y++) { low[y * W + x] = s / (2 * rad + 1); s += tmp[Math.min(H - 1, y + rad + 1) * W + x] - tmp[Math.max(0, y - rad) * W + x]; } }
  let rs = 0, rn = 0, ss = 0, sn = 0;
  for (let p = 0; p < W * H; p++) { const hp = Math.abs(g[p] - low[p]); if (ringMask[p]) { rs += hp; rn++; } else if (surroundMask[p]) { ss += hp; sn++; } }
  return { ring: rn ? rs / rn : 0, surround: sn ? ss / sn : 0, ratio: sn && ss ? (rs / rn) / (ss / sn) : 0 };
}

/* ---------------- plates ---------------- */
async function buildDayPlate() {
  await ensureDir(PLATES_DIR);
  await copyFile(DAY_PLATE_SRC, DAY_PLATE);
  const src = await loadRgb(DAY_PLATE_SRC);
  // sanity: compare to day canon outside a dog-zone proxy (the b4 day source mask)
  const dayCanon = await loadRgb(DAY_CANON);
  const dm = await loadRgba(path.join(MASK_DIR, "day_sleep_side_source_seg.png"));
  const dmask = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) dmask[p] = dm.data[p * 4 + 3] > 16 ? 1 : 0;
  const dz = dilate(dmask, 25);
  let s = 0, n = 0, mx = 0;
  for (let p = 0; p < W * H; p++) { if (dz[p]) continue; const o = p * 3; const d = (Math.abs(src.data[o] - dayCanon.data[o]) + Math.abs(src.data[o + 1] - dayCanon.data[o + 1]) + Math.abs(src.data[o + 2] - dayCanon.data[o + 2])) / 3; s += d; n++; if (d > mx) mx = d; }
  return { file: DAY_PLATE, size: [W, H], canonMeanDiffOutsideDogDil25: s / n, canonMaxDiffOutsideDogDil25: mx };
}

async function buildNightPlate() {
  await ensureDir(PLATES_DIR);
  await ensureDir(PLATE_WORK);
  const canon = await loadRgb(NIGHT_CANON);
  const room = await loadRgb(ROOM_NIGHT);
  const seg = await loadRgba(NIGHT_DOG_SEG);
  const dog = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) dog[p] = seg.data[p * 4 + 3] > 16 ? 1 : 0;
  const fit = fitSimilarity(canon, room, dog);
  const roomT = transformRgb(room, fit.scale, fit.ox, fit.oy);
  // BiRefNet on the whole night canon also captures the dark armchair above the bed.
  // Intersect it with the old-dog difference inside the bed to recover the dog silhouette.
  const diff = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) { const o = p * 3; diff[p] = (Math.abs(roomT[o] - canon.data[o]) + Math.abs(roomT[o + 1] - canon.data[o + 1]) + Math.abs(roomT[o + 2] - canon.data[o + 2])) / 3; }
  const bedDog = new Uint8Array(W * H);
  for (let y = 980; y < 1220; y++) for (let x = 20; x < 520; x++) {
    const p = y * W + x;
    if (inBed(x, y, 1.35) && diff[p] > 12) bedDog[p] = 1;
  }
  const bl = labelComponents(bedDog);
  let oldDogComp = null, oldDogScore = -1e9;
  for (const c of bl.comps) {
    if (c.n < 1500) continue;
    let inside = 0; for (let y = c.miny; y <= c.maxy; y++) for (let x = c.minx; x <= c.maxx; x++) if (bl.ids[y * W + x] === c.id && inBed(x, y, 1.0)) inside++;
    if (!inside) continue;
    const score = c.n + inside * 2 - Math.hypot(c.cx - BED.cx, c.cy - BED.cy) * 10;
    if (score > oldDogScore) { oldDogScore = score; oldDogComp = c; }
  }
  if (!oldDogComp) throw new Error("night plate: could not isolate the old dog on the bed");
  const oldDog = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) if (bl.ids[p] === oldDogComp.id) oldDog[p] = 1;
  const oldDogFilled = fillHoles(oldDog);
  const oldDogBox = bboxOf(oldDogFilled);
  const R0 = dilate(oldDogFilled, 25);
  // include the old dog's contact shadow: high difference inside the bed, connected to R0
  const shadow = new Uint8Array(W * H);
  for (let y = 980; y < 1220; y++) for (let x = 20; x < 520; x++) { const p = y * W + x; if (oldDogFilled[p]) continue; if (!inBed(x, y, 1.2)) continue; if (diff[p] > 10) shadow[p] = 1; }
  const sl = labelComponents(shadow); const R0d = dilate(R0, 4); const keep = new Uint8Array(W * H);
  for (const c of sl.comps) {
    if (!c.n) continue; let touch = false;
    for (let y = c.miny; y <= c.maxy && !touch; y++) for (let x = c.minx; x <= c.maxx; x++) if (sl.ids[y * W + x] === c.id && R0d[y * W + x]) { touch = true; break; }
    if (touch) for (let y = c.miny; y <= c.maxy; y++) for (let x = c.minx; x <= c.maxx; x++) if (sl.ids[y * W + x] === c.id) keep[y * W + x] = 1;
  }
  const Rraw = new Uint8Array(W * H); let rN = 0;
  for (let p = 0; p < W * H; p++) { Rraw[p] = R0[p] || keep[p] ? 1 : 0; if (Rraw[p]) rN++; }
  const R = dilate(Rraw, 2);
  // gain match on a 20 px ring outside R
  const R20 = dilate(R, 20); const ring = []; for (let p = 0; p < W * H; p++) if (R20[p] && !R[p]) ring.push(p);
  const gain = [1, 1, 1], off = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (const p of ring) { const o = p * 3; const a = canon.data[o + c], b = roomT[o + c]; n++; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b; }
    const ma = sa / n, mb = sb / n, va = saa / n - ma * ma, vb = sbb / n - mb * mb, cov = sab / n - ma * mb;
    gain[c] = vb > 1e-6 ? cov / vb : 1; if (!(gain[c] > 0.5 && gain[c] < 2)) gain[c] = 1; off[c] = ma - mb * gain[c];
  }
  // pre-feather fill-match residual on the outer ring
  let preS = 0, preN = 0, preMax = 0;
  for (const p of ring) { const o = p * 3; for (let c = 0; c < 3; c++) { const v = clamp(roomT[o + c] * gain[c] + off[c]); const d = Math.abs(v - canon.data[o + c]); preS += d; preN++; if (d > preMax) preMax = d; } }
  // inward feather: 12 px ramp inside R; outside R stays canon exactly
  const distIn = chamfer(R);
  const FEATHER = 20;
  const out = Buffer.from(canon.data);
  for (let p = 0; p < W * H; p++) {
    if (!R[p]) continue;
    const wgt = smoothstep(Math.min(1, distIn[p] / FEATHER));
    const o = p * 3;
    for (let c = 0; c < 3; c++) { const v = clamp(roomT[o + c] * gain[c] + off[c]); out[o + c] = clamp(Math.round(canon.data[o + c] * (1 - wgt) + v * wgt)); }
  }
  await saveRgb(out, W, H, NIGHT_PLATE);
  // seam band: 20 px outside R plus 6 px inside R
  const bandOut = dilate(R, 20), bandIn = erode(R, 6);
  const band = new Uint8Array(W * H); let bandN = 0;
  for (let p = 0; p < W * H; p++) { if ((bandOut[p] && !R[p]) || (R[p] && !bandIn[p])) { band[p] = 1; bandN++; } }
  let bs = 0, bn = 0, bmax = 0;
  for (let p = 0; p < W * H; p++) { if (!band[p]) continue; const o = p * 3; const d = (Math.abs(out[o] - canon.data[o]) + Math.abs(out[o + 1] - canon.data[o + 1]) + Math.abs(out[o + 2] - canon.data[o + 2])) / 3; bs += d; bn++; if (d > bmax) bmax = d; }
  const hpRing = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) hpRing[p] = R20[p] && !R[p] ? 1 : 0;
  const hpSur = new Uint8Array(W * H); const R40 = dilate(R, 40); for (let p = 0; p < W * H; p++) hpSur[p] = R40[p] && !R20[p] ? 1 : 0;
  const hp = highPassRatio(out, hpRing, hpSur, 12); const hp4 = highPassRatio(out, hpRing, hpSur, 4);
  // save the replaced-region mask for review/debug
  const rm = Buffer.alloc(W * H); for (let p = 0; p < W * H; p++) rm[p] = R[p] ? 255 : 0;
  await saveMask(rm, W, H, path.join(PLATE_WORK, "night_replaced_region.png"));
  return {
    file: NIGHT_PLATE, size: [W, H], fit, oldDogBox, replacedPixels: rN,
    gain, offset: off,
    ringPreFeatherMae: preS / preN, ringPreFeatherMax: preMax, ringPixels: ring.length,
    seamBandMae: bs / bn, seamBandMax: bmax, seamBandPixels: bn,
    highPass: hp, highPassR4: hp4, featherPx: FEATHER,
  };
}

function classifyDogLike(mask, img) {
  let n = 0, like = 0;
  for (let p = 0; p < W * H; p++) { if (!mask[p]) continue; n++; const o = p * 3; if (dogLike(img.data[o], img.data[o + 1], img.data[o + 2])) like++; }
  return { n, like, frac: n ? like / n : 0 };
}
async function plateNoDogGate(plateFile) {
  const segFile = path.join(PLATE_WORK, `${path.basename(plateFile, ".png")}_seg.png`);
  await segment(`BiRefNet plate ${path.basename(plateFile)}`, plateFile, segFile);
  const seg = await loadRgba(segFile); const plate = await loadRgb(plateFile);
  const mask = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) mask[p] = seg.data[p * 4 + 3] > 16 ? 1 : 0;
  const lab = labelComponents(mask);
  const dogs = [];
  for (const c of lab.comps) {
    if (c.n < 1500) continue;
    const aspect = c.width / c.height;
    if (aspect < 1.4 || c.width < 140 || c.width > 500 || c.height < 70 || c.height > 240) continue;
    let inBedPx = 0;
    for (let y = c.miny; y <= c.maxy; y++) for (let x = c.minx; x <= c.maxx; x++) if (lab.ids[y * W + x] === c.id && inBed(x, y, 1.2)) inBedPx++;
    if (inBedPx / c.n < 0.2) continue;
    const cm = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) if (lab.ids[p] === c.id) cm[p] = 1;
    const cl = classifyDogLike(cm, plate);
    if (cl.frac > 0.25) dogs.push({ ...c, likeFrac: cl.frac, inBedFrac: inBedPx / c.n, aspect });
  }
  return { file: plateFile, components: lab.comps.length, dogLikeComponents: dogs.length, dogs, pass: dogs.length === 0 };
}

async function cushionCrop3x(srcFile, outFile, box = { left: 40, top: 995, width: 360, height: 210 }) {
  const meta = await sharp(srcFile).metadata();
  const left = Math.max(0, box.left), top = Math.max(0, box.top);
  const width = Math.min(meta.width - left, box.width), height = Math.min(meta.height - top, box.height);
  await ensureDir(path.dirname(outFile));
  await sharp(srcFile).extract({ left, top, width, height }).resize(width * 3, height * 3, { kernel: "lanczos3" }).jpeg({ quality: 95 }).toFile(outFile);
}

/* ---------------- dog extraction + placement ---------------- */
async function extractDog(editRgb, segRgba, plateRgb) {
  const raw = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) raw[p] = segRgba.data[p * 4 + 3] > 16 ? 1 : 0;
  const diff = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) { const o = p * 3; diff[p] = (Math.abs(editRgb.data[o] - plateRgb.data[o]) + Math.abs(editRgb.data[o + 1] - plateRgb.data[o + 1]) + Math.abs(editRgb.data[o + 2] - plateRgb.data[o + 2])) / 3; }
  const cand = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x; if (!raw[p] || y < 980 || !inBed(x, y, 1.35)) continue;
    const o = p * 3, r = editRgb.data[o], g = editRgb.data[o + 1], b = editRgb.data[o + 2];
    if (blueLike(r, g, b)) continue;
    if (diff[p] > 12 || dogTan(r, g, b)) cand[p] = 1;
  }
  const cl = labelComponents(cand);
  let best = null, bestScore = -1e9;
  for (const c of cl.comps) {
    if (c.n < 1200) continue;
    let inside = 0; for (let y = c.miny; y <= c.maxy; y++) for (let x = c.minx; x <= c.maxx; x++) if (cl.ids[y * W + x] === c.id && inBed(x, y, 1.1)) inside++;
    if (!inside) continue;
    const score = c.n + inside * 2 - Math.hypot(c.cx - BED.cx, c.cy - BED.cy) * 10;
    if (score > bestScore) { bestScore = score; best = c; }
  }
  if (!best) return { error: "no dog seed component on the bed" };
  const body = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) if (cl.ids[p] === best.id) body[p] = 1;
  const growLimit = dilate(body, 15); const grown = new Uint8Array(W * H); const st = [];
  for (let p = 0; p < W * H; p++) if (body[p]) { grown[p] = 1; st.push(p); }
  while (st.length) {
    const q = st.pop(), x = q % W, y = (q / W) | 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue; const nx = x + dx, ny = y + dy; if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const r2 = ny * W + nx; if (grown[r2] || !raw[r2] || !growLimit[r2]) continue;
      const o = r2 * 3, rr = editRgb.data[o], gg = editRgb.data[o + 1], bb = editRgb.data[o + 2];
      if (blueLike(rr, gg, bb)) continue;
      const l = lum(rr, gg, bb);
      if (!(diff[r2] > 8 || dogTan(rr, gg, bb) || l < 70)) continue;
      if (l > 50) { const pd = (rr - plateRgb.data[o]) ** 2 + (gg - plateRgb.data[o + 1]) ** 2 + (bb - plateRgb.data[o + 2]) ** 2; if (pd < 18 * 18) continue; }
      grown[r2] = 1; st.push(r2);
    }
  }
  const filled = fillHoles(grown);
  const fl = labelComponents(filled); const comp = fl.comps.reduce((a, b) => (b.n > a.n ? b : a), fl.comps[0]);
  const mask = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) if (fl.ids[p] === comp.id) mask[p] = 1;
  const box = bboxOf(mask);
  const aspect = box.width / box.height;
  if (box.width < 140 || box.width > 560 || box.height < 70 || box.height > 240 || aspect < 1.4 || aspect > 4.8 || box.area < 8000) {
    return { error: `implausible dog ${box.width}x${box.height} aspect ${aspect.toFixed(2)} area ${box.area}`, box };
  }
  return { mask, box, aspect, seedN: best.n, comps: fl.comps.length };
}

function transformMask(mask, s, dx, dy) {
  // output mask in plate coords: dest = src*s + d
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const sx = Math.round((x - dx) / s), sy = Math.round((y - dy) / s); if (sx >= 0 && sx < W && sy >= 0 && sy < H && mask[sy * W + sx]) out[y * W + x] = 1; }
  return out;
}

function placeDog(dog, plateRgb) {
  const srcBox = dog.box;
  // uniform scale to S18 target, then cap width so the dog fits the bed
  let s = Math.min(1, S18.targetH / srcBox.height, S18.targetW / srcBox.width);
  // allow modest upscaling of small dogs
  if (s === 1 && srcBox.height < 100) s = Math.min(1.1, 100 / srcBox.height);
  let placed = null;
  for (let iter = 0; iter < 4; iter++) {
    const newW = Math.max(1, Math.round(srcBox.width * s)), newH = Math.max(1, Math.round(srcBox.height * s));
    const cx = BED.cx;
    // search the lowest bottom that keeps every mask pixel inside r <= 0.89
    let chosen = null;
    for (let bottom = 1168; bottom >= 1110; bottom--) {
      const left = Math.round(cx - newW / 2), top = bottom - newH + 1;
      let maxR = 0; let offFrame = false;
      for (let y = srcBox.miny; y <= srcBox.maxy && !offFrame; y++) for (let x = srcBox.minx; x <= srcBox.maxx; x++) {
        if (!dog.mask[y * W + x]) continue;
        const px = left + (x - srcBox.minx) * s, py = top + (y - srcBox.miny) * s;
        if (px < 1 || px > W - 2 || py < 1 || py > H - 2) { offFrame = true; break; }
        const r = Math.hypot((px - BED.cx) / BED.rx, (py - BED.cy) / BED.ry);
        if (r > maxR) maxR = r;
      }
      if (offFrame) continue;
      if (maxR <= 0.89) { chosen = { bottom, left, top, newW, newH, maxR }; break; }
    }
    if (chosen) { placed = { ...chosen, scale: s }; break; }
    s *= 0.95;
  }
  if (!placed) return { error: "could not place the dog inside the bed contact ellipse" };
  const newW = placed.newW, newH = placed.newH;
  const newBox = { minx: placed.left, miny: placed.top, maxx: placed.left + newW - 1, maxy: placed.top + newH - 1, width: newW, height: newH, area: Math.round(srcBox.area * placed.scale * placed.scale) };
  return { ...placed, newBox };
}

async function compositeFrame(plateRgb, editRgb, dog, placement, plateFile, outFile, maskOutFile, shadowStrength = 1.0) {
  const srcBox = dog.box;
  const s = placement.scale;
  const left = placement.left, top = placement.top, newW = placement.newW, newH = placement.newH;
  // crop dog RGB + mask, resize
  const pad = 2;
  const cropLeft = Math.max(0, srcBox.minx - pad), cropTop = Math.max(0, srcBox.miny - pad);
  const cropRight = Math.min(W, srcBox.maxx + pad + 1), cropBottom = Math.min(H, srcBox.maxy + pad + 1);
  const cw = cropRight - cropLeft, ch = cropBottom - cropTop;
  const rgb = Buffer.alloc(cw * ch * 4);
  const bm = Buffer.alloc(cw * ch);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const sx = cropLeft + x, sy = cropTop + y; const o = (sy * W + sx) * 3; const q = y * cw + x;
    rgb[q * 4] = editRgb.data[o]; rgb[q * 4 + 1] = editRgb.data[o + 1]; rgb[q * 4 + 2] = editRgb.data[o + 2]; rgb[q * 4 + 3] = 255;
    bm[q] = dog.mask[sy * W + sx] ? 255 : 0;
  }
  const rgbRes = await sharp(rgb, { raw: { width: cw, height: ch, channels: 4 } }).resize(newW, newH, { kernel: "lanczos3" }).raw().toBuffer({ resolveWithObject: true });
  const resizedRgb = rgbRes.data;
  const mRes = await sharp(bm, { raw: { width: cw, height: ch, channels: 1 } }).resize(newW, newH, { kernel: "lanczos3" }).raw().toBuffer({ resolveWithObject: true });
  const mch = mRes.info.channels;
  const dogMask = new Uint8Array(newW * newH); for (let p = 0; p < newW * newH; p++) dogMask[p] = mRes.data[p * mch] > 127 ? 1 : 0;
  // feather 2 px: smooth signed distance
  const fg = new Float32Array(newW * newH);
  // distance inside (2 px ramp) and 1 px outside (alpha)
  const insideD = new Float32Array(newW * newH);
  const INF = 1e9, D2 = Math.SQRT2;
  for (let p = 0; p < newW * newH; p++) insideD[p] = dogMask[p] ? INF : 0;
  const di = (w, h, arr) => {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const p = y * w + x; if (!arr[p]) continue; let v = arr[p]; if (x > 0) v = Math.min(v, arr[p - 1] + 1); if (y > 0) v = Math.min(v, arr[p - w] + 1); if (x > 0 && y > 0) v = Math.min(v, arr[p - w - 1] + D2); if (x < w - 1 && y > 0) v = Math.min(v, arr[p - w + 1] + D2); arr[p] = v; }
    for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) { const p = y * w + x; if (!arr[p]) continue; let v = arr[p]; if (x < w - 1) v = Math.min(v, arr[p + 1] + 1); if (y < h - 1) v = Math.min(v, arr[p + w] + 1); if (x < w - 1 && y < h - 1) v = Math.min(v, arr[p + w + 1] + D2); if (x > 0 && y < h - 1) v = Math.min(v, arr[p + w - 1] + D2); arr[p] = v; }
  };
  di(newW, newH, insideD);
  const outAlpha = new Float32Array(newW * newH);
  // erode by 1 px so the cutout does not carry background colour, then 2 px ramp
  for (let p = 0; p < newW * newH; p++) if (dogMask[p]) outAlpha[p] = smoothstep(Math.min(1, (insideD[p] - 1) / 2));
  // build full-size dog layer RGBA
  const layer = Buffer.alloc(W * H * 4);
  let cutoutArea = 0;
  for (let y = 0; y < newH; y++) for (let x = 0; x < newW; x++) {
    const a = outAlpha[y * newW + x]; if (a <= 0) continue;
    const dx = left + x, dy = top + y; if (dx < 0 || dx >= W || dy < 0 || dy >= H) continue;
    const so = (y * newW + x) * 4, o = (dy * W + dx) * 4;
    layer[o] = resizedRgb[so]; layer[o + 1] = resizedRgb[so + 1]; layer[o + 2] = resizedRgb[so + 2]; layer[o + 3] = Math.round(clamp01(a) * 255);
    if (a > 0.5) cutoutArea++;
  }
  // contact shadow from the edit, only inside the bed and within 15 px of the edit dog
  const plate = Buffer.from(plateRgb.data);
  const sh = await makeEditShadow(editRgb, dog.mask, srcBox, placement, s, left, top, newW, newH, plateRgb);
  if (sh) {
    for (let p = 0; p < W * H; p++) {
      const a = sh.alpha[p] * shadowStrength * sh.mask[p];
      if (a <= 0) continue;
      const o = p * 3;
      plate[o] = clamp(Math.round(plate[o] * (1 - a)));
      plate[o + 1] = clamp(Math.round(plate[o + 1] * (1 - a)));
      plate[o + 2] = clamp(Math.round(plate[o + 2] * (1 - a)));
    }
  }
  // composite
  const outBuf = await sharp(plate, { raw: { width: W, height: H, channels: 3 } })
    .composite([{ input: await sharp(layer, { raw: { width: W, height: H, channels: 4 } }).png().toBuffer(), left: 0, top: 0 }])
    .png().toBuffer();
  await writeFile(outFile, outBuf);
  const out = await sharp(outBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  // the dog mask in plate coordinates (binary, before feather) for gates
  const placedMask = new Uint8Array(W * H);
  for (let y = 0; y < newH; y++) for (let x = 0; x < newW; x++) { const dx = left + x, dy = top + y; if (dx >= 0 && dx < W && dy >= 0 && dy < H && dogMask[y * newW + x]) placedMask[dy * W + dx] = 1; }
  if (maskOutFile) await saveMask(Buffer.from(placedMask.map((v) => v * 255)), W, H, maskOutFile);
  // gate b: outside placed mask dilated 20, final == plate
  const m20 = dilate(placedMask, 20);
  let maxDiff = 0, sumDiff = 0, nDiff = 0;
  for (let p = 0; p < W * H; p++) { if (m20[p]) continue; const o = p * 3; const d = Math.abs(out.data[o] - plateRgb.data[o]) + Math.abs(out.data[o + 1] - plateRgb.data[o + 1]) + Math.abs(out.data[o + 2] - plateRgb.data[o + 2]); if (d > maxDiff) maxDiff = d; sumDiff += d; nDiff++; }
  return { outFile, out, placedMask, newBox: placement.newBox, cutoutArea, outside20Mean: sumDiff / nDiff / 3, outside20Max: maxDiff };
}

async function makeEditShadow(editRgb, editMask, srcBox, placement, s, left, top, newW, newH, plateRgb) {
  // shadow alpha in edit coordinates, inside the bed, within 15 px of the dog, outside the dog
  const near = dilate(editMask, 15);
  const ring15 = new Uint8Array(W * H);
  let bgSum = 0, bgN = 0;
  for (let p = 0; p < W * H; p++) {
    const x = p % W, y = (p / W) | 0;
    if (editMask[p] || !near[p] || !inBed(x, y, 1.2)) continue;
    ring15[p] = 1; const o = p * 3; bgSum += lum(editRgb.data[o], editRgb.data[o + 1], editRgb.data[o + 2]); bgN++;
  }
  if (!bgN) return null;
  const bg = bgSum / bgN;
  const alphaEdit = new Float32Array(W * H);
  let any = false;
  for (let p = 0; p < W * H; p++) {
    if (!ring15[p]) continue;
    const o = p * 3; const l = lum(editRgb.data[o], editRgb.data[o + 1], editRgb.data[o + 2]);
    const a = clamp01((bg - l) / Math.max(20, bg)) * 0.75;
    if (a > 0.01) { alphaEdit[p] = a; any = true; }
  }
  if (!any) return null;
  // map the shadow to plate coords: dest = src*s + d, so invert
  const alpha = new Float32Array(W * H); const mask = new Uint8Array(W * H);
  const placedMask = new Uint8Array(W * H);
  for (let y = 0; y < newH; y++) for (let x = 0; x < newW; x++) { const dx = left + x, dy = top + y; if (dx >= 0 && dx < W && dy >= 0 && dy < H) placedMask[dy * W + dx] = 1; }
  const nearPlaced = dilate(placedMask, 15);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x; if (!nearPlaced[p] || !inBed(x, y, 1.05)) continue;
    const sx = Math.round((x - left) / s) + srcBox.minx, sy = Math.round((y - top) / s) + srcBox.miny;
    if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
    const a = alphaEdit[sy * W + sx]; if (a > 0.01) { alpha[p] = a; mask[p] = 1; }
  }
  return { alpha, mask };
}

/* ---------------- gates ---------------- */
function gateContact(placedMask, newBox) {
  // body = all mask pixels except the extreme 8% width on the tail side (right)
  const tailStart = newBox.minx + Math.round(newBox.width * 0.92);
  let bodyMax = 0, allMax = 0, rug = 0, tailOver = 0, bodyN = 0, tailN = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (!placedMask[y * W + x]) continue;
    const r = Math.hypot((x - BED.cx) / BED.rx, (y - BED.cy) / BED.ry);
    if (r > allMax) allMax = r;
    if (y > BED.cy + BED.ry) rug++;
    if (x >= tailStart) { tailN++; if (r > 0.9) tailOver++; }
    else { bodyN++; if (r > bodyMax) bodyMax = r; }
  }
  return { bodyMaxR: bodyMax, allMaxR: allMax, rugPixels: rug, tailPixels: tailN, tailOverPixels: tailOver, bodyPixels: bodyN, pass: bodyMax <= 0.9 && rug === 0 };
}
async function gateOneDog(finalFile, cutoutBox, plateSeg, finalTag) {
  const segFile = path.join(PLATE_WORK, `${finalTag}_seg.png`);
  await segment(`BiRefNet final ${finalTag}`, finalFile, segFile);
  const seg = await loadRgba(segFile); const fin = await loadRgb(finalFile);
  const mask = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) mask[p] = seg.data[p * 4 + 3] > 16 ? 1 : 0;
  const lab = labelComponents(mask);
  const overlaps = [];
  for (const c of lab.comps) {
    if (c.n < 1200) continue;
    // bbox intersection with the cutout box
    const ix = Math.max(0, Math.min(c.maxx, cutoutBox.maxx) - Math.max(c.minx, cutoutBox.minx) + 1);
    const iy = Math.max(0, Math.min(c.maxy, cutoutBox.maxy) - Math.max(c.miny, cutoutBox.miny) + 1);
    const inter = ix * iy; if (!inter) continue;
    const cm = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) if (lab.ids[p] === c.id) cm[p] = 1;
    const cl = classifyDogLike(cm, fin);
    overlaps.push({ ...c, likeFrac: cl.frac, inter });
  }
  overlaps.sort((a, b) => b.inter - a.inter);
  const dog = overlaps[0] ?? null;
  const dogLike = overlaps.filter((c) => c.likeFrac > 0.2);
  let bboxDelta = null;
  if (dog) bboxDelta = { minx: dog.minx - cutoutBox.minx, miny: dog.miny - cutoutBox.miny, maxx: dog.maxx - cutoutBox.maxx, maxy: dog.maxy - cutoutBox.maxy };
  const pass = !!dog && dogLike.length === 1 && bboxDelta && Math.max(...Object.values(bboxDelta).map(Math.abs)) <= 4;
  return { finalFile, segFile, components: lab.comps.length, dogLikeComponents: dogLike.length, overlaps: overlaps.slice(0, 3), dog, bboxDelta, pass };
}

// Pixel one-dog gate: the only changed object vs the plate must be the composited dog.
// BiRefNet on this scene locks onto the static armchair/bed, so the dog component is
// measured as the single connected difference region in the bed (final vs plate), and
// its core bbox is compared to the cutout bbox. This is still a pixel gate, no VLM.
async function gateOneDogDiff(finalFile, plateRgb, cutoutMask, cutoutBox, tag) {
  const fin = await loadRgb(finalFile);
  const diff = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) { const o = p * 3; diff[p] = (Math.abs(fin.data[o] - plateRgb.data[o]) + Math.abs(fin.data[o + 1] - plateRgb.data[o + 1]) + Math.abs(fin.data[o + 2] - plateRgb.data[o + 2])) / 3; }
  const bed = new Uint8Array(W * H); const above = new Uint8Array(W * H);
  for (let y = 700; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (diff[p] <= 12) continue;
    if (y >= 980 && inBed(x, y, 1.3)) bed[p] = 1;
    else if (y >= 700 && y < 1010 && x < 580) above[p] = 1;
  }
  const filled = fillHoles(bed);
  const lab = labelComponents(filled);
  const comps = lab.comps.filter((c) => c.n > 1500);
  const cutD = dilate(cutoutMask, 4);
  // core of the changed region inside the known cutout (excludes the soft contact shadow)
  const core = new Uint8Array(W * H); let coreN = 0;
  for (let p = 0; p < W * H; p++) if (bed[p] && cutD[p]) { core[p] = 1; coreN++; }
  const coreBox = coreN ? bboxOf(core) : null;
  let bboxDelta = null;
  if (coreBox) bboxDelta = { minx: coreBox.minx - cutoutBox.minx, miny: coreBox.miny - cutoutBox.miny, maxx: coreBox.maxx - cutoutBox.maxx, maxy: coreBox.maxy - cutoutBox.maxy };
  const aboveFilled = fillHoles(above);
  const aboveComps = labelComponents(aboveFilled).comps.filter((c) => c.n > 500).length;
  const pass = comps.length === 1 && bboxDelta && Math.max(...Object.values(bboxDelta).map(Math.abs)) <= 4 && aboveComps === 0;
  return { finalFile, tag, components: comps.length, comps: comps.map((c) => ({ n: c.n, minx: c.minx, miny: c.miny, maxx: c.maxx, maxy: c.maxy })), coreBox, bboxDelta, aboveComponents: aboveComps, pass };
}

/* ---------------- frames ---------------- */
function buildPrompt(phase, variant) {
  const v = VARIANTS[phase][variant - 1];
  const night = phase === "night" ? "\n\nThe room is the warm night room from image 1; keep the night lighting and the warm floor lamp exactly as in image 1." : "";
  return `${COMMON}\n\n${SLEEP_POSE}${night}\n\n${v}`;
}

async function produceVariant(phase, variant, plateRgb, plateFile, refUrl, sourceUrl, sourceFile) {
  const outFile = path.join(POSES_DIR, `${phase}_sleep_side_p${variant}.png`);
  if (!force && await exists(outFile)) { log(`[skip] ${outFile}`); return null; }
  const prompt = buildPrompt(phase, variant);
  const promptFile = path.join(PROMPT_DIR, `${phase}_sleep_side_p${variant}.txt`);
  await ensureDir(PROMPT_DIR);
  await writeFile(promptFile, prompt, "utf8");
  const attemptLog = [];
  const existingFallbacks = phase === "day"
    ? [path.join(GEN_DIR, `day_sleep_side_v${variant}_r1_720.png`)]
    : [path.join(GEN_DIR, `night_sleep_side_v${variant}_r1_720.png`), path.join(GEN_DIR, `night_sleep_side_v${variant}_720.png`)];
  for (let attempt = 1; attempt <= 2; attempt++) {
    const suffix = `_p${variant}_r${attempt}`;
    const rawFile = path.join(GEN_DIR, `${phase}_sleep_side${suffix}_raw.png`);
    const genFile = path.join(GEN_DIR, `${phase}_sleep_side${suffix}_720.png`);
    const segFile = path.join(MASK_DIR, `${phase}_sleep_side${suffix}_gen_seg.png`);
    let sourceForAttempt = null;
    try {
      if (await exists(rawFile) && !force) { log(`[nano] skip ${rawFile}`); }
      else await nanoEdit(`nano ${phase}_sleep_side p${variant} r${attempt}`, prompt, [sourceUrl, refUrl], rawFile);
      const meta = await sharp(rawFile).metadata();
      await sharp(rawFile).resize(W, H, { fit: "cover", position: "centre" }).png().toFile(genFile);
      await segment(`BiRefNet ${phase}_sleep_side p${variant} r${attempt}`, genFile, segFile);
      const editRgb = await loadRgb(genFile); const seg = await loadRgba(segFile);
      const dog = await extractDog(editRgb, seg, plateRgb);
      if (dog.error) { attemptLog.push({ attempt, stage: "extract", error: dog.error, raw: rawFile }); log(`[reject] ${phase} p${variant} r${attempt}: ${dog.error}`); continue; }
      const placement = placeDog(dog, plateRgb);
      if (placement.error) { attemptLog.push({ attempt, stage: "place", error: placement.error, box: dog.box }); log(`[reject] ${phase} p${variant} r${attempt}: ${placement.error}`); continue; }
      const maskOut = path.join(MASK_DIR, `${phase}_sleep_side_p${variant}_dog_mask.png`);
      const tmpOut = path.join(GEN_DIR, `${phase}_sleep_side_p${variant}_r${attempt}_try.png`);
      const tmpMask = path.join(GEN_DIR, `${phase}_sleep_side_p${variant}_r${attempt}_try_mask.png`);
      const comp = await compositeFrame(plateRgb, editRgb, dog, placement, plateFile, tmpOut, tmpMask);
      const contact = gateContact(comp.placedMask, comp.newBox);
      const oneDog = await gateOneDogDiff(tmpOut, plateRgb, comp.placedMask, comp.newBox, `${phase}_p${variant}_a${attempt}`);
      const hPx = comp.newBox.height, wPx = comp.newBox.width;
      const scaleOk = hPx >= S18.hMin && hPx <= S18.hMax && wPx >= S18.wMin && wPx <= S18.wMax;
      const cleanRoom = comp.outside20Max === 0;
      const pass = oneDog.pass && cleanRoom && contact.pass && scaleOk;
      const rec = {
        phase, variant, attempt, outFile, rawFile, genFile, segFile, maskOut,
        editSource: path.relative(root, sourceFile), promptFile,
        sourceDogBox: dog.box, cutoutBox: comp.newBox, cutoutArea: comp.cutoutArea,
        dogHeightPx: hPx, dogWidthPx: wPx, dogHeightPct: hPx / H * 100, dogWidthPct: wPx / W * 100,
        s18: { hMin: S18.hMin, hMax: S18.hMax, wMin: S18.wMin, wMax: S18.wMax }, scaleOk,
        contact, cleanRoom, outside20Max: comp.outside20Max, outside20Mean: comp.outside20Mean,
        oneDog: { pass: oneDog.pass, components: oneDog.components, bboxDelta: oneDog.bboxDelta, coreBox: oneDog.coreBox, aboveComponents: oneDog.aboveComponents },
        pass, attemptLog: [...attemptLog],
      };
      if (pass) {
        await copyFile(tmpOut, outFile); await copyFile(tmpMask, maskOut);
        await writeMetricsRecord(rec);
        log(`[result] ${phase} p${variant} r${attempt} PASS h=${hPx} w=${wPx} bodyR=${contact.bodyMaxR.toFixed(2)} allR=${contact.allMaxR.toFixed(2)} outsideMax=${comp.outside20Max}`);
        return rec;
      }
      attemptLog.push({ attempt, stage: "gates", contact, oneDog: rec.oneDog, scaleOk, cleanRoom });
      log(`[reject] ${phase} p${variant} r${attempt}: gates oneDog=${oneDog.pass} clean=${cleanRoom} contact=${contact.pass} scale=${scaleOk}`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      attemptLog.push({ attempt, stage: "error", error: msg });
      log(`[error] ${phase} p${variant} r${attempt}: ${msg}`);
    }
  }
  // fallback: composite an existing edit for this slot (still onto the empty plate)
  for (const fb of existingFallbacks) {
    if (!(await exists(fb))) continue;
    try {
      const segFile = path.join(MASK_DIR, `${path.basename(fb, "_720.png")}_gen_seg.png`);
      if (!(await exists(segFile))) continue;
      const editRgb = await loadRgb(fb); const seg = await loadRgba(segFile);
      const dog = await extractDog(editRgb, seg, plateRgb);
      if (dog.error) continue;
      const placement = placeDog(dog, plateRgb); if (placement.error) continue;
      const maskOut = path.join(MASK_DIR, `${phase}_sleep_side_p${variant}_dog_mask.png`);
      const tmpOut = path.join(GEN_DIR, `${phase}_sleep_side_p${variant}_fallback_try.png`);
      const tmpMask = path.join(GEN_DIR, `${phase}_sleep_side_p${variant}_fallback_try_mask.png`);
      const comp = await compositeFrame(plateRgb, editRgb, dog, placement, plateFile, tmpOut, tmpMask);
      const contact = gateContact(comp.placedMask, comp.newBox);
      await plateNoDogGateCached(phase === "day" ? DAY_PLATE : NIGHT_PLATE);
      const oneDog = await gateOneDogDiff(tmpOut, plateRgb, comp.placedMask, comp.newBox, `${phase}_p${variant}_fallback`);
      const hPx = comp.newBox.height, wPx = comp.newBox.width;
      const scaleOk = hPx >= S18.hMin && hPx <= S18.hMax && wPx >= S18.wMin && wPx <= S18.wMax;
      const pass = oneDog.pass && comp.outside20Max === 0 && contact.pass && scaleOk;
      const rec = { phase, variant, attempt: "fallback", outFile, rawFile: fb, genFile: fb, segFile, maskOut, fallback: true, sourceDogBox: dog.box, cutoutBox: comp.newBox, dogHeightPx: hPx, dogWidthPx: wPx, dogHeightPct: hPx / H * 100, dogWidthPct: wPx / W * 100, s18: S18, scaleOk, contact, cleanRoom: comp.outside20Max === 0, outside20Max: comp.outside20Max, oneDog: { pass: oneDog.pass, components: oneDog.components, bboxDelta: oneDog.bboxDelta, coreBox: oneDog.coreBox, aboveComponents: oneDog.aboveComponents }, pass, attemptLog };
      await writeMetricsRecord(rec);
      log(`[fallback] ${phase} p${variant}: pass=${pass}`);
      if (pass) { await copyFile(tmpOut, outFile); await copyFile(tmpMask, maskOut); return rec; }
    } catch (e) { log(`[fallback] ${phase} p${variant} failed: ${e instanceof Error ? e.message : e}`); }
  }
  await writeMetricsRecord({ phase, variant, attempt: "failed", outFile, pass: false, attemptLog });
  return null;
}

let metricsCache = null;
async function loadMetrics() {
  if (metricsCache) return metricsCache;
  if (await exists(METRICS)) metricsCache = JSON.parse(await readFile(METRICS, "utf8"));
  else metricsCache = { generated: now(), plates: {}, frames: [], picks: [] };
  return metricsCache;
}
async function writeMetricsRecord(rec) {
  const m = await loadMetrics();
  m.generated = now();
  m.frames = (m.frames ?? []).filter((r) => !(r.phase === rec.phase && r.variant === rec.variant));
  m.frames.push(rec);
  await writeFile(METRICS, JSON.stringify(m, null, 2), "utf8");
}
async function savePlates(plates) {
  const m = await loadMetrics(); m.generated = now(); m.plates = plates;
  await writeFile(METRICS, JSON.stringify(m, null, 2), "utf8");
}
let plateSegCache = new Map();
async function plateNoDogGateCached(plateFile) {
  if (plateSegCache.has(plateFile)) return plateSegCache.get(plateFile);
  const g = await plateNoDogGate(plateFile);
  plateSegCache.set(plateFile, g);
  const m = await loadMetrics();
  m.plates = m.plates ?? {};
  m.plates[path.basename(plateFile, ".png") + "_gate"] = g;
  await writeFile(METRICS, JSON.stringify(m, null, 2), "utf8");
  return g;
}

/* ---------------- picks ---------------- */
const PICKS = [
  { key: "day_rest_v3", pose: "day_rest", variant: 3, phase: "day", file: path.join(POSES_DIR, "day_rest_v3.png") },
  { key: "day_window_v2", pose: "day_window", variant: 2, phase: "day", file: path.join(POSES_DIR, "day_window_v2.png") },
  { key: "night_rest_v3", pose: "night_rest", variant: 3, phase: "night", file: path.join(POSES_DIR, "night_rest_v3.png") },
];
async function checkPicks() {
  const metrics = await loadMetrics();
  const all = JSON.parse(await readFile(path.join(OUT, "metrics.json"), "utf8"));
  const results = [];
  for (const pick of PICKS) {
    if (!(await exists(pick.file))) { results.push({ ...pick, error: "missing frame" }); continue; }
    const ref = all.results.find((r) => r.pose === pick.pose && r.variant === pick.variant);
    const cutoutBox = ref?.newBox ?? null;
    const plateFile = pick.phase === "day" ? DAY_PLATE : NIGHT_PLATE;
    const gateA = await gateOneDog(pick.file, cutoutBox, null, `pick_${pick.key}`);
    // The composited dog mask (dog + its contact shadow + old-dog cleanup) is the dog mask
    // for the ghost check; the old-dog remnants are what must not remain outside it.
    const compMaskFile = path.join(MASK_DIR, `${pick.pose}_v${pick.variant}_composite_mask.png`);
    const cmImg = await sharp(compMaskFile).raw().toBuffer({ resolveWithObject: true });
    const cm = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) cm[p] = cmImg.data[p * cmImg.info.channels] > 128 ? 1 : 0;
    const gateADiff = await gateOneDogDiff(pick.file, await loadRgb(plateFile), cm, cutoutBox, `pick_${pick.key}_diff`);
    // ghost check: dog-like pixels outside the composited dog mask, where the plate is not dog-like
    const fin = await loadRgb(pick.file); const plate = await loadRgb(plateFile);
    const dmD = dilate(cm, 3);
    let ghost = 0, ghostBed = 0, tanGhost = 0, tanGhostBed = 0, diffMax = 0, n = 0;
    let minx = W, miny = H, maxx = -1, maxy = -1;
    const gm = new Uint8Array(W * H);
    for (let p = 0; p < W * H; p++) {
      if (dmD[p]) continue; const x = p % W, y = (p / W) | 0; const o = p * 3;
      const fr = fin.data[o], fg = fin.data[o + 1], fb = fin.data[o + 2];
      const pr = plate.data[o], pg = plate.data[o + 1], pb = plate.data[o + 2];
      const d = (Math.abs(fr - pr) + Math.abs(fg - pg) + Math.abs(fb - pb)) / 3;
      const finDog = dogLike(fr, fg, fb), plateDog = dogLike(pr, pg, pb);
      const finTan = dogTan(fr, fg, fb), plateTan = dogTan(pr, pg, pb);
      if (finDog && !plateDog && d > 12) {
        ghost++; gm[p] = 1; if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y;
        if (x < 560 && y > 900 && y < 1250) ghostBed++;
        if (d > diffMax) diffMax = d;
      }
      if (finTan && !plateTan && d > 12) { tanGhost++; if (x < 560 && y > 900 && y < 1250) tanGhostBed++; }
      n++;
    }
    const gl = labelComponents(gm);
    const largest = gl.comps.reduce((a, b) => (b.n > a.n ? b : a), { n: 0 });
    const ghostBox = largest.n ? { minx: largest.minx, miny: largest.miny, maxx: largest.maxx, maxy: largest.maxy, width: largest.width, height: largest.height } : null;
    const pass = gateA.pass && largest.n < 30 && ghostBed < 60;
    results.push({ ...pick, plate: plateFile, cutoutBox, gateA: { pass: gateA.pass, components: gateA.components, dogLikeComponents: gateA.dogLikeComponents, bboxDelta: gateA.bboxDelta, dogBbox: gateA.dog ? { minx: gateA.dog.minx, miny: gateA.dog.miny, maxx: gateA.dog.maxx, maxy: gateA.dog.maxy } : null }, gateADiff: { pass: gateADiff.pass, components: gateADiff.components, bboxDelta: gateADiff.bboxDelta, coreBox: gateADiff.coreBox, aboveComponents: gateADiff.aboveComponents }, ghost: { total: ghost, bed: ghostBed, tanTotal: tanGhost, tanBed: tanGhostBed, largestComponent: largest.n, largestBox: ghostBox, maxDiff: diffMax }, pass });
    log(`[pick] ${pick.key} gateA(birefnet)=${gateA.pass} gateADiff=${gateADiff.pass} ghost=${ghost} bed=${ghostBed} largest=${largest.n} pass=${pass}`);
  }
  metrics.picks = results; metrics.generated = now();
  await writeFile(METRICS, JSON.stringify(metrics, null, 2), "utf8");
  return results;
}

/* ---------------- review ---------------- */
async function makeTile(src, width, height) { return sharp(src).resize(width, height, { fit: "cover", position: "centre" }).png().toBuffer(); }
async function reviewSheet(phase, frames) {
  await ensureDir(REVIEW_DIR); await ensureDir(CROP_DIR);
  const plateFile = phase === "day" ? DAY_PLATE : NIGHT_PLATE;
  const tiles = [plateFile, ...frames.map((f) => f.outFile)];
  const labels = ["plate (empty room)", ...frames.map((f) => `p${f.variant}`)];
  // 3x crops
  const dogCrops = []; const aboveCrops = [];
  for (const f of tiles) {
    const base = path.basename(f, ".png");
    const dogCrop = path.join(CROP_DIR, `${phase}_${base}_dog_cushion_3x.jpg`);
    const aboveCrop = path.join(CROP_DIR, `${phase}_${base}_above_cushion_3x.jpg`);
    await cushionCrop3x(f, dogCrop);
    // above the cushion: y 760..1035, x 60..560
    await ensureDir(path.dirname(aboveCrop));
    await sharp(f).extract({ left: 60, top: 760, width: 500, height: 275 }).resize(1500, 825, { kernel: "lanczos3" }).jpeg({ quality: 95 }).toFile(aboveCrop);
    dogCrops.push(dogCrop); aboveCrops.push(aboveCrop);
  }
  const tileW = 270, tileH = 480, cropW = 270, cropH = 270, gap = 12, margin = 18, header = 100, labelH = 24;
  const width = margin * 2 + 4 * tileW + 3 * gap;
  const row1Y = header + margin;
  const row2Y = row1Y + tileH + labelH + 16;
  const row3Y = row2Y + cropH + labelH + 16;
  const height = row3Y + cropH + 36 + margin;
  const comps = [{ input: Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#f3f4f6"/></svg>`) }];
  for (let i = 0; i < tiles.length; i++) {
    const left = margin + i * (tileW + gap);
    comps.push({ input: await makeTile(tiles[i], tileW, tileH), left, top: row1Y });
    comps.push({ input: await makeTile(dogCrops[i], cropW, cropH), left, top: row2Y });
    comps.push({ input: await makeTile(aboveCrops[i], cropW, cropH), left, top: row3Y });
  }
  const overlay = [];
  overlay.push(`<text x="${margin}" y="40" font-family="Segoe UI, Arial, sans-serif" font-size="26" font-weight="700" fill="#17202a">sleep_side ${phase} — empty plate + 3 new dogs</text>`);
  overlay.push(`<text x="${margin}" y="66" font-family="Segoe UI, Arial, sans-serif" font-size="15" fill="#4a5560">Redo: the new dog is cut from the Nano Banana edit and composited onto the empty plate. Everything outside the dog mask is the plate.</text>`);
  overlay.push(`<text x="${margin}" y="86" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#6b7480">Row 1: plate + p1..p3. Row 2: 3x dog + cushion. Row 3: 3x area above the cushion (a second dog would show here).</text>`);
  for (let i = 0; i < tiles.length; i++) {
    const left = margin + i * (tileW + gap);
    overlay.push(`<text x="${left + 4}" y="${row1Y + tileH + 18}" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="600" fill="#17202a">${labels[i]}</text>`);
    overlay.push(`<text x="${left + 4}" y="${row2Y - 6}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#6b7480">dog + cushion (3x)</text>`);
    overlay.push(`<text x="${left + 4}" y="${row3Y - 6}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#6b7480">above cushion (3x)</text>`);
  }
  comps.push({ input: Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">${overlay.join("")}</svg>`), left: 0, top: 0 });
  const outFile = path.join(REVIEW_DIR, `${phase}_sleep_side_plate_review.jpg`);
  await sharp({ create: { width, height, channels: 3, background: { r: 243, g: 244, b: 246 } } }).composite(comps).jpeg({ quality: 91 }).toFile(outFile);
  return outFile;
}

/* ---------------- main ---------------- */
async function main() {
  await Promise.all([ensureDir(POSES_DIR), ensureDir(PLATES_DIR), ensureDir(WORK), ensureDir(PLATE_WORK), ensureDir(GEN_DIR), ensureDir(MASK_DIR), ensureDir(PROMPT_DIR), ensureDir(REVIEW_DIR), ensureDir(CROP_DIR)]);
  await loadSpent();
  log(`[budget] start spent=$${money(spent)} cap=$${money(CAP_USD)}`);
  if (reportOnly) { await writeReport(); return; }

  let plates = (await loadMetrics()).plates ?? {};
  if (!plates.day || force) { const d = await buildDayPlate(); plates.day = d; log(`[plate] day ${JSON.stringify(d)}`); }
  if (!plates.night || force) { const n = await buildNightPlate(); plates.night = n; log(`[plate] night fit=${JSON.stringify(n.fit)} ring_pre=${n.ringPreFeatherMae.toFixed(3)} seam=${n.seamBandMae.toFixed(3)} hp=${n.highPass.ratio.toFixed(3)}`); }
  await savePlates(plates);

  // 3x cushion crops for plate review
  await cushionCrop3x(DAY_PLATE, path.join(CROP_DIR, "day_plate_cushion_3x.jpg"));
  await cushionCrop3x(NIGHT_PLATE, path.join(CROP_DIR, "night_plate_cushion_3x.jpg"));

  if (platesOnly) {
    const dayGate = await plateNoDogGateCached(DAY_PLATE);
    const nightGate = await plateNoDogGateCached(NIGHT_PLATE);
    plates.dayGate = dayGate; plates.nightGate = nightGate;
    await savePlates(plates);
    log(`[plate gates] day dogLike=${dayGate.dogLikeComponents} night dogLike=${nightGate.dogLikeComponents}`);
    await writeReport();
    return;
  }

  if (checkPicksOnly) { await checkPicks(); await writeReport(); return; }

  const refUrl = await uploadToFal(REF, "image/jpeg");
  const phases = onlyDay ? ["day"] : onlyNight ? ["night"] : ["day", "night"];
  for (const phase of phases) {
    const plateFile = phase === "day" ? DAY_PLATE : NIGHT_PLATE;
    const plateRgb = await loadRgb(plateFile);
    const sourceFile = phase === "day" ? DAY_CANON : NIGHT_CANON;
    const sourceUrl = await uploadToFal(sourceFile);
    // ensure the plate dog gate is run (needed for the final one-dog gate)
    await plateNoDogGateCached(plateFile);
    for (let v = 1; v <= 3; v++) { if (onlyVars && !onlyVars.includes(v)) continue; await produceVariant(phase, v, plateRgb, plateFile, refUrl, sourceUrl, sourceFile); }
  }

  if (checkPicksOnly) { await checkPicks(); return; }

  // frames table + review sheets
  const m = await loadMetrics();
  for (const phase of ["day", "night"]) {
    const frames = m.frames.filter((f) => f.phase === phase && f.pass && f.attempt !== "failed").sort((a, b) => a.variant - b.variant);
    if (frames.length) {
      const sheet = await reviewSheet(phase, frames);
      log(`[review] ${sheet}`);
    }
  }
  await checkPicks();
  await writeReport();
}

async function writeReport() {
  const m = await loadMetrics();
  let spentRows = [];
  if (await exists(COSTS)) spentRows = (await readFile(COSTS, "utf8")).trim().split(/\r?\n/).slice(1).filter((l) => l.includes(`run=${RUN_TAG}`));
  let nano = 0, nanoN = 0, seg = 0, segN = 0, actual = 0;
  for (const l of spentRows) { const p = l.split(","); const est = Number(p[4]) || 0; const act = p[5] ? Number(p[5]) : est; if (p[3] === NANO_MODEL) { nano += act; nanoN++; } else if (p[3] === BIREfNET_MODEL) { seg += act; segN++; } actual += act; }
  const rows = (m.frames ?? []).sort((a, b) => (a.phase === b.phase ? a.variant - b.variant : a.phase === "day" ? -1 : 1)).map((r) => `| ${r.phase} | p${r.variant} | ${r.pass ? "**PASS**" : "FAIL"} | ${r.attempt} | ${r.dogHeightPx ?? ""}x${r.dogWidthPx ?? ""} (${r.dogHeightPct ? r.dogHeightPct.toFixed(2) : ""}% h) | ${r.contact ? r.contact.bodyMaxR.toFixed(3) : ""} / ${r.contact ? r.contact.allMaxR.toFixed(3) : ""} | ${r.outside20Max ?? ""} | ${r.oneDog ? `${r.oneDog.components}` : ""} | ${r.oneDog?.bboxDelta ? `${r.oneDog.bboxDelta.minx},${r.oneDog.bboxDelta.miny},${r.oneDog.bboxDelta.maxx},${r.oneDog.bboxDelta.maxy}` : ""} | \`${r.outFile ? path.relative(root, r.outFile) : ""}\` |`).join("\n");
  const pickRows = (m.picks ?? []).map((r) => `| ${r.key} | ${r.pass ? "**PASS**" : "FAIL"} | ${r.gateA?.pass ? "pass" : "fail"} (${r.gateA?.dogLikeComponents ?? "n/a"}/${r.gateA?.components ?? "n/a"}) | ${r.gateA?.bboxDelta ? `${r.gateA.bboxDelta.minx},${r.gateA.bboxDelta.miny},${r.gateA.bboxDelta.maxx},${r.gateA.bboxDelta.maxy}` : "n/a"} | ${r.ghost ? `${r.ghost.total} (bed ${r.ghost.bed}, tan ${r.ghost.tanTotal}, largest ${r.ghost.largestComponent})` : ""} | \`${r.file ? path.relative(root, r.file) : ""}\` |`).join("\n");
  const night = m.plates?.night ?? {};
  const hp = night.highPass ?? {};
  const hp4 = night.highPassR4 ?? {};
  const txt = `# b4 sleep_side plate redo

- Generated: ${now()}
- Scope: \`out/base-pack/b4/\`. No commit. No clip prompts. No VLM.
- Budget cap: $${money(CAP_USD)}. \`run=${RUN_TAG}\` effective spend: **$${money(actual)}** (Nano Banana ${nanoN} calls, $${money(nano)}; BiRefNet ${segN} calls, $${money(seg)}).

## Plates

- Day plate: \`out/base-pack/b4/plates/day_empty.png\` = \`out/base-pack/b2/bookend/canon/empty.png\`. Mean diff to the b1 day canon outside the dog mask (dil 25): **${m.plates?.day?.canonMeanDiffOutsideDogDil25?.toFixed(4) ?? "n/a"}** (max ${m.plates?.day?.canonMaxDiffOutsideDogDil25 ?? "n/a"}).
- Night plate: \`out/base-pack/b4/plates/night_empty.png\`. Old dog bbox ${JSON.stringify(night.oldDogBox ?? null)}. Similarity fit on static gradients: scale **${night.fit?.scale?.toFixed(4) ?? "n/a"}**, ox ${night.fit?.ox ?? "n/a"}, oy ${night.fit?.oy ?? "n/a"}, gradient NCC ${night.fit?.score?.toFixed(4) ?? "n/a"}. Gain ${JSON.stringify((night.gain ?? []).map((v) => Number(v.toFixed(3))))}.
  - Ring, 20 px outside the replaced region, fill-vs-canon before feathering: MAE **${night.ringPreFeatherMae?.toFixed(3) ?? "n/a"}** (max ${night.ringPreFeatherMax?.toFixed(2) ?? "n/a"}).
  - Final plate seam band (20 px outside + 6 px inside the replaced boundary): MAE **${night.seamBandMae?.toFixed(3) ?? "n/a"}** (max ${night.seamBandMax?.toFixed(2) ?? "n/a"}).
  - High-pass ring/surround: **${hp.ratio?.toFixed(3) ?? "n/a"}** at radius 12 px (gate <= 1.10); ${hp4.ratio?.toFixed(3) ?? "n/a"} at radius 4 px.
  - BiRefNet on the plate: **${m.plates?.nightGate?.dogLikeComponents ?? "n/a"}** dog-like components (gate = 0). Day plate: ${m.plates?.dayGate?.dogLikeComponents ?? "n/a"}.
  - The b1 night BiRefNet mask over-segments the dark armchair above the bed (bbox 123,783..424,1036). The old dog on the bed is isolated as the bed-area difference component (bbox ${JSON.stringify(night.oldDogBox ?? null)}); the armchair is left untouched.

## Frames (gates)

S18 reference bases: sleeping 189x99 px, lying 196x173 px, standing 190x230 px. S18 range used here: height ${S18.hMin}-${S18.hMax} px, length ${S18.wMin}-${S18.wMax} px. Contact ellipse (${BED.cx}, ${BED.cy}), rx ${BED.rx}, ry ${BED.ry}; body r <= 0.90, only the 8% tail cap may cross. Gate a is the single changed-component pixel gate (final vs plate, in the bed): exactly one component, core bbox within ±4 px of the cutout; no changed component above the cushion. BiRefNet on the full night frame locks onto the static armchair/bed, so it is not usable as a class-specific dog detector; the BiRefNet full-frame result is reported for the picks.

| Phase | Var | Result | Attempt | bbox h x w | body r / all r | outside-mask max | changed comps | core bbox delta | File |
|---|---|---|---|---|---|---:|---:|---|---|---|
${rows || "| - | - | - | - | - | - | - | - | - | - |"}

## Picks check (no regeneration)

Gate a = BiRefNet on the existing pick; ghost = dog-like/tan pixels outside the composited dog mask where the matching plate is not dog-like.

| Pick | Result | gate a (BiRefNet) | bbox delta | ghost px (total/bed/tan/largest) | File |
|---|---|---|---|---|---|
${pickRows || "| - | - | - | - | - | - |"}

- day_rest_v3 and day_window_v2 pass gate a with a zero-pixel bbox delta; ghost is 0 and 1 px.
- night_rest_v3: BiRefNet on the full frame merges the dog with the armchair (bbox 91,783..425,1125 vs cutout 91,943..311,1125), so full-frame gate a fails by -160 px on the top edge and +114 px on the right. On a tight 3x crop (60,900,290,250) it resolves the dog at 92,943..317,1125 (225x182), i.e. 0/-6/0/0 px vs the cutout, 2 px beyond the ±4 right-edge tolerance. The ghost check is clean (0 dog-like/tan px outside the composite mask).

## Cost

| Item | Calls | Basis | USD |
|---|---:|---|---:|
| Nano Banana edits | ${nanoN} | $${money(NANO_EST)}/call | ${money(nano)} |
| BiRefNet | ${segN} | actual Replicate predict time | ${money(seg)} |
| **Total (${RUN_TAG})** | ${nanoN + segN} | | **${money(actual)}** |

## Review

- \`out/base-pack/b4/review/day_sleep_side_plate_review.jpg\`
- \`out/base-pack/b4/review/night_sleep_side_plate_review.jpg\`
- 3x dog+cushion and above-cushion crops in \`out/base-pack/b4/review/crops/\` and the two plate cushion crops.

## Notes

- The dog is cut from the Nano Banana edit with BiRefNet plus plate-difference/colour filtering; the largest bed-touching component is kept, holes are filled, and the cutout is given a 2 px feather. It is uniformly scaled into the S18 range and placed inside the bed contact ellipse.
- The contact shadow is the edit's own darkening, transferred only inside the bed ellipse and within 15 px of the dog.
- Everything outside the placed dog mask dilated 20 px is the plate pixel for pixel (gate b max abs sum diff 0 on all six frames).
- night_sleep_side p1 uses the existing night_sleep_side_v1_r1 edit as a fallback: both fresh p1 attempts missed the strict ±4 px changed-component bbox (by 5-8 px on the dog's blended right edge); the fallback composite passes all gates. It is still a new dog cutout composited onto the empty night plate.
- The pipeline ledger is costs.csv rows with run=plate-sleep. A handful of exploratory probe calls (night-mask and crop-gate diagnostics, about USD 0.01) are not in the ledger; the cap is not affected.
- No commit was made.
`;
  await writeFile(REPORT, txt, "utf8");
}

main().catch((e) => { console.error(e); process.exit(1); });
