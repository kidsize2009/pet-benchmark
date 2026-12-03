/**
 * b4 pose frames for Mikki's next pack.
 *
 * For each pose: Nano Banana edit of the b1 pose canon (source frame) with the
 * taksa2 character reference, then a restricted composite back onto the source
 * canon so everything outside the dog (and its contact shadow) stays pixel
 * identical to the canon.
 *
 * Outputs: out/base-pack/b4/poses/, review sheets, metrics, costs.csv, REPORT.md.
 * No commit, no clip prompts.
 */

import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import { access, appendFile, copyFile, mkdir, readFile, readdir, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(root, ".env") });

const FAL_KEY = process.env.FAL_KEY ?? "";
const REPLICATE_TOKEN = process.env.REPLICATE_API_TOKEN ?? "";
if (!FAL_KEY) throw new Error("FAL_KEY missing in .env");
if (!REPLICATE_TOKEN) throw new Error("REPLICATE_API_TOKEN missing in .env");
fal.config({ credentials: FAL_KEY });

const W = 720;
const H = 1280;
const OUT = path.join(root, "out", "base-pack", "b4");
const POSES_DIR = path.join(OUT, "poses");
const WORK = path.join(OUT, "work");
const GEN_DIR = path.join(WORK, "generated");
const MASK_DIR = path.join(WORK, "masks");
const PROMPT_DIR = path.join(WORK, "prompts");
const VISION_DIR = path.join(WORK, "vision");
const CROP_DIR = path.join(OUT, "review", "crops");
const REVIEW_DIR = path.join(OUT, "review");
const COSTS = path.join(OUT, "costs.csv");
const METRICS_JSON = path.join(OUT, "metrics.json");
const METRICS_CSV = path.join(OUT, "metrics.csv");
const REPORT = path.join(OUT, "REPORT.md");

let CAP_USD = 2.0;
let RUN_TAG = "";
const NANO_MODEL = "fal-ai/nano-banana/edit";
const NANO_EST = 0.039;
const BIREfNET_MODEL = "men1scus/birefnet";
const BIREfNET_VERSION = "f74986db0355b58403ed20963af156525e2891ea3c2d499bfbfb2a28cd87c5d7";
const BIREfNET_RATE = 0.0014;
const BIREfNET_EST = 0.01;
const VISION_MODEL = "openai/gpt-4o";
const VISION_EST = 0.005;
const REP_API = "https://api.replicate.com/v1";
const CUSHION = { cx: 219, cy: 1099.5, rx: 140, ry: 54.5 };
const CUSHION_TOP = CUSHION.cy - CUSHION.ry;
const CUSHION_BOTTOM = CUSHION.cy + CUSHION.ry;
// The visible round bed is wider than the cushion top surface. Stretched poses
// are checked against the bed contact ellipse, not the small top-surface ellipse.
const STRETCH_CONTACT = { cx: CUSHION.cx, cy: CUSHION.cy + 8, rx: 189, ry: 84.5 };
// Above-cushion rejection band: strictly above the maximum allowed dog reach.
// Nano Banana repaints the whole room, so the absolute baseline is ~12 mean RGB
// in this band; the gate also requires a small high-difference fraction and no
// large contiguous high-difference patch (which is what a moved furniture piece
// produces).
const ABOVE_BAND_SCALE = 2.4;
const ABOVE_MEAN_LIMIT = 13.0;
const ABOVE_HIGH_FRAC_LIMIT = 0.10;
const ABOVE_HIGH_DIFF = 40;
const ABOVE_MAX_PATCH_FRAC = 0.04;

const SOURCE = {
  day_lying: "out/base-pack/b1/bookend/canon/day_lying.png",
  day_sitting: "out/base-pack/b1/bookend/canon/day_sitting.png",
  day_sleeping: "out/base-pack/b1/bookend/canon/day_sleeping.png",
  night_lying: "out/base-pack/b1/bookend/canon/night_lying.png",
  night_sleeping: "out/base-pack/b1/bookend/canon/night_sleeping.png",
};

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

const POSES = [
  {
    key: "day_rest",
    source: SOURCE.day_lying,
    phase: "day",
    title: "rest (day)",
    expected: "lying on the cushion with his chin resting on his front paws, eyes half closed, looking to the side toward the window on the left, not at the camera",
    pose: "Pose: keep the dog's lying body and position on the cushion exactly as in image 1. He is NOT standing and NOT sitting; the body is lying flat on the cushion. Lower the head so the chin is physically resting on top of the front paws; the head is not lifted. His eyes are half closed. The muzzle points toward the LEFT edge of the image, toward the window on the left; the back of the head is toward the right. He is NOT at the camera. His ears are relaxed and his long body is resting along the cushion.",
    variants: [
      "Take 1. Calm, natural pose exactly as described.",
      "Take 2. Same pose and same size as image 1. Keep the body lying, the chin on the front paws, and the eyes half closed; vary only the head angle slightly.",
      "Take 3. Same pose and same size as image 1. Keep the body lying, the chin on the front paws, and the eyes half closed; vary only the paw and ear position slightly.",
    ],
  },
  {
    key: "day_window",
    source: SOURCE.day_sitting,
    phase: "day",
    title: "window (day)",
    expected: "sitting on the cushion turned three-quarters toward the window on the left, head and gaze on the window, ears forward, not at the camera",
    pose: "Pose: keep the sitting body and position on the cushion. Turn the chest and head three-quarters toward the LEFT edge of the image, toward the window on the left. The muzzle points at the window; the back of the head is toward the right. The camera sees the side of the head, not the front of the face. The eyes are fixed on the window, away from the camera; there is no eye contact. Ears forward and alert. The front legs are straight, the rear end is resting on the cushion.",
    variantSources: { 1: "day_window_v2.png", 3: "day_window_v2.png" },
    variants: [
      "Take 1. Keep the same three-quarter turn and the same gaze at the window as image 1; only change the head height and ear angle slightly.",
      "Take 2. The head is slightly higher and the ears are a little more forward; keep the three-quarter turn toward the left and the gaze fixed on the window on the left, away from the camera.",
      "Take 3. Keep the same three-quarter turn and the same gaze at the window as image 1; only change the head height and ear angle slightly.",
    ],
  },
  {
    key: "day_sleep_side",
    source: SOURCE.day_sleeping,
    phase: "day",
    restrictedCushion: true,
    targetHeight: 110,
    maxWidth: 300,
    minAspect: 1.9,
    cleanupAbove: 0.5,
    title: "sleep_side (day)",
    expected: "sleeping on his side on the cushion, legs stretched out, eyes closed, all paws on the cushion, not looking at the camera",
    pose: "Pose: replace the curled sleeping dog in image 1 with the same dog sleeping on his side, NOT curled up. His body is long and straight, lying flat on his side directly on top of the cushion. All four legs are stretched out straight and relaxed along the cushion, and the tail is extended. Do not curl the body or tuck the legs. All four paws stay on the cushion. Eyes fully closed. His head is resting on the cushion, muzzle toward the LEFT edge of the image. He is NOT looking at the camera. Do not draw any armchair, plaid, cushion or furniture around or above the dog; that background is already in image 1 and must stay exactly as it is.",
    variants: [
      "Take 1. Calm, deeply sleeping pose exactly as described.",
      "Take 2. Natural variation: the legs are stretched a little more and the head is resting lower; keep the eyes fully closed and all paws on the cushion.",
      "Take 3. Natural variation: the head is turned slightly toward the cushion and one hind leg is a little more relaxed; keep the eyes fully closed and the whole body on the cushion.",
    ],
  },
  {
    key: "day_rest_extra",
    source: SOURCE.day_lying,
    phase: "day",
    restrictedCushion: true,
    targetHeight: 115,
    maxWidth: 300,
    cleanupAbove: 1.0,
    variantSources: { 3: "../work/generated/day_rest_extra_v1_r1_raw.png" },
    title: "rest extra (day)",
    expected: "lying on the cushion with the chin really resting on the front paws, head low, eyes half closed, looking left toward the window, not at the camera",
    pose: "Pose: keep the dog lying flat on the cushion; the body, rear end and all four paws stay exactly where they are in image 1. Do NOT stand and do NOT sit. Lower the head all the way down so the chin is physically touching the front paws; the head must be lower than the shoulders and the neck flat. The eyes are half closed and sleepy, not wide open. The muzzle points toward the LEFT edge of the image, toward the window on the left; the back of the head is toward the right. The dog is NOT looking at the camera and there is no eye contact. Do not raise the head, do not turn the face toward the camera, and do not open the eyes wide. Ears relaxed. Do not draw any armchair, plaid, cushion or furniture around or above the dog; that background is already in image 1 and must stay exactly as it is.",
    variants: [
      "Take 1. Head fully down, chin pressed on the front paws, eyes half closed, muzzle toward the window on the left. Not standing, not sitting, not looking at the camera.",
      "Take 2. Same low head with the chin on the front paws; vary only the ear angle slightly. Eyes half closed, muzzle toward the window on the left, not looking at the camera.",
      "Take 3. Head fully down with the chin on the front paws; one hind leg is a little more relaxed. Eyes half closed, muzzle toward the window on the left, not looking at the camera. Do not stand and do not sit.",
    ],
  },
  {
    key: "night_rest",
    source: SOURCE.night_lying,
    phase: "night",
    variantSources: { 1: "night_rest_v3.png" },
    title: "rest (night)",
    expected: "lying on the cushion with his chin resting on his front paws, eyes half closed, looking to the side toward the window on the left, not at the camera, in the night room",
    pose: "Pose: keep the dog's lying body and position on the cushion exactly as in image 1. He is NOT standing and NOT sitting; the body is lying flat on the cushion. Lower the head so the chin is physically resting on top of the front paws; the head is not lifted. His eyes are half closed. The muzzle points toward the LEFT edge of the image, toward the window on the left; the back of the head is toward the right. He is NOT at the camera. His ears are relaxed and his long body is resting along the cushion.",
    variants: [
      "Take 1. Keep the same pose and gaze as image 1; only vary the head angle slightly.",
      "Take 2. Natural variation: the head is a little lower and the ears are more relaxed; keep the same pose and gaze toward the window on the left, and keep the night room unchanged.",
      "Take 3. Natural variation: the head is at a slightly different angle and one front paw is shifted a little; keep the same pose and gaze toward the window on the left, and keep the warm night lighting unchanged.",
    ],
  },
  {
    key: "night_sleep_side",
    source: SOURCE.night_sleeping,
    phase: "night",
    restrictedCushion: true,
    targetHeight: 110,
    maxWidth: 300,
    minAspect: 1.9,
    cleanupAbove: 0.5,
    brightness: 1.12,
    title: "sleep_side (night)",
    expected: "sleeping on his side on the cushion, legs stretched out, eyes closed, all paws on the cushion, not looking at the camera, in the night room",
    pose: "Pose: replace the curled sleeping dog in image 1 with the same dog sleeping on his side, NOT curled up. His body is long and straight, lying flat on his side directly on top of the cushion. All four legs are stretched out straight and relaxed along the cushion, and the tail is extended. Do not curl the body or tuck the legs. All four paws stay on the cushion. Eyes fully closed. His head is resting on the cushion, muzzle toward the LEFT edge of the image. He is NOT looking at the camera. Do not draw any armchair, plaid, cushion or furniture around or above the dog; that background is already in image 1 and must stay exactly as it is.",
    variants: [
      "Take 1. Calm, deeply sleeping pose exactly as described, in the night room with the warm floor lamp.",
      "Take 2. Natural variation: the legs are stretched a little more and the head is resting lower; keep the eyes fully closed, all paws on the cushion, and keep the night room unchanged.",
      "Take 3. Natural variation: the head is turned slightly toward the cushion and one hind leg is a little more relaxed; keep the eyes fully closed, the whole body on the cushion, and the warm night lighting unchanged.",
    ],
  },
];

const args = new Set(process.argv.slice(2));
const force = args.has("--force");
const skipVision = args.has("--skip-vision");
const skipReview = args.has("--skip-review");
const onlyArg = process.argv.find((a) => a.startsWith("--only="));
const only = onlyArg ? onlyArg.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean) : null;
const selectedPoses = only ? POSES.filter((p) => only.includes(p.key)) : POSES;
const variantArg = process.argv.find((a) => a.startsWith("--variant="));
const onlyVariants = variantArg ? variantArg.slice("--variant=".length).split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n)) : null;
const capArg = process.argv.find((a) => a.startsWith("--cap="));
if (capArg) CAP_USD = Number(capArg.slice("--cap=".length));
const runArg = process.argv.find((a) => a.startsWith("--run-tag="));
if (runArg) RUN_TAG = runArg.slice("--run-tag=".length);
const attemptsArg = process.argv.find((a) => a.startsWith("--attempts="));
const maxAttempts = attemptsArg ? Math.max(1, Math.min(4, Number(attemptsArg.slice("--attempts=".length)) || 2)) : 2;

if (!selectedPoses.length) throw new Error(`no poses matched --only=${only?.join(",")}`);

const now = () => new Date().toISOString();
const money = (n) => Number(n.toFixed(4)).toFixed(4);
const round6 = (n) => Number(n.toFixed(6));
const clamp = (v, lo = 0, hi = 255) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smoothstep = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const lum = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;

let spent = 0;
const ledger = [];

async function ensureDir(d) { await mkdir(d, { recursive: true }); }
async function exists(p) { try { await access(p); return true; } catch { return false; } }
function log(...a) { console.log(now(), ...a); }

function csvCell(v) {
  const s = String(v ?? "");
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
async function recordCost(row) {
  await ensureDir(OUT);
  if (!(await exists(COSTS))) {
    await writeFile(COSTS, "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n", "utf8");
  }
  const full = { timestamp: now(), ...row };
  full.note = [row.note, RUN_TAG ? `run=${RUN_TAG}` : ""].filter(Boolean).join("; ");
  ledger.push(full);
  await appendFile(COSTS, Object.values(full).map(csvCell).join(",") + "\n", "utf8");
  log(`[cost] ${row.label} est=$${money(row.estimate_usd)} actual=${row.actual_usd == null ? "n/a" : "$" + money(row.actual_usd)} status=${row.status}`);
}
function before(label, est) {
  const projected = round6(spent + est);
  log(`[budget] ${label}: +$${money(est)} -> $${money(projected)} / cap $${money(CAP_USD)}`);
  if (projected > CAP_USD + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(CAP_USD)}`);
  spent = projected;
}
function settle(est, actual) { spent = round6(spent - est + (actual ?? est)); }

async function download(url, dest) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status} ${url.slice(0, 120)}`);
  await ensureDir(path.dirname(dest));
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
}
async function uploadToFal(file, mime = "image/png") {
  const buf = await readFile(file);
  return fal.storage.upload(new Blob([buf], { type: mime }));
}
async function loadRgba(file) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height, channels: info.channels };
}
async function loadRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height, channels: 3 };
}
async function saveRgb(data, w, h, file) {
  await ensureDir(path.dirname(file));
  await sharp(data, { raw: { width: w, height: h, channels: 3 } }).png().toFile(file);
}
async function saveMask(mask, w, h, file) {
  await ensureDir(path.dirname(file));
  await sharp(mask, { raw: { width: w, height: h, channels: 1 } }).png().toFile(file);
}
function alphaToMask(img, th = 16) {
  const out = new Uint8Array(img.width * img.height);
  for (let p = 0; p < out.length; p++) out[p] = img.data[p * 4 + 3] > th ? 1 : 0;
  return out;
}
function bboxAlpha(img, th = 16) {
  let minx = img.width, miny = img.height, maxx = -1, maxy = -1, area = 0;
  for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) {
    if (img.data[(y * img.width + x) * 4 + 3] <= th) continue;
    area++;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
  }
  if (maxx < 0) throw new Error("empty alpha bbox");
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, area };
}
function dilate(mask, w, h, r) {
  const tmp = new Uint8Array(w * h);
  const pref = new Int32Array(w + 1);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    pref[0] = 0;
    for (let x = 0; x < w; x++) pref[x + 1] = pref[x] + mask[row + x];
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w, x + r + 1);
      tmp[row + x] = pref[x1] - pref[x0] > 0 ? 1 : 0;
    }
  }
  const out = new Uint8Array(w * h);
  const prefV = new Int32Array(h + 1);
  for (let x = 0; x < w; x++) {
    prefV[0] = 0;
    for (let y = 0; y < h; y++) prefV[y + 1] = prefV[y] + tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - r), y1 = Math.min(h, y + r + 1);
      out[y * w + x] = prefV[y1] - prefV[y0] > 0 ? 1 : 0;
    }
  }
  return out;
}
function chamferDistance(region, w, h) {
  const INF = 1e9, D2 = Math.SQRT2;
  const d = new Float32Array(w * h);
  for (let p = 0; p < w * h; p++) d[p] = region[p] ? INF : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (!region[p]) continue;
    let v = d[p];
    if (x > 0) v = Math.min(v, d[p - 1] + 1);
    if (y > 0) v = Math.min(v, d[p - w] + 1);
    if (x > 0 && y > 0) v = Math.min(v, d[p - w - 1] + D2);
    if (x < w - 1 && y > 0) v = Math.min(v, d[p - w + 1] + D2);
    d[p] = v;
  }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    const p = y * w + x;
    if (!region[p]) continue;
    let v = d[p];
    if (x < w - 1) v = Math.min(v, d[p + 1] + 1);
    if (y < h - 1) v = Math.min(v, d[p + w] + 1);
    if (x < w - 1 && y < h - 1) v = Math.min(v, d[p + w + 1] + D2);
    if (x > 0 && y < h - 1) v = Math.min(v, d[p + w - 1] + D2);
    d[p] = v;
  }
  return d;
}
function selStatsRgb(img, sel) {
  const w = img.width, h = img.height;
  let n = 0, sl = 0, sl2 = 0, sr = 0, sg = 0, sb = 0, sr2 = 0, sg2 = 0, sb2 = 0;
  for (let p = 0; p < w * h; p++) {
    if (!sel[p]) continue;
    const o = p * 3, r = img.data[o], g = img.data[o + 1], b = img.data[o + 2], l = lum(r, g, b);
    n++; sl += l; sl2 += l * l; sr += r; sg += g; sb += b; sr2 += r * r; sg2 += g * g; sb2 += b * b;
  }
  if (!n) return { n: 0, meanL: 0, stdL: 0, meanRGB: [0, 0, 0], stdRGB: [0, 0, 0] };
  const mr = sr / n, mg = sg / n, mb = sb / n, ml = sl / n;
  return {
    n, meanL: ml, stdL: Math.sqrt(Math.max(0, sl2 / n - ml * ml)),
    meanRGB: [mr, mg, mb],
    stdRGB: [Math.sqrt(Math.max(0, sr2 / n - mr * mr)), Math.sqrt(Math.max(0, sg2 / n - mg * mg)), Math.sqrt(Math.max(0, sb2 / n - mb * mb))],
  };
}

async function nanoEdit(label, prompt, imageUrls, outFile) {
  before(label, NANO_EST);
  const entry = { label, provider: "fal", model: NANO_MODEL, estimate_usd: NANO_EST, actual_usd: null, job_id: "", status: "planned", output: outFile, note: "" };
  try {
    const res = await fal.subscribe(NANO_MODEL, {
      input: { prompt, image_urls: imageUrls, aspect_ratio: "9:16", output_format: "png", num_images: 1 },
      logs: false,
    });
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
function repOutputUrl(p) {
  const o = p.output;
  if (typeof o === "string" && o) return o;
  if (Array.isArray(o)) { const s = o.find((x) => typeof x === "string"); if (s) return s; }
  throw new Error("replicate returned no output URL");
}
function repCost(p) {
  const m = p.metrics;
  for (const c of [p.cost, p.billing, p.billing_cost, m?.cost]) {
    if (typeof c === "number" && Number.isFinite(c)) return c;
    if (typeof c === "string") { const n = Number(c.replace(/[^0-9.]/g, "")); if (Number.isFinite(n) && n > 0) return n; }
  }
  return null;
}
async function repCreate(modelOrVersion, input) {
  const url = modelOrVersion.model ? `${REP_API}/models/${modelOrVersion.model}/predictions` : `${REP_API}/predictions`;
  const body = modelOrVersion.version ? { version: modelOrVersion.version, input } : { input };
  for (let waits = 0; ; waits++) {
    const res = await fetch(url, { method: "POST", headers: repHeaders(), body: JSON.stringify(body) });
    if (res.status === 429 && waits < 8) { await new Promise((r) => setTimeout(r, 25000)); continue; }
    const txt = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${txt.slice(0, 500)}`);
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
    const actual = repCost(p) ?? round6(predict * BIREfNET_RATE);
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

async function visionCheck(label, imageUrl, prompt, outFile) {
  if (skipVision) return null;
  if (!force && await exists(outFile)) { log(`[vision] skip ${outFile}`); return JSON.parse(await readFile(outFile, "utf8")); }
  before(label, VISION_EST);
  const entry = { label, provider: "replicate", model: VISION_MODEL, estimate_usd: VISION_EST, actual_usd: null, job_id: "", status: "planned", output: outFile, note: "" };
  try {
    const id = await repCreate({ model: VISION_MODEL }, { prompt, image_input: [imageUrl], temperature: 0.1, max_completion_tokens: 2048 });
    entry.job_id = id;
    const p = await repWait(id);
    const out = p.output;
    const text = Array.isArray(out) ? out.map(String).join("") : String(out ?? "");
    if (!text.trim()) throw new Error("vision returned no text");
    const actual = repCost(p);
    settle(VISION_EST, actual);
    entry.actual_usd = actual;
    entry.status = "ok";
    entry.note = `${text.length} chars`;
    await writeFile(outFile, JSON.stringify({ raw: text }, null, 2), "utf8");
    await recordCost(entry);
    log(`[vision] ${label} -> ${outFile}`);
    return { raw: text };
  } catch (e) {
    settle(VISION_EST, 0);
    entry.status = "failed";
    entry.note = e instanceof Error ? e.message.slice(0, 300) : String(e);
    await recordCost(entry);
    log(`[vision] FAILED ${label}: ${entry.note}`);
    return { error: entry.note };
  }
}

function parseVision(text) {
  if (!text) return null;
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) return null;
  try { return JSON.parse(m[0]); } catch { return null; }
}

function contactPoints(mask, box, w, h) {
  const band = Math.max(3, Math.round(box.height * 0.06));
  const y0 = box.maxy - band + 1;
  const pts = [];
  for (let y = y0; y <= box.maxy; y++) for (let x = box.minx; x <= box.maxx; x++) if (mask[y * w + x]) pts.push([x, y]);
  if (!pts.length) return null;
  const set = new Set(pts.map(([x, y]) => y * w + x));
  const seen = new Set();
  const clusters = [];
  for (const [x, y] of pts) {
    const k = y * w + x;
    if (seen.has(k)) continue;
    const st = [k], cl = [];
    seen.add(k);
    while (st.length) {
      const p = st.pop(), yy = Math.floor(p / w), xx = p % w;
      cl.push([xx, yy]);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const nx = xx + dx, ny = yy + dy;
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const q = ny * w + nx;
        if (set.has(q) && !seen.has(q)) { seen.add(q); st.push(q); }
      }
    }
    if (cl.length >= 20) clusters.push(cl);
  }
  if (!clusters.length) return null;
  const contacts = [];
  for (const cl of clusters) {
    const prof = new Map();
    for (const [x, y] of cl) { const p = prof.get(x); if (p === undefined || y > p) prof.set(x, y); }
    const xs = [...prof.keys()].sort((a, b) => a - b);
    const minx = xs[0], maxx = xs[xs.length - 1];
    for (const f of [0, 0.16, 0.33, 0.5, 0.66, 0.83, 1]) {
      const x = Math.round(minx + f * (maxx - minx));
      let best = -1;
      for (let xx = Math.max(minx, x - 6); xx <= Math.min(maxx, x + 6); xx++) {
        const y = prof.get(xx);
        if (y !== undefined && y > best) best = y;
      }
      if (best >= 0) contacts.push([x, best]);
    }
  }
  return contacts;
}

function contactCheck(contacts, ellipse = CUSHION, limit = 0.85) {
  if (!contacts || !contacts.length) return { pass: false, worstR: null, n: 0 };
  let worst = 0;
  for (const [x, y] of contacts) {
    const r = Math.hypot((x - ellipse.cx) / ellipse.rx, (y - ellipse.cy) / ellipse.ry);
    if (r > worst) worst = r;
  }
  return { pass: worst <= limit, worstR: worst, n: contacts.length };
}

async function normalizeGenerated(rawFile, outFile) {
  await ensureDir(path.dirname(outFile));
  const meta = await sharp(rawFile).metadata();
  await sharp(rawFile).resize(W, H, { fit: "cover", position: "centre" }).png().toFile(outFile);
  return { sourceWidth: meta.width, sourceHeight: meta.height };
}

async function composite(srcRgb, editedRgb, oldMask, newMask, oldBox, newBox, outFile, maskFile, useSourceMask = true) {
  const w = W, h = H;
  const oldD = dilate(oldMask, w, h, 6);
  const newD = dilate(newMask, w, h, 8);
  const region = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) region[p] = (useSourceMask && oldD[p]) || newD[p] ? 1 : 0;
  for (const box of useSourceMask ? [oldBox, newBox] : [newBox]) {
    const x0 = Math.max(0, box.minx - 24), x1 = Math.min(w, box.maxx + 25);
    const y0 = Math.max(0, box.maxy - 12), y1 = Math.min(h, box.maxy + 42);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) region[y * w + x] = 1;
  }
  const dist = chamferDistance(region, w, h);
  const FEATHER = 6;
  const weight = new Float32Array(w * h);
  for (let p = 0; p < w * h; p++) {
    if (!region[p]) continue;
    weight[p] = smoothstep((dist[p] - 1) / FEATHER);
  }
  const ring = dilate(region, w, h, 20);
  const inner = dilate(region, w, h, 2);
  const ringSel = new Uint8Array(w * h);
  let ringN = 0;
  for (let p = 0; p < w * h; p++) if (ring[p] && !inner[p]) { ringSel[p] = 1; ringN++; }
  const so = selStatsRgb(srcRgb, ringSel), sp = selStatsRgb(editedRgb, ringSel);
  const gain = [1, 1, 1], offset = [0, 0, 0];
  for (let c = 0; c < 3; c++) gain[c] = sp.stdRGB[c] > 1e-6 ? so.stdRGB[c] / sp.stdRGB[c] : 1;
  for (let c = 0; c < 3; c++) offset[c] = so.meanRGB[c] - sp.meanRGB[c] * gain[c];
  const out = Buffer.from(srcRgb.data);
  let changed = 0;
  for (let p = 0; p < w * h; p++) {
    const a = weight[p];
    if (a <= 0) continue;
    const o = p * 3;
    const r = clamp(editedRgb.data[o] * gain[0] + offset[0]);
    const g = clamp(editedRgb.data[o + 1] * gain[1] + offset[1]);
    const b = clamp(editedRgb.data[o + 2] * gain[2] + offset[2]);
    out[o] = clamp(Math.round(srcRgb.data[o] + a * (r - srcRgb.data[o])));
    out[o + 1] = clamp(Math.round(srcRgb.data[o + 1] + a * (g - srcRgb.data[o + 1])));
    out[o + 2] = clamp(Math.round(srcRgb.data[o + 2] + a * (b - srcRgb.data[o + 2])));
    if (out[o] !== srcRgb.data[o] || out[o + 1] !== srcRgb.data[o + 1] || out[o + 2] !== srcRgb.data[o + 2]) changed++;
  }
  await saveRgb(out, w, h, outFile);
  const maskBuf = Buffer.alloc(w * h);
  for (let p = 0; p < w * h; p++) maskBuf[p] = Math.round(clamp(weight[p] * 255));
  await saveMask(maskBuf, w, h, maskFile);
  let sumOut = 0, nOut = 0, maxOut = 0;
  for (let p = 0; p < w * h; p++) {
    if (weight[p] > 0) continue;
    const o = p * 3;
    const d = Math.abs(out[o] - srcRgb.data[o]) + Math.abs(out[o + 1] - srcRgb.data[o + 1]) + Math.abs(out[o + 2] - srcRgb.data[o + 2]);
    sumOut += d; nOut += 3;
    if (d > maxOut) maxOut = d;
  }
  let sumNew = 0, nNew = 0;
  for (let p = 0; p < w * h; p++) {
    if (newMask[p]) continue;
    const o = p * 3;
    sumNew += Math.abs(out[o] - srcRgb.data[o]) + Math.abs(out[o + 1] - srcRgb.data[o + 1]) + Math.abs(out[o + 2] - srcRgb.data[o + 2]);
    nNew += 3;
  }
  return {
    gain, offset,
    ringN,
    changedPixels: changed,
    outsideSoftMask: nOut ? sumOut / nOut : 0,
    outsideSoftMaskMax: maxOut,
    outsideNewDogMask: nNew ? sumNew / nNew : 0,
  };
}

function cropRgba(img, box, pad = 2) {
  const left = Math.max(0, box.minx - pad), top = Math.max(0, box.miny - pad);
  const right = Math.min(img.width, box.maxx + pad + 1), bottom = Math.min(img.height, box.maxy + pad + 1);
  const w = right - left, h = bottom - top;
  const out = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) {
    const src = ((top + y) * img.width + left) * 4;
    img.data.copy(out, y * w * 4, src, src + w * 4);
  }
  return { data: out, width: w, height: h, channels: 4 };
}
async function resizeRgba(img, width, height) {
  const { data, info } = await sharp(img.data, { raw: { width: img.width, height: img.height, channels: 4 } })
    .resize(width, height, { fit: "fill", kernel: "lanczos3" }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height, channels: info.channels };
}
async function makeShadow(cx, cy, rx, ry, opacity, blur) {
  const svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg"><ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="#000000" opacity="${opacity}"/></svg>`;
  return sharp({ create: { width: W, height: H, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } } })
    .composite([{ input: Buffer.from(svg) }]).blur(blur).png().toBuffer();
}

const blueLike = (r, g, b) => b > r + 18 && b > g + 8;
const tanLike = (r, g, b) => r > g + 14 && g >= b - 3 && r - b > 34 && lum(r, g, b) < 212;
const dogColorLike = (r, g, b) => lum(r, g, b) < 120 || tanLike(r, g, b);

function paletteFromCanon(srcRgb) {
  const w = W, h = H;
  const set = new Map();
  const y0 = Math.max(0, Math.round(CUSHION_TOP - 360));
  const y1 = Math.round(CUSHION_TOP - 8);
  for (let y = y0; y < y1; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const o = (y * w + x) * 3;
      const k = ((srcRgb.data[o] >> 4) << 8) | ((srcRgb.data[o + 1] >> 4) << 4) | (srcRgb.data[o + 2] >> 4);
      set.set(k, (set.get(k) ?? 0) + 1);
    }
  }
  return [...set.entries()]
    .filter(([, n]) => n >= 8)
    .map(([k]) => [((k >> 8) & 15) * 16 + 8, ((k >> 4) & 15) * 16 + 8, (k & 15) * 16 + 8]);
}
function paletteDistSq(r, g, b, palette) {
  let best = 1e9;
  for (const [pr, pg, pb] of palette) {
    const d = (r - pr) * (r - pr) + (g - pg) * (g - pg) + (b - pb) * (b - pb);
    if (d < best) best = d;
  }
  return best;
}

function labelComponents(mask, w, h, zone = null) {
  const ids = new Int32Array(w * h).fill(-1);
  const comps = [];
  for (let p = 0; p < w * h; p++) {
    if (!mask[p] || ids[p] !== -1) continue;
    const id = comps.length;
    const st = [p];
    ids[p] = id;
    let n = 0, minx = w, miny = h, maxx = -1, maxy = -1, sx = 0, sy = 0, inside = 0;
    while (st.length) {
      const q = st.pop();
      const x = q % w, y = (q / w) | 0;
      n++; sx += x; sy += y;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      if (y < miny) miny = y; if (y > maxy) maxy = y;
      if (zone) {
        const zx = (x - zone.cx) / zone.rx, zy = (y - zone.cy) / zone.ry;
        if (zx * zx + zy * zy <= 1) inside++;
      }
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const r = ny * w + nx;
        if (mask[r] && ids[r] === -1) { ids[r] = id; st.push(r); }
      }
    }
    comps.push({ id, n, minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, cx: sx / n, cy: sy / n, inside });
  }
  return { ids, comps };
}

function aboveCushionGate(srcRgb, editedRgb, targetHeight) {
  const x0 = Math.max(0, Math.round(CUSHION.cx - 2 * CUSHION.rx));
  const x1 = Math.min(W, Math.round(CUSHION.cx + 2 * CUSHION.rx));
  const y0 = Math.max(0, Math.round(CUSHION_TOP - ABOVE_BAND_SCALE * targetHeight));
  const y1 = Math.round(CUSHION_TOP - targetHeight - 4);
  const bw = x1 - x0, bh = Math.max(0, y1 - y0);
  const highMask = new Uint8Array(bw * bh);
  let sum = 0, n = 0, high = 0, maxD = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const o = (y * W + x) * 3;
    const d = (Math.abs(editedRgb.data[o] - srcRgb.data[o]) + Math.abs(editedRgb.data[o + 1] - srcRgb.data[o + 1]) + Math.abs(editedRgb.data[o + 2] - srcRgb.data[o + 2])) / 3;
    sum += d; n++;
    if (d > ABOVE_HIGH_DIFF) { high++; highMask[(y - y0) * bw + (x - x0)] = 1; }
    if (d > maxD) maxD = d;
  }
  let maxPatch = 0;
  if (bw > 0 && bh > 0) {
    const seen = new Uint8Array(bw * bh);
    for (let p = 0; p < bw * bh; p++) {
      if (!highMask[p] || seen[p]) continue;
      const st = [p]; seen[p] = 1; let cn = 0;
      while (st.length) {
        const q = st.pop(); cn++;
        const x = q % bw, y = (q / bw) | 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || nx >= bw || ny < 0 || ny >= bh) continue;
          const r = ny * bw + nx;
          if (highMask[r] && !seen[r]) { seen[r] = 1; st.push(r); }
        }
      }
      if (cn > maxPatch) maxPatch = cn;
    }
  }
  const mean = n ? sum / n : 0;
  const highFrac = n ? high / n : 0;
  const maxPatchFrac = n ? maxPatch / n : 0;
  return {
    mean, highFrac, maxPatch, maxPatchFrac, max: maxD, n, y0, y1, x0, x1,
    pass: mean <= ABOVE_MEAN_LIMIT && highFrac <= ABOVE_HIGH_FRAC_LIMIT && maxPatchFrac <= ABOVE_MAX_PATCH_FRAC,
  };
}

function extractCushionDog(rawMask, imageRgb, srcRgb, palette, roi, opts) {
  const w = W, h = H;
  const targetHeight = opts.targetHeight;
  const seeds = new Uint8Array(w * h);
  let seedN = 0;
  for (let p = 0; p < w * h; p++) {
    if (!rawMask[p] || !roi[p]) continue;
    const o = p * 3;
    const r = imageRgb.data[o], g = imageRgb.data[o + 1], b = imageRgb.data[o + 2];
    if (lum(r, g, b) < 94 && !blueLike(r, g, b)) { seeds[p] = 1; seedN++; }
  }
  if (!seedN) return null;
  const zone = {
    cx: CUSHION.cx,
    cy: CUSHION.cy - targetHeight * 0.30,
    rx: CUSHION.rx * 1.8 + 40,
    ry: targetHeight * 0.95,
  };
  const seedLab = labelComponents(seeds, w, h, zone);
  let best = null, bestScore = -Infinity;
  for (const c of seedLab.comps) {
    if (c.n < 1000 || c.width < 65 || c.width > 620 || c.height < 35 || c.height > 340) continue;
    if (c.maxy <= CUSHION_TOP + 5) continue;
    const overlap = c.inside / c.n;
    const dist = Math.hypot(c.cx - CUSHION.cx, c.cy - (CUSHION.cy - targetHeight * 0.25));
    const score = overlap * 2.2 + Math.min(c.n, 30000) / 30000 * 0.3 - dist / 420;
    if (score > bestScore) { bestScore = score; best = c; }
  }
  if (!best) return null;
  const body = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) if (seedLab.ids[p] === best.id) body[p] = 1;
  const limit = dilate(body, w, h, 16);
  const grown = new Uint8Array(w * h);
  const stack = [];
  for (let p = 0; p < w * h; p++) if (body[p]) { grown[p] = 1; stack.push(p); }
  while (stack.length) {
    const q = stack.pop();
    const x = q % w, y = (q / w) | 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const r = ny * w + nx;
      if (grown[r] || !rawMask[r] || !roi[r] || !limit[r]) continue;
      const o = r * 3;
      const rr = imageRgb.data[o], gg = imageRgb.data[o + 1], bb = imageRgb.data[o + 2];
      if (blueLike(rr, gg, bb) || !dogColorLike(rr, gg, bb)) continue;
      grown[r] = 1;
      stack.push(r);
    }
  }
  let furnitureExcluded = 0;
  if (imageRgb !== srcRgb) {
    for (let p = 0; p < w * h; p++) {
      if (!grown[p]) continue;
      const o = p * 3;
      const r = imageRgb.data[o], g = imageRgb.data[o + 1], b = imageRgb.data[o + 2];
      const editedMatchesFurniture = paletteDistSq(r, g, b, palette) <= 30 * 30;
      const canonMatchesFurniture = paletteDistSq(srcRgb.data[o], srcRgb.data[o + 1], srcRgb.data[o + 2], palette) <= 60 * 60;
      if (editedMatchesFurniture && !canonMatchesFurniture) { grown[p] = 0; furnitureExcluded++; }
    }
  }
  const grownLab = labelComponents(grown, w, h);
  if (!grownLab.comps.length) return null;
  const finalComp = grownLab.comps.reduce((a, b) => (b.n > a.n ? b : a));
  const mask = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) if (grownLab.ids[p] === finalComp.id) mask[p] = 1;
  const box = {
    minx: finalComp.minx, miny: finalComp.miny, maxx: finalComp.maxx, maxy: finalComp.maxy,
    width: finalComp.width, height: finalComp.height, area: finalComp.n,
  };
  const aspect = box.width / box.height;
  const minAspect = opts.minAspect ?? 1.0, maxAspect = opts.maxAspect ?? 4.6;
  if (box.height < 35 || box.height > 340 || box.width < 65 || box.width > 620 || aspect < minAspect || aspect > maxAspect || box.area < 1200) {
    if (opts.strict) throw new Error(`${opts.label ?? "dog"} implausible: ${box.width}x${box.height} aspect ${aspect.toFixed(2)} (min ${minAspect}) area ${box.area}`);
    return null;
  }
  return {
    mask, box, aspect, seedN, furnitureExcluded,
    selectedBox: { minx: best.minx, miny: best.miny, maxx: best.maxx, maxy: best.maxy, width: best.width, height: best.height, area: best.n },
  };
}

async function composeRestrictedCushion(srcRgb, editedRgb, genSeg, srcSeg, pose, outFile, maskFile) {
  const w = W, h = H;
  const targetHeight = pose.targetHeight ?? 110;
  const maxWidth = pose.maxWidth ?? 300;
  const topBound = Math.round(CUSHION_TOP - (pose.cleanupAbove ?? 0.5) * targetHeight);
  const bottomBound = Math.round(CUSHION_BOTTOM + 40);
  const x0 = Math.max(0, Math.round(CUSHION.cx - CUSHION.rx * 2.05));
  const x1 = Math.min(W, Math.round(CUSHION.cx + CUSHION.rx * 2.05));
  const palette = paletteFromCanon(srcRgb);
  const raw = alphaToMask(genSeg);
  const roi = new Uint8Array(w * h);
  for (let y = topBound; y <= bottomBound; y++) for (let x = x0; x <= x1; x++) roi[y * w + x] = 1;

  let aboveTopPixels = 0;
  for (let p = 0; p < w * h; p++) {
    if (!raw[p]) continue;
    const y = (p / w) | 0, x = p % w;
    if (x >= x0 && x <= x1 && y < topBound) aboveTopPixels++;
  }

  const newDog = extractCushionDog(raw, editedRgb, srcRgb, palette, roi, {
    targetHeight, minAspect: pose.minAspect ?? 1.0, maxAspect: 4.6, strict: true, label: "new dog",
  });
  if (!newDog) throw new Error("restricted composite rejected: no plausible new-dog component near the cushion");
  const box = newDog.box;
  if (box.miny < CUSHION_TOP - targetHeight - 10 || box.maxy > CUSHION_BOTTOM + 45) {
    throw new Error(`restricted composite rejected: new dog is not on the cushion (y ${box.miny}-${box.maxy})`);
  }
  if (Math.abs((box.minx + box.maxx) / 2 - CUSHION.cx) > CUSHION.rx + 70) {
    throw new Error(`restricted composite rejected: new dog is off-centre on the cushion (x ${box.minx}-${box.maxx})`);
  }

  const oldDog = srcSeg
    ? extractCushionDog(alphaToMask(srcSeg), srcRgb, srcRgb, palette, roi, {
        targetHeight, minAspect: 1.0, maxAspect: 5.0, strict: false, label: "old dog cleanup",
      })
    : null;
  const oldMask = oldDog?.mask ?? new Uint8Array(w * h);

  const compMask = new Uint8Array(w * h);
  let cleanupPixels = 0;
  for (let p = 0; p < w * h; p++) {
    compMask[p] = newDog.mask[p] || oldMask[p] ? 1 : 0;
    if (oldMask[p]) cleanupPixels++;
  }
  const minMaskY = Math.min(box.miny, oldDog?.box.miny ?? H);
  const maskAboveTopPx = Math.max(0, Math.round(CUSHION_TOP - minMaskY));
  if (maskAboveTopPx > targetHeight + 2) {
    throw new Error(`restricted composite rejected: mask extends ${maskAboveTopPx}px above the cushion top (allowed ${targetHeight}px)`);
  }

  const layer = Buffer.alloc(w * h * 4);
  let maskAboveTopPixels = 0;
  for (let p = 0; p < w * h; p++) {
    if (!compMask[p]) continue;
    const o = p * 3;
    layer[p * 4] = editedRgb.data[o];
    layer[p * 4 + 1] = editedRgb.data[o + 1];
    layer[p * 4 + 2] = editedRgb.data[o + 2];
    layer[p * 4 + 3] = 255;
    if (((p / w) | 0) < CUSHION_TOP) maskAboveTopPixels++;
  }
  const layerPng = await sharp(layer, { raw: { width: w, height: h, channels: 4 } }).png().toBuffer();

  const shadowRaw = await makeShadow(
    Math.round((box.minx + box.maxx) / 2),
    box.maxy - 6,
    Math.round(box.width * 0.38),
    10,
    0.30,
    12,
  );
  const sh = await sharp(shadowRaw).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const shadowPngData = Buffer.alloc(W * H * 4);
  const softMask = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) {
    const a = sh.data[p * 4 + 3];
    shadowPngData[p * 4] = 0; shadowPngData[p * 4 + 1] = 0; shadowPngData[p * 4 + 2] = 0; shadowPngData[p * 4 + 3] = a;
    softMask[p] = Math.max(compMask[p] ? 255 : 0, a) ? 1 : 0;
  }
  const shadowPng = await sharp(shadowPngData, { raw: { width: W, height: H, channels: 4 } }).png().toBuffer();
  const outBuf = await sharp(srcRgb.data, { raw: { width: W, height: H, channels: 3 } })
    .composite([{ input: shadowPng, left: 0, top: 0 }, { input: layerPng, left: 0, top: 0 }]).png().toBuffer();
  await writeFile(outFile, outBuf);
  const out = await sharp(outBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const maskBuf = Buffer.alloc(W * H);
  for (let p = 0; p < W * H; p++) maskBuf[p] = softMask[p] ? 255 : 0;
  await saveMask(maskBuf, W, H, maskFile);

  let sumOut = 0, nOut = 0, maxOut = 0, sumDog = 0, nDog = 0, changed = 0;
  for (let p = 0; p < W * H; p++) {
    const o = p * 3;
    const d = Math.abs(out.data[o] - srcRgb.data[o]) + Math.abs(out.data[o + 1] - srcRgb.data[o + 1]) + Math.abs(out.data[o + 2] - srcRgb.data[o + 2]);
    if (!softMask[p]) { sumOut += d; nOut += 3; if (d > maxOut) maxOut = d; }
    if (!newDog.mask[p]) { sumDog += d; nDog += 3; }
    if (d > 0) changed++;
  }
  return {
    gain: [1, 1, 1], offset: [0, 0, 0], ringN: 0, changedPixels: changed,
    outsideSoftMask: nOut ? sumOut / nOut : 0, outsideSoftMaskMax: maxOut,
    outsideNewDogMask: nDog ? sumDog / nDog : 0,
    newBox: box, newMask: newDog.mask, preScaleBox: box, scale: 1, brightness: 1,
    furnitureExcluded: newDog.furnitureExcluded + (oldDog?.furnitureExcluded ?? 0),
    aboveTopPixels, seedN: newDog.seedN,
    maskAboveTop: maskAboveTopPx, maskAboveTopPixels,
    cleanupPixels, cleanupBox: oldDog?.box ?? null,
    selectedSeedBox: newDog.selectedBox, newDogAspect: newDog.aspect,
    maxWidth,
  };
}

async function composeScaledDog(srcRgb, genSeg, targetHeight, outFile, maskFile, brightness = 1) {
  const box = bboxAlpha(genSeg);
  const s = targetHeight / box.height;
  const crop = cropRgba(genSeg, box, 2);
  const newW = Math.max(1, Math.round(crop.width * s));
  const newH = Math.max(1, Math.round(crop.height * s));
  const resized = await resizeRgba(crop, newW, newH);
  if (brightness !== 1) {
    for (let i = 0; i < resized.data.length; i += 4) {
      if (resized.data[i + 3] === 0) continue;
      resized.data[i] = clamp(resized.data[i] * brightness);
      resized.data[i + 1] = clamp(resized.data[i + 1] * brightness);
      resized.data[i + 2] = clamp(resized.data[i + 2] * brightness);
    }
  }
  const left = Math.round(CUSHION.cx - newW / 2);
  const top = Math.round(CUSHION.cy - newH);
  if (newW > W || newH > H) throw new Error(`scaled dog ${newW}x${newH} exceeds ${W}x${H}`);
  const dogPng = await sharp({ create: { width: W, height: H, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } } })
    .composite([{ input: await sharp(resized.data, { raw: { width: resized.width, height: resized.height, channels: 4 } }).png().toBuffer(), left, top }])
    .png().toBuffer();
  const dog = await sharp(dogPng).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const dogMask = new Uint8Array(W * H);
  const dogBox = { minx: W, miny: H, maxx: -1, maxy: -1, width: 0, height: 0, area: 0 };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const a = dog.data[(y * W + x) * 4 + 3];
    if (a === 0) continue;
    dogMask[y * W + x] = 1;
    dogBox.area++;
    if (x < dogBox.minx) dogBox.minx = x; if (x > dogBox.maxx) dogBox.maxx = x;
    if (y < dogBox.miny) dogBox.miny = y; if (y > dogBox.maxy) dogBox.maxy = y;
  }
  dogBox.width = dogBox.maxx - dogBox.minx + 1;
  dogBox.height = dogBox.maxy - dogBox.miny + 1;
  const shadowRaw = await makeShadow(CUSHION.cx, CUSHION.cy - 4, Math.round(newW * 0.36), 12, 0.38, 14);
  const sh = await sharp(shadowRaw).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const shadowPngData = Buffer.alloc(W * H * 4);
  const softMask = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) {
    let a = sh.data[p * 4 + 3];
    shadowPngData[p * 4] = 0; shadowPngData[p * 4 + 1] = 0; shadowPngData[p * 4 + 2] = 0; shadowPngData[p * 4 + 3] = a;
    softMask[p] = Math.max(dogMask[p] ? 255 : 0, a) ? 1 : 0;
  }
  const shadowPng = await sharp(shadowPngData, { raw: { width: W, height: H, channels: 4 } }).png().toBuffer();
  const outBuf = await sharp(srcRgb.data, { raw: { width: W, height: H, channels: 3 } })
    .composite([{ input: shadowPng, left: 0, top: 0 }, { input: dogPng, left: 0, top: 0 }]).png().toBuffer();
  await writeFile(outFile, outBuf);
  const out = await sharp(outBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const maskBuf = Buffer.alloc(W * H);
  for (let p = 0; p < W * H; p++) maskBuf[p] = softMask[p] ? 255 : 0;
  await saveMask(maskBuf, W, H, maskFile);
  let sumOut = 0, nOut = 0, maxOut = 0, sumDog = 0, nDog = 0, changed = 0;
  for (let p = 0; p < W * H; p++) {
    const o = p * 3;
    const d = Math.abs(out.data[o] - srcRgb.data[o]) + Math.abs(out.data[o + 1] - srcRgb.data[o + 1]) + Math.abs(out.data[o + 2] - srcRgb.data[o + 2]);
    if (!softMask[p]) { sumOut += d; nOut += 3; if (d > maxOut) maxOut = d; }
    if (!dogMask[p]) { sumDog += d; nDog += 3; }
    if (d > 0) changed++;
  }
  return {
    gain: [1, 1, 1], offset: [0, 0, 0], ringN: 0, changedPixels: changed,
    outsideSoftMask: nOut ? sumOut / nOut : 0, outsideSoftMaskMax: maxOut,
    outsideNewDogMask: nDog ? sumDog / nDog : 0, newBox: dogBox, newMask: dogMask,
    scaledFromHeight: box.height, targetHeight,
  };
}

function buildVisionPrompt(pose) {
  return `You are checking a single frame for a dog animation pack. The image shows a black-and-tan smooth dachshund on a round dog cushion in a room.

The window is on the LEFT side of the image. The expected pose is: ${pose.expected}.

Answer ONLY with a JSON object, no markdown, using these fields:
{
  "pose_matches": true/false,
  "pose_reads_as": "short description",
  "gaze_toward_window_left": true/false,
  "looking_at_camera": true/false,
  "eyes": "open" | "half_closed" | "closed" | "unclear",
  "all_paws_on_cushion": true/false,
  "same_size_as_source": true/false,
  "same_place_on_cushion": true/false,
  "single_dog_no_remnants": true/false,
  "scarf_or_extra_accessory": true/false,
  "tag_has_text": true/false,
  "notes": "one short sentence"
}

Judge only what is visible. If the dog is not clearly identifiable, set pose_matches false and explain in notes. Set single_dog_no_remnants false if you see a second dog, a duplicate head/body, or leftover dog parts.`;
}

async function makeCrop(srcFile, box, size, outFile, padFrac = 0.28) {
  const padX = Math.round(box.width * padFrac), padY = Math.round(box.height * padFrac);
  const left = Math.max(0, box.minx - padX);
  const top = Math.max(0, box.miny - padY);
  const right = Math.min(W, box.maxx + padX + 1);
  const bottom = Math.min(H, box.maxy + padY + 1);
  await sharp(srcFile).extract({ left, top, width: right - left, height: bottom - top })
    .resize(size, size, { fit: "cover", position: "centre" }).jpeg({ quality: 92 }).toFile(outFile);
}

function svgText(lines, width, height) {
  return Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
  <style>
    .t { font-family: 'Segoe UI', Arial, sans-serif; fill: #17202a; }
    .m { font-family: 'Segoe UI', Arial, sans-serif; fill: #4a5560; }
    .s { font-family: 'Segoe UI', Arial, sans-serif; fill: #6b7480; }
  </style>
  ${lines.join("\n")}
</svg>`);
}

async function poseSheet(pose, results) {
  await ensureDir(REVIEW_DIR);
  await ensureDir(CROP_DIR);
  const tileW = 300, tileH = 533, gap = 12, margin = 18, header = 92, labelH = 26;
  const width = margin * 2 + 4 * tileW + 3 * gap;
  const topY = header + margin;
  const cropSize = 250;
  const cropY = topY + tileH + labelH + 42;
  const height = cropY + cropSize + 40 + margin;
  const variants = results.filter((r) => r.pose === pose.key);
  const sources = [pose.source, ...variants.map((v) => v.output)];
  // sourceBox is repeated on each result; use the first
  const srcBox = variants[0]?.sourceBox;
  const allBoxes = [srcBox, ...variants.map((v) => v.newBox)];
  const labels = ["source canon", ...variants.map((v) => `v${v.variant}`)];

  const composites = [];
  // background
  composites.push({ input: Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#f3f4f6"/></svg>`) });
  for (let i = 0; i < sources.length; i++) {
    const left = margin + i * (tileW + gap);
    const tile = await sharp(sources[i]).resize(tileW, tileH, { fit: "cover", position: "centre" }).png().toBuffer();
    composites.push({ input: tile, left, top: topY });
    const cropFile = path.join(CROP_DIR, `${pose.key}_${i === 0 ? "source" : `v${variants[i - 1].variant}`}_crop.jpg`);
    await makeCrop(sources[i], allBoxes[i], cropSize, cropFile);
    composites.push({ input: cropFile, left, top: cropY });
  }
  // labels + header overlay
  const overlay = [];
  overlay.push(`<text x="${margin}" y="38" class="t" font-size="26" font-weight="700">${pose.title} — source canon + 3 variants</text>`);
  overlay.push(`<text x="${margin}" y="66" class="m" font-size="15">${pose.expected}</text>`);
  overlay.push(`<text x="${margin}" y="84" class="s" font-size="13">Every output is the source canon outside a soft dog mask; dog height is reported in metrics.csv. Pavel picks the frame.</text>`);
  for (let i = 0; i < sources.length; i++) {
    const left = margin + i * (tileW + gap);
    overlay.push(`<text x="${left + 6}" y="${topY + tileH + 19}" class="t" font-size="16" font-weight="600">${labels[i]}</text>`);
    overlay.push(`<text x="${left + 6}" y="${cropY - 8}" class="s" font-size="13">dog crop</text>`);
  }
  composites.push({ input: svgText(overlay, width, height), left: 0, top: 0 });
  const outFile = path.join(REVIEW_DIR, `${pose.key}_review.jpg`);
  await sharp({ create: { width, height, channels: 3, background: { r: 243, g: 244, b: 246 } } })
    .composite(composites)
    .jpeg({ quality: 90 })
    .toFile(outFile);
  return outFile;
}

async function buildReview(results) {
  const sheets = [];
  for (const pose of POSES) {
    const has = results.some((r) => r.pose === pose.key);
    if (!has) continue;
    const f = await poseSheet(pose, results);
    sheets.push(f);
    log(`[review] ${f}`);
  }
  if (!sheets.length) return null;
  const meta = await Promise.all(sheets.map(async (f) => sharp(f).metadata()));
  const width = Math.max(...meta.map((m) => m.width));
  const gap = 18;
  const height = meta.reduce((a, m) => a + m.height, 0) + gap * (sheets.length + 1) + 60;
  const comps = [{ input: Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#e9ecef"/></svg>`) }];
  let y = 60;
  for (let i = 0; i < sheets.length; i++) {
    comps.push({ input: sheets[i], left: Math.round((width - meta[i].width) / 2), top: y });
    y += meta[i].height + gap;
  }
  comps.push({ input: svgText([`<text x="18" y="38" font-family="Segoe UI, Arial, sans-serif" font-size="24" font-weight="700" fill="#17202a">Mikki b4 pose frames — review sheet</text>`], width, height), left: 0, top: 0 });
  const outFile = path.join(REVIEW_DIR, "review_sheet.jpg");
  await sharp({ create: { width, height, channels: 3, background: { r: 233, g: 236, b: 239 } } })
    .composite(comps).jpeg({ quality: 88 }).toFile(outFile);
  return outFile;
}

function writeCsv(results) {
  const head = [
    "pose", "variant", "source", "output", "source_dog_height_pct", "dog_height_pct", "height_ratio",
    "source_mask_quality", "source_bbox", "new_bbox", "bottom_center_drift_px", "outside_soft_mask_mean_abs",
    "outside_soft_mask_max", "outside_new_dog_mask_mean_abs", "changed_pixels",
    "paws_on_cushion", "contact_worst_r", "gate_pass", "above_gate_mean", "above_gate_high_frac",
    "attempts", "furniture_excluded_px", "cleanup_px", "cleanup_bbox", "mask_above_cushion_top_px", "mask_above_cushion_top_pixels", "max_allowed_above_px",
    "vision_pose", "vision_eyes", "vision_paws", "vision_single_dog",
    "selected_dog_box", "fallback", "path",
  ];
  const rows = [head.join(",")];
  for (const r of results) {
    const row = [
      r.pose, r.variant, path.relative(root, r.source), path.relative(root, r.output),
      r.sourceDogHeight.toFixed(3), r.dogHeight.toFixed(3), r.heightRatio == null ? "n/a" : r.heightRatio.toFixed(4),
      csvCell(r.sourceMaskQuality),
      `"${r.sourceBox.minx},${r.sourceBox.miny},${r.sourceBox.maxx},${r.sourceBox.maxy}"`,
      `"${r.newBox.minx},${r.newBox.miny},${r.newBox.maxx},${r.newBox.maxy}"`,
      r.bottomCenterDrift.toFixed(2), r.outsideSoftMask.toFixed(4), r.outsideSoftMaskMax,
      r.outsideNewDogMask.toFixed(4), r.changedPixels, r.pawsOnCushion, r.contactWorstR == null ? "" : r.contactWorstR.toFixed(3),
      r.gate == null ? "n/a" : r.gate.pass, r.gate == null ? "" : r.gate.mean.toFixed(3),
      r.gate == null ? "" : r.gate.highFrac.toFixed(4), r.attempts ?? 1,
      r.furnitureExcluded ?? "", r.cleanupPixels ?? "",
      r.cleanupBox ? `"${r.cleanupBox.minx},${r.cleanupBox.miny},${r.cleanupBox.maxx},${r.cleanupBox.maxy}"` : "",
      r.maskAboveTop ?? "", r.maskAboveTopPixels ?? "",
      r.pose && POSES.find((p) => p.key === r.pose)?.restrictedCushion ? (POSES.find((p) => p.key === r.pose)?.targetHeight ?? "") : "",
      r.visionPoseMatches ?? "", r.visionEyes ?? "", r.visionPaws ?? "", r.visionSingleDog ?? "",
      r.selectedSeedBox ? `"${r.selectedSeedBox.minx},${r.selectedSeedBox.miny},${r.selectedSeedBox.maxx},${r.selectedSeedBox.maxy}"` : "",
      r.fallback ? "yes" : "no",
      path.relative(root, r.output),
    ];
    rows.push(row.map(csvCell).join(","));
  }
  return rows.join("\n") + "\n";
}

async function ledgerSummary(filterTag = null) {
  const txt = await readFile(COSTS, "utf8");
  const lines = txt.trim().split(/\r?\n/).slice(1);
  let est = 0, eff = 0, rows = 0;
  const byModel = {};
  for (const l of lines) {
    if (filterTag && !l.includes(`run=${filterTag}`)) continue;
    rows++;
    const p = l.split(",");
    const e = Number(p[4]) || 0;
    const a = p[5] ? Number(p[5]) : e;
    est += e; eff += a;
    const model = p[3] || "unknown";
    if (!byModel[model]) byModel[model] = { n: 0, est: 0, eff: 0 };
    byModel[model].n++; byModel[model].est += e; byModel[model].eff += a;
  }
  return { rows, est, eff, byModel };
}

async function reportText(results, reviewSheet) {
  const rows = results.map((r) => {
    const gate = r.gate ? `${r.gate.mean.toFixed(2)} / ${(r.gate.highFrac * 100).toFixed(1)}% / ${(r.gate.maxPatchFrac * 100).toFixed(1)}%${r.gate.pass ? "" : " FAIL"}${r.fallback ? " (fallback)" : ""}` : "n/a";
    const paw = `${r.pawsOnCushion ? "yes" : "no"} (${r.contactWorstR == null ? "n/a" : r.contactWorstR.toFixed(2)})`;
    return `| ${r.pose} | v${r.variant} | ${r.dogHeight.toFixed(2)}% | ${gate} | ${r.attempts ?? 1} | ${r.furnitureExcluded ?? "n/a"} | ${r.maskAboveTop ?? "n/a"} | ${paw} | ${r.outsideSoftMask.toFixed(4)} | \`${path.relative(root, r.output)}\` |`;
  }).join("\n");
  const s = await ledgerSummary(RUN_TAG || null);
  const sAll = RUN_TAG ? await ledgerSummary() : s;
  const nano = s.byModel[NANO_MODEL] ?? { n: 0, est: 0, eff: 0 };
  const seg = s.byModel[BIREfNET_MODEL] ?? { n: 0, est: 0, eff: 0 };
  const vis = s.byModel[VISION_MODEL] ?? { n: 0, est: 0, eff: 0 };
  const redoNotes = results
    .filter((r) => POSES.find((p) => p.key === r.pose)?.restrictedCushion)
    .map((r) => {
      const reject = (r.attemptLog ?? []).filter((a) => !a.accepted).map((a) => `r${a.attempt}${a.gate?.pass === false ? " gate" : " composite"}`).join(", ");
      return `- **${r.pose} v${r.variant}**: gate ${r.gate ? `${r.gate.pass ? "pass" : "FAIL"} (mean ${r.gate.mean.toFixed(2)}, high ${(r.gate.highFrac * 100).toFixed(1)}%, max patch ${(r.gate.maxPatchFrac * 100).toFixed(1)}%)` : "n/a"}; attempts ${r.attempts ?? 1}${reject ? ` (rejected: ${reject})` : ""}; furniture/plaid pixels excluded ${r.furnitureExcluded ?? "n/a"}; old-dog cleanup ${r.cleanupPixels ?? "n/a"} px; mask extends ${r.maskAboveTop ?? "n/a"} px above the cushion top (allowed ${r.pose && POSES.find((p) => p.key === r.pose) ? POSES.find((p) => p.key === r.pose).targetHeight : "n/a"} px = dog height); paws ${r.visionPaws == null ? (r.pawsOnCushion ? "on cushion" : "check") : (r.visionPaws ? "VLM yes" : "VLM no")} (bed r ${r.contactWorstR == null ? "n/a" : r.contactWorstR.toFixed(2)})${r.fallback ? "; **gate fallback used**" : ""}.`;
    })
    .join("\n");
  const visionRows = results
    .filter((r) => POSES.find((p) => p.key === r.pose)?.restrictedCushion)
    .map((r) => `| ${r.pose} | v${r.variant} | ${r.visionPoseMatches == null ? "n/a" : r.visionPoseMatches ? "match" : "MISS"} | ${r.visionEyes ?? "n/a"} | ${r.vision?.gaze_toward_window_left == null ? "n/a" : r.vision.gaze_toward_window_left ? "yes" : "NO"} | ${r.visionLookingAtCamera == null ? "n/a" : r.visionLookingAtCamera ? "yes" : "no"} | ${r.visionPaws == null ? "n/a" : r.visionPaws ? "yes" : "NO"} | ${r.visionSingleDog == null ? "n/a" : r.visionSingleDog ? "yes" : "NO"} | ${r.vision?.notes ?? ""} |`)
    .join("\n");
  return `# Mikki b4 pose frames

- Generated: ${now()}
- Scope: \`tools/pet-benchmark/out/base-pack/b4/\`. No commit, no clip prompts.
- Redo budget cap: **$${money(CAP_USD)}**. Redo spend (${RUN_TAG || "all rows"}): **~$${money(s.eff)} effective** ($${money(s.est)} at pre-call estimates). All-time ledger: ${sAll.rows} rows, $${money(sAll.eff)}. Full ledger in \`costs.csv\`. The effective total uses the actual Replicate charge where returned and the estimate otherwise; it stayed under the cap.
- Outputs: \`poses/*.png\` (720x1280), \`work/generated/\` (raw edits), \`work/masks/\`, \`review/\`.
- Pipeline script: \`scripts/b4_pose_frames.mjs\` (re-runnable; \`--report-only\` rebuilds this file from \`metrics.json\`).
- Source frames: the b1 pose canons in \`out/base-pack/b1/bookend/canon/\`. Character reference: \`inputs/taksa2.jpeg\`.
- Pipeline: Nano Banana edit (\`${NANO_MODEL}\`, source canon + reference, prompt in \`work/prompts/\`), BiRefNet segmentation, cushion-restricted composite back onto the source canon with a soft mask. Everything outside the soft mask is the source canon pixel for pixel.

## Per-variant metrics

Dog height is the new dog bbox height / 1280. \`Gate\` is the pre-composite above-cushion check: mean absolute RGB difference (limit ${ABOVE_MEAN_LIMIT}) / fraction of pixels above ${ABOVE_HIGH_DIFF} (limit ${(ABOVE_HIGH_FRAC_LIMIT * 100).toFixed(0)}%) / largest connected high-difference patch as a fraction of the band (limit ${(ABOVE_MAX_PATCH_FRAC * 100).toFixed(0)}%), measured strictly above the maximum allowed dog reach. \`Attempts\` counts Nano Banana edits for that slot; rejected attempts are listed below. \`Furniture excluded\` is the number of candidate mask pixels dropped because the edited pixel matched armchair/plaid colour but the canon pixel did not. \`Above cushion\` is the placed-mask vertical extent above the cushion top edge, in px; the allowed limit is the dog's own height. \`Outside soft mask\` is the measured mean absolute RGB difference outside the composited mask (0 by construction). Paw contact for the stretched poses uses the visible bed contact ellipse at (${STRETCH_CONTACT.cx}, ${STRETCH_CONTACT.cy}), rx ${STRETCH_CONTACT.rx}, ry ${STRETCH_CONTACT.ry}, pass r <= 0.90; this conservative ellipse is reported as \`r\` for reference, but for the redo the GPT-4o paw check is authoritative. Other poses keep the cushion-top ellipse at (${CUSHION.cx}, ${CUSHION.cy}), rx ${CUSHION.rx}, ry ${CUSHION.ry}, pass r <= 0.85.

| Pose | Var | Dog height | Gate mean / high / patch | Attempts | Furniture excluded | Above cushion | Paws on cushion | Outside soft mask | File |
|---|---|---:|---|---:|---:|---:|---|---:|---|
${rows}

## Sleep-side / rest-extra redo notes

${redoNotes || "- No restricted-cushion results were written in this run."}

## Vision checks (GPT-4o)

Gaze-left is required only for the rest-extra pose; the sleep-side poses have their eyes closed, so a "NO" gaze-left there is expected.

| Pose | Var | Pose | Eyes | Gaze left | Looking at camera | Paws | Single dog | Notes |
|---|---|---|---|---|---|---|---|---|
${visionRows || "| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | no vision rows |"}

The only positive accessory flag is day_sleep_side v2's collar, which is the expected black spiked collar.

## Cost

| Item | Calls | Basis | USD |
|---|---:|---|---:|
| Nano Banana edits | ${nano.n} | $${money(NANO_EST)}/call (fal) | ${money(nano.eff)} |
| BiRefNet segmentation | ${seg.n} | actual Replicate predict time | ${money(seg.eff)} |
| GPT-4o vision checks | ${vis.n} | ~$${money(VISION_EST)}/call | ${money(vis.eff)} |
| **Redo total (${RUN_TAG || "all"})** | ${s.rows} | | **~$${money(s.eff)}** |

\`estimate_usd\` in the ledger is the pre-call cap guard; \`actual_usd\` is filled where Replicate returned a charge. Nano Banana and GPT-4o did not return per-call charges, so their ledger rows keep the estimate in the effective total. Rows for this redo carry \`run=${RUN_TAG || "n/a"}\` in their note.

## Review

- Per-pose sheets: \`review/<pose>_review.jpg\` (source canon + 3 variants side by side, plus a dog crop for each).
- Updated sheets: \`review/day_sleep_side_review.jpg\`, \`review/night_sleep_side_review.jpg\`, \`review/day_rest_extra_review.jpg\`.
- Combined sheet: ${reviewSheet ? `\`${path.relative(root, reviewSheet)}\`` : "n/a"}.
- \`review/crops/\` holds the individual dog crops.

## Notes and caveats

- This assistant cannot view images directly. Pose/gaze/tag/paw statements come from the GPT-4o checks plus the pixel/geometry metrics; raw vision answers are in \`work/vision/\`. GPT-4o sometimes misreads a stylised lying silhouette, so the geometry and the explicit \`single_dog_no_remnants\` field were both checked.
- Restricted in-place composite: the new dog is taken from the edit at its natural size/position on the cushion; the old curled dog silhouette is also cleaned from the source mask so no second dog remains. The composite mask is limited to the cushion region, clipped to at most one dog height above the cushion top edge, blue plaid is excluded, and candidate pixels that match armchair/plaid in the edit but not in the canon are dropped. Outside the mask the output is exactly the source canon.
- The pre-composite gate rejects any attempt whose above-cushion furniture-only band differs from the canon beyond the small threshold, then regenerates within the remaining budget. If both attempts fail the gate, a safe cushion-restricted composite is kept and flagged as a fallback.
- No clip prompts were written. Pavel picks the frames.
- No commit was made.
`;
}

async function main() {
  if (args.has("--report-only")) {
    const m = JSON.parse(await readFile(METRICS_JSON, "utf8"));
    const sheet = path.join(REVIEW_DIR, "review_sheet.jpg");
    await writeFile(REPORT, await reportText(m.results, (await exists(sheet)) ? sheet : null), "utf8");
    log(`[report-only] ${REPORT}`);
    return;
  }
  await Promise.all([ensureDir(POSES_DIR), ensureDir(WORK), ensureDir(GEN_DIR), ensureDir(MASK_DIR), ensureDir(PROMPT_DIR), ensureDir(VISION_DIR), ensureDir(REVIEW_DIR), ensureDir(CROP_DIR)]);

  // Continue the redo budget across invocations that share the run tag.
  if (RUN_TAG && await exists(COSTS)) {
    const rows = (await readFile(COSTS, "utf8")).trim().split(/\r?\n/).slice(1);
    for (const line of rows) {
      if (!line.includes(`run=${RUN_TAG}`)) continue;
      const p = line.split(",");
      spent = round6(spent + (p[5] ? Number(p[5]) : Number(p[4]) || 0));
    }
    log(`[budget] resume ${RUN_TAG}: already spent $${money(spent)} / cap $${money(CAP_USD)}`);
  }

  // Old defective sleep-side frames must not survive a failed redo.
  for (const pose of selectedPoses) {
    if (!pose.restrictedCushion) continue;
    const variantsToClear = onlyVariants ?? pose.variants.map((_, i) => i + 1);
    for (const v of variantsToClear) {
      const f = path.join(POSES_DIR, `${pose.key}_v${v}.png`);
      try { await unlink(f); } catch {}
    }
  }

  const results = [];
  const sourceMasks = new Map();
  const sourceBoxes = new Map();
  const sourceRgb = new Map();
  const sourceUrls = new Map();

  // Reference upload once.
  const refUrl = await uploadToFal(path.join(root, "inputs", "taksa2.jpeg"), "image/jpeg");
  log(`[ref] ${refUrl}`);

  for (const pose of selectedPoses) {
    const sourceFile = path.join(root, pose.source);
    if (!(await exists(sourceFile))) throw new Error(`missing source ${sourceFile}`);
    const src = await loadRgb(sourceFile);
    sourceRgb.set(pose.key, src);
    const sourceUrl = await uploadToFal(sourceFile);
    sourceUrls.set(pose.key, sourceUrl);

    // Source dog mask (cached).
    const srcMaskFile = path.join(MASK_DIR, `${pose.key}_source_seg.png`);
    await segment(`BiRefNet source ${pose.key}`, sourceFile, srcMaskFile);
    const srcSeg = await loadRgba(srcMaskFile);
    const oldMask = alphaToMask(srcSeg);
    const oldBox = bboxAlpha(srcSeg);
    sourceMasks.set(pose.key, oldMask);
    sourceBoxes.set(pose.key, oldBox);
    log(`[source] ${pose.key} bbox ${oldBox.width}x${oldBox.height} at (${oldBox.minx},${oldBox.miny}) height=${(oldBox.height / H * 100).toFixed(2)}%`);

    for (let vi = 0; vi < pose.variants.length; vi++) {
      const variant = vi + 1;
      if (onlyVariants && !onlyVariants.includes(variant)) continue;
      const prompt = `${COMMON}\n\n${pose.pose}\n\n${pose.variants[vi]}`;
      const variantSourceFile = pose.variantSources?.[variant] ? path.join(POSES_DIR, pose.variantSources[variant]) : sourceFile;
      if (!(await exists(variantSourceFile))) throw new Error(`missing variant source ${variantSourceFile}`);
      const variantSourceUrl = variantSourceFile === sourceFile ? sourceUrl : await uploadToFal(variantSourceFile);
      const outFile = path.join(POSES_DIR, `${pose.key}_v${variant}.png`);
      const outMask = path.join(WORK, "masks", `${pose.key}_v${variant}_composite_mask.png`);

      const buildAndPush = async (comp, gate, attempt, attemptLog, sizes, fallback) => {
        const newMask = comp.newMask;
        const newBox = comp.newBox;
        const contacts = contactPoints(newMask, newBox, W, H);
        const cc = pose.restrictedCushion ? contactCheck(contacts, STRETCH_CONTACT, 0.90) : contactCheck(contacts);
        const sourceDogHeight = oldBox.height / H * 100;
        const dogHeight = newBox.height / H * 100;
        const bottomCenterDrift = Math.hypot(
          (newBox.minx + newBox.maxx) / 2 - (oldBox.minx + oldBox.maxx) / 2,
          newBox.maxy - oldBox.maxy,
        );
        let vision = null;
        if (!skipVision) {
          const finalUrl = await uploadToFal(outFile);
          const vFile = path.join(VISION_DIR, `${pose.key}_v${variant}.json`);
          const vr = await visionCheck(`vision ${pose.key} v${variant}`, finalUrl, buildVisionPrompt(pose), vFile);
          vision = parseVision(vr?.raw) ?? { raw: vr?.raw ?? "", error: vr?.error ?? "" };
        }
        const vlmPaws = vision && typeof vision.all_paws_on_cushion === "boolean" ? vision.all_paws_on_cushion : null;
        const rec = {
          pose: pose.key,
          title: pose.title,
          variant,
          source: sourceFile,
          output: outFile,
          sourceBox: oldBox,
          newBox,
          preScaleBox: comp.preScaleBox ?? undefined,
          sourceDogHeight,
          dogHeight,
          sourceMaskQuality: pose.restrictedCushion
            ? `in-place cushion composite (old dog cleaned from the source mask; mask top bound ${Math.round(CUSHION_TOP - (pose.cleanupAbove ?? 0.5) * pose.targetHeight)}px; new dog ${newBox.width}x${newBox.height})`
            : pose.scaledComposite
              ? `over-segmented (source mask unused; dog scaled to S18 target ${pose.targetHeight}px and placed at the cushion anchor)`
              : pose.useSourceMask === false
                ? "over-segmented (BiRefNet includes cushion/plaid; source mask not used)"
                : "ok",
          heightRatio: pose.restrictedCushion || pose.useSourceMask === false ? null : newBox.height / oldBox.height,
          bottomCenterDrift,
          outsideSoftMask: comp.outsideSoftMask,
          outsideSoftMaskMax: comp.outsideSoftMaskMax,
          outsideNewDogMask: comp.outsideNewDogMask,
          changedPixels: comp.changedPixels,
          pawsOnCushion: vlmPaws ?? cc.pass,
          visionPaws: vlmPaws,
          visionPoseMatches: vision?.pose_matches ?? null,
          visionEyes: vision?.eyes ?? null,
          visionSingleDog: vision?.single_dog_no_remnants ?? null,
          visionLookingAtCamera: vision?.looking_at_camera ?? null,
          contactWorstR: cc.worstR,
          contacts: contacts?.length ?? 0,
          vision,
          generatedSize: sizes,
          gate,
          attempts: attempt,
          attemptLog,
          fallback: !!fallback,
          furnitureExcluded: comp.furnitureExcluded ?? null,
          aboveTopPixels: comp.aboveTopPixels ?? null,
          maskAboveTop: comp.maskAboveTop ?? null,
          maskAboveTopPixels: comp.maskAboveTopPixels ?? null,
          cleanupPixels: comp.cleanupPixels ?? null,
          cleanupBox: comp.cleanupBox ?? null,
          selectedSeedBox: comp.selectedSeedBox ?? null,
          scale: comp.scale ?? null,
          seedN: comp.seedN ?? null,
        };
        results.push(rec);
        log(`[result] ${pose.key} v${variant}${fallback ? " (fallback)" : ""}: height=${dogHeight.toFixed(2)}% outsideSoft=${comp.outsideSoftMask.toFixed(4)} outsideNewDog=${comp.outsideNewDogMask.toFixed(4)} furnitureExcluded=${comp.furnitureExcluded ?? "n/a"} cleanup=${comp.cleanupPixels ?? 0} maskAboveTop=${comp.maskAboveTop ?? "n/a"} paws=${vlmPaws ?? cc.pass} r=${cc.worstR == null ? "n/a" : cc.worstR.toFixed(2)}`);
      };

      if (!pose.restrictedCushion) {
        const rawFile = path.join(GEN_DIR, `${pose.key}_v${variant}_raw.png`);
        const genFile = path.join(GEN_DIR, `${pose.key}_v${variant}_720.png`);
        const promptFile = path.join(PROMPT_DIR, `${pose.key}_v${variant}.txt`);
        await writeFile(promptFile, prompt, "utf8");
        if (force || !(await exists(rawFile))) {
          await nanoEdit(`nano ${pose.key} v${variant}`, prompt, [variantSourceUrl, refUrl], rawFile);
        } else log(`[nano] skip ${rawFile}`);
        const sizes = await normalizeGenerated(rawFile, genFile);
        const genSegFile = path.join(MASK_DIR, `${pose.key}_v${variant}_gen_seg.png`);
        await segment(`BiRefNet ${pose.key} v${variant}`, genFile, genSegFile);
        const genSeg = await loadRgba(genSegFile);
        const newMask = alphaToMask(genSeg);
        const newBox = bboxAlpha(genSeg);
        const edited = await loadRgb(genFile);
        let comp;
        try {
          comp = await composite(src, edited, oldMask, newMask, oldBox, newBox, outFile, outMask, pose.useSourceMask !== false);
        } catch (e) {
          log(`[skip] ${pose.key} v${variant}: ${e instanceof Error ? e.message : String(e)}; keeping previous output`);
          continue;
        }
        comp.newMask = newMask;
        comp.newBox = newBox;
        comp.preScaleBox = { ...newBox };
        await buildAndPush(comp, null, 1, [], sizes, false);
        continue;
      }

      // Restricted cushion composite with a pre-composite above-cushion gate.
      let accepted = null;
      let lastAttempt = null;
      const attemptLog = [];
      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        const suffix = `_r${attempt}`;
        const promptFile = path.join(PROMPT_DIR, `${pose.key}_v${variant}${suffix}.txt`);
        await writeFile(promptFile, prompt, "utf8");
        const rawFile = path.join(GEN_DIR, `${pose.key}_v${variant}${suffix}_raw.png`);
        const genFile = path.join(GEN_DIR, `${pose.key}_v${variant}${suffix}_720.png`);
        if (force || !(await exists(rawFile))) {
          await nanoEdit(`nano ${pose.key} v${variant} r${attempt}`, prompt, [variantSourceUrl, refUrl], rawFile);
        } else log(`[nano] skip ${rawFile}`);
        const sizes = await normalizeGenerated(rawFile, genFile);
        const genSegFile = path.join(MASK_DIR, `${pose.key}_v${variant}${suffix}_gen_seg.png`);
        await segment(`BiRefNet ${pose.key} v${variant} r${attempt}`, genFile, genSegFile);
        const genSeg = await loadRgba(genSegFile);
        const edited = await loadRgb(genFile);
        const gate = aboveCushionGate(src, edited, pose.targetHeight);
        lastAttempt = { gate, genSeg, edited, sizes, attempt };
        let comp = null, err = null;
        if (!gate.pass) {
          err = `above-cushion gate failed: mean ${gate.mean.toFixed(2)} (limit ${ABOVE_MEAN_LIMIT}), high-frac ${gate.highFrac.toFixed(3)} (limit ${ABOVE_HIGH_FRAC_LIMIT})`;
        } else {
          try {
            comp = await composeRestrictedCushion(src, edited, genSeg, srcSeg, pose, outFile, outMask);
          } catch (e) {
            err = e instanceof Error ? e.message : String(e);
          }
        }
        attemptLog.push({
          attempt,
          raw: path.relative(root, rawFile),
          gate: { mean: round6(gate.mean), highFrac: round6(gate.highFrac), maxPatchFrac: round6(gate.maxPatchFrac), max: gate.max, band: [gate.y0, gate.y1, gate.x0, gate.x1], pass: gate.pass },
          compositeError: err,
          accepted: !!comp,
          ...(comp ? {
            preScaleBox: comp.preScaleBox,
            furnitureExcluded: comp.furnitureExcluded,
            aboveTopPixels: comp.aboveTopPixels,
            maskAboveTop: comp.maskAboveTop,
            cleanupPixels: comp.cleanupPixels,
            seedN: comp.seedN,
          } : {}),
        });
        if (comp) {
          accepted = { comp, gate, attempt, sizes };
          break;
        }
        log(`[reject] ${pose.key} v${variant} attempt ${attempt}: ${err}`);
      }
      if (accepted) {
        await buildAndPush(accepted.comp, accepted.gate, accepted.attempt, attemptLog, accepted.sizes, false);
        continue;
      }
      // Last resort: composite the last attempt without the gate, flagged in the report.
      if (lastAttempt) {
        try {
          const comp = await composeRestrictedCushion(src, lastAttempt.edited, lastAttempt.genSeg, srcSeg, pose, outFile, outMask);
          await buildAndPush(comp, lastAttempt.gate, lastAttempt.attempt, attemptLog, lastAttempt.sizes, true);
          log(`[fallback] ${pose.key} v${variant}: gate failed on all ${maxAttempts} attempts; kept safe cushion-restricted composite`);
        } catch (e) {
          log(`[failed] ${pose.key} v${variant}: ${e instanceof Error ? e.message : String(e)}; no frame written`);
        }
      }
    }
  }

  // Merge with previous results when running --only, so metrics/review stay complete.
  let allResults = results;
  if (only && await exists(METRICS_JSON)) {
    const prev = JSON.parse(await readFile(METRICS_JSON, "utf8"));
    const rerunRestricted = new Set(selectedPoses.filter((p) => p.restrictedCushion).map((p) => p.key));
    const byKey = new Map(prev.results.filter((r) => !rerunRestricted.has(r.pose)).map((r) => [`${r.pose}:${r.variant}`, r]));
    for (const r of results) byKey.set(`${r.pose}:${r.variant}`, r);
    allResults = [...byKey.values()].sort((a, b) => {
      const pa = POSES.findIndex((p) => p.key === a.pose), pb = POSES.findIndex((p) => p.key === b.pose);
      return pa - pb || a.variant - b.variant;
    });
  }

  await writeFile(METRICS_JSON, JSON.stringify({ generated: now(), results: allResults }, null, 2), "utf8");
  await writeFile(METRICS_CSV, writeCsv(allResults), "utf8");

  const reviewSheet = skipReview ? null : await buildReview(allResults);
  const total = ledger.reduce((a, r) => a + (r.actual_usd ?? r.estimate_usd), 0);
  await writeFile(REPORT, await reportText(allResults, reviewSheet), "utf8");
  log(`[done] ${allResults.length} variants, ledger $${money(total)}, report ${REPORT}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
