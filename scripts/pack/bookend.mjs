#!/usr/bin/env node
/**
 * Canon bookends for PawScreen clips.
 *
 * For every base pose, canon = per-pixel median of the first and last frames of
 * all raw clips that start or end on that base. Each clip gets a 4-frame ramp:
 *   frame 1 = canon, 2 = 3/4 canon, 3 = 1/2 canon, 4 = 1/4 canon
 *   frame n-3 = 1/4 canon, n-2 = 1/2, n-1 = 3/4, n = canon
 * Nothing else is changed: no registration, colour normalisation, background
 * lock, trim, or frame interpolation.
 *
 * Usage:
 *   node scripts/pack/bookend.mjs --manifest <file> --out <dir> [options]
 *
 * Manifest (paths relative to the manifest file):
 * {
 *   "canvas": { "width": 720, "height": 1280, "fps": 24 },
 *   "clips": [
 *     { "id": "clip_a", "file": "../clips/clip_a.mp4",
 *       "start": "day_standing", "end": "day_sitting",
 *       "entryPoints": [42, 84] }
 *   ],
 *   "chains": [
 *     { "id": "chain_v1", "clips": ["clip_a", "clip_b"], "cycles": 3 }
 *   ]
 * }
 *
 * entryPoints is optional: extra forced keyframes at exactly those frame
 * indices (0-based). H.264 is otherwise encoded with a single keyframe at
 * frame 0 (-g 9999, -sc_threshold 0), so the clip's last frame is a P/B-frame
 * and the pre-seam step is not inflated by a second I-frame.
 *
 * Options:
 *   --manifest <file>        Required input manifest.
 *   --out <dir>              Required output folder.
 *   --baseline <dir>         Earlier run to compare against (default:
 *                            sibling folder "bookend" when present).
 *   --canon <dir>            Reuse canon PNGs from an earlier run instead of
 *                            rebuilding them from this manifest's endpoints.
 *   --mix-canon              With --canon: reuse existing PNGs, build the
 *                            missing bases from this manifest, and copy the
 *                            reused PNGs into <out>/canon so the output folder
 *                            holds the combined canon set.
 *   --compare-metrics <csv>  Raw seam table to compare against (default:
 *                            <out>/../metrics.csv when present).
 *   --dog-box x0,y0,x1,y1    Dog box (default: 30,660,450,1200).
 *   --crf <n>                x264 CRF (default: 18).
 *   --preset <name>          x264 preset (default: slow).
 *   --gain                   Apply one constant per-clip canon gain before the ramps.
 *   --dezoom                 Register each clip back to its start canon (ECC affine) before gain and ramps.
 *   --keep-frames            Keep decoded PNG frames under <out>/work.
 *   --no-chains              Do not build chain files.
 *   --help                   Show this help.
 */
import { spawn } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import {
  access, copyFile, mkdir, readFile, readdir, rm, writeFile,
} from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import sharp from "sharp";
// Frames are decoded, warped, gain-corrected and blended in place at the same
// paths. Disable the libvips operation cache so every read sees the current
// file instead of the pre-warp image.
sharp.cache(false);
import {
  affineScale as eccAffineScale,
  dilate as eccDilate,
  distanceToSeed as eccDistanceToSeed,
  fitAffineEcc,
  gray as eccGray,
  validMaskForAffine,
  warpRgb as eccWarpRgb,
} from "../lib_ecc.mjs";
import {
  applyGainMap, buildGainMap, buildGlassMask, buildHardExcludeMask, buildMotionMask,
  divideCanonByGainMap, meanMapOverMask,
} from "./lightmap_gain.mjs";

const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobePath = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return null;
  }
})();

const DEFAULT_CANVAS = { width: 720, height: 1280, fps: 24 };
const DEFAULT_DOG_BOX = [30, 660, 450, 1200];
const DEFAULT_CRF = 18;
const DEFAULT_PRESET = "slow";
const RAMP_FRAMES = 4;
const GLASS_MASK_PATH = path.resolve(process.cwd(), "out/packs/mikki_room_v2/grade/window_mask.png");
let GLASS_MASK = null;

async function loadGlassMask(width, height) {
  const raw = await sharp(GLASS_MASK_PATH).greyscale().raw().toBuffer();
  if (raw.length !== width * height) throw new Error(`window mask ${raw.length} bytes, expected ${width * height}`);
  return buildGlassMask({ width, height, rawMask: raw, threshold: 127, dilateRadius: 8, bottomY: 960, rect: { x0: 0, y0: 560, x1: 190, y1: 960 } });
}

const HELP = `Usage: node scripts/pack/bookend.mjs --manifest <file> --out <dir> [options]

Builds canon bookends per base pose and encodes H.264 720x1280 24 fps clips.
Canon frames are saved as PNG. No registration, colour work, background lock,
trim, or frame interpolation is applied.

Options:
  --manifest <file>        Input manifest (required)
  --out <dir>              Output folder (required)
  --baseline <dir>         Earlier run to compare against (default: sibling "bookend")
  --canon <dir>            Reuse canon PNGs from an earlier run
  --mix-canon              Reuse existing canon, build missing, copy reused PNGs to <out>/canon
  --compare-metrics <csv>  Raw seam table to compare against
  --dog-box x0,y0,x1,y1    Dog box (default: 30,660,450,1200)
  --crf <n>                x264 CRF (default: 18)
  --preset <name>          x264 preset (default: slow)
  --gain                   Apply one constant per-clip canon gain before the ramps
  --dezoom                 Register each clip back to its start canon before gain and ramps
  --no-hump-fix            Skip the final-4-frame / head block correction (before/after only)
  --keep-frames            Keep decoded PNG frames under <out>/work
  --no-chains              Skip chain files
  --help                   Show this help

H.264 uses a single keyframe at frame 0 (-g 9999, -sc_threshold 0); optional
"entryPoints" in the manifest force extra keyframes at exact frame indices.
`;

function parseArgs(argv) {
  const opts = {
    manifest: null,
    out: null,
    baseline: null,
    canon: null,
    mixCanon: false,
    compareMetrics: null,
    dogBox: DEFAULT_DOG_BOX,
    crf: DEFAULT_CRF,
    preset: DEFAULT_PRESET,
    gain: false,
    dezoom: false,
    humpFix: true,
    keepFrames: false,
    chains: true,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--manifest") opts.manifest = argv[++i];
    else if (arg === "--out") opts.out = argv[++i];
    else if (arg === "--baseline") opts.baseline = argv[++i];
    else if (arg === "--canon") opts.canon = argv[++i];
    else if (arg === "--mix-canon") opts.mixCanon = true;
    else if (arg === "--compare-metrics") opts.compareMetrics = argv[++i];
    else if (arg === "--dog-box") {
      const box = String(argv[++i] || "").split(",").map((value) => Number(value.trim()));
      if (box.length !== 4 || box.some((value) => !Number.isFinite(value))) {
        throw new Error("--dog-box expects x0,y0,x1,y1");
      }
      opts.dogBox = box;
    } else if (arg === "--crf") opts.crf = Number(argv[++i]);
    else if (arg === "--preset") opts.preset = String(argv[++i] || DEFAULT_PRESET);
    else if (arg === "--gain") opts.gain = true;
    else if (arg === "--dezoom") opts.dezoom = true;
    else if (arg === "--no-hump-fix") opts.humpFix = false;
    else if (arg === "--keep-frames") opts.keepFrames = true;
    else if (arg === "--no-chains") opts.chains = false;
    else throw new Error(`Unknown option: ${arg}`);
  }
  if (!opts.help) {
    if (!opts.manifest) throw new Error("--manifest is required");
    if (!opts.out) throw new Error("--out is required");
    if (opts.mixCanon && !opts.canon) throw new Error("--mix-canon requires --canon");
    if (!Number.isFinite(opts.crf) || opts.crf < 0) throw new Error("--crf must be a number");
  }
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

function runProcess(bin, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });
}

async function probeFrameTypes(file) {
  const types = [];
  if (ffprobePath) {
    const { code, stdout, stderr } = await runProcess(ffprobePath, [
      "-v", "error", "-select_streams", "v:0",
      "-show_entries", "frame=pict_type", "-of", "csv=p=0",
      file,
    ]);
    if (code !== 0) throw new Error(`ffprobe exited ${code}: ${stderr.slice(-1200)}`);
    for (const line of stdout.split(/\r?\n/)) {
      const value = line.trim().replace(/,$/, "");
      if (value === "I" || value === "P" || value === "B") types.push(value);
      else if (value) types.push(value);
    }
  } else {
    const { output } = await runFfmpeg([
      "-hide_banner", "-loglevel", "info",
      "-i", file, "-map", "0:v:0", "-vf", "showinfo", "-f", "null", "-",
    ]);
    for (const line of output.split(/\r?\n/)) {
      if (!/showinfo/.test(line) || !/\bn:\s*\d+/.test(line)) continue;
      const match = line.match(/\btype:([IPB])/);
      if (match) types.push(match[1]);
    }
  }
  const keyframes = [];
  const counts = { I: 0, P: 0, B: 0 };
  types.forEach((type, index) => {
    counts[type] = (counts[type] ?? 0) + 1;
    if (type === "I") keyframes.push(index);
  });
  return {
    source: ffprobePath ? "ffprobe" : "ffmpeg-showinfo",
    frames: types.length,
    counts,
    keyframes,
  };
}

function parseVideoInfo(output) {
  const durationMatch = output.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);
  const streamMatch = output.match(/Video:.*?(\d{2,5})x(\d{2,5})/);
  const fpsMatch = output.match(/(\d+(?:\.\d+)?)\s*fps/);
  const duration = durationMatch
    ? Number(durationMatch[1]) * 3600 + Number(durationMatch[2]) * 60 + Number(durationMatch[3])
    : 0;
  return {
    duration,
    fps: fpsMatch ? Number(fpsMatch[1]) : DEFAULT_CANVAS.fps,
    width: streamMatch ? Number(streamMatch[1]) : DEFAULT_CANVAS.width,
    height: streamMatch ? Number(streamMatch[2]) : DEFAULT_CANVAS.height,
  };
}

async function probeInfo(file) {
  const { output } = await runFfmpeg(["-hide_banner", "-i", file], { allowFail: true });
  const parsed = parseVideoInfo(output);
  const { output: countOutput } = await runFfmpeg(
    ["-hide_banner", "-i", file, "-map", "0:v:0", "-f", "null", "-"],
    { allowFail: true },
  );
  const matches = [...countOutput.matchAll(/frame=\s*(\d+)/g)];
  const frames = matches.length
    ? Number(matches[matches.length - 1][1])
    : Math.max(1, Math.round(parsed.duration * parsed.fps));
  return { ...parsed, frames };
}

async function extractFrame(file, index, outFile) {
  await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", file,
    "-vf", `select=eq(n\\,${index})`,
    "-vsync", "0", "-frames:v", "1",
    outFile,
  ]);
  if (!existsSync(outFile)) throw new Error(`cannot extract frame ${index} of ${file}`);
}

async function decodeFrames(file, dir) {
  await rm(dir, { recursive: true, force: true });
  await mkdir(dir, { recursive: true });
  await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", file,
    "-vsync", "0", "-start_number", "0",
    path.join(dir, "f%04d.png"),
  ]);
  const names = (await readdir(dir))
    .filter((name) => /^f\d+\.png$/.test(name))
    .sort((a, b) => a.localeCompare(b));
  return names.map((name) => path.join(dir, name));
}

async function readRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.channels !== 3) throw new Error(`${file}: expected 3 channels, got ${info.channels}`);
  return { data, width: info.width, height: info.height };
}

async function writePng(data, width, height, file) {
  await sharp(data, { raw: { width, height, channels: 3 } })
    .png({ compressionLevel: 6 })
    .toFile(file);
}

function medianOfBuffers(buffers, width, height) {
  const count = buffers.length;
  if (count === 0) throw new Error("no endpoint frames for canon");
  const length = width * height * 3;
  const out = Buffer.alloc(length);
  const values = new Uint8Array(count);
  for (let i = 0; i < length; i += 1) {
    for (let k = 0; k < count; k += 1) values[k] = buffers[k][i];
    for (let a = 1; a < count; a += 1) {
      const value = values[a];
      let b = a - 1;
      while (b >= 0 && values[b] > value) {
        values[b + 1] = values[b];
        b -= 1;
      }
      values[b + 1] = value;
    }
    out[i] = count % 2
      ? values[(count - 1) >> 1]
      : Math.round((values[count / 2 - 1] + values[count / 2]) / 2);
  }
  return out;
}

function roundToEven(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

// The static background is spatially smooth, so plain rounding of a ramp blend
// rounds a whole region in the same direction and shifts its mean by up to half
// a level. Diffuse the rounding error per channel so the blended region mean is
// exact while each pixel stays within half a level of the exact value.
function blendFrame(original, canon, canonWeight) {
  if (canonWeight >= 1) return Buffer.from(canon);
  if (canonWeight <= 0) return Buffer.from(original);
  const out = Buffer.alloc(original.length);
  for (let c = 0; c < 3; c += 1) {
    let carry = 0;
    for (let i = c; i < original.length; i += 3) {
      const exact = canon[i] * canonWeight + original[i] * (1 - canonWeight) + carry;
      const rounded = Math.round(exact);
      out[i] = rounded;
      carry = exact - rounded;
    }
  }
  return out;
}

function divideCanon(canon, gain) {
  const out = Buffer.from(canon);
  for (let i = 0; i < out.length; i += 3) {
    out[i] = Math.max(0, Math.min(255, Math.round(out[i] / gain[0])));
    out[i + 1] = Math.max(0, Math.min(255, Math.round(out[i + 1] / gain[1])));
    out[i + 2] = Math.max(0, Math.min(255, Math.round(out[i + 2] / gain[2])));
  }
  return out;
}

function applyEdgeFill(warped, fill, invalid, distToInvalid, correction = null) {
  for (let p = 0; p < invalid.length; p += 1) {
    let weight = 0;
    if (invalid[p]) weight = 1;
    else if (distToInvalid[p] <= 3) weight = Math.max(0, (3 - distToInvalid[p]) / 2);
    if (weight <= 0) continue;
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      const add = correction ? correction[o + c] : 0;
      warped[o + c] = Math.round(warped[o + c] * (1 - weight) + (fill[o + c] + add) * weight);
    }
  }
}

const BORDER_BAND = 12;
const BORDER_SMOOTH = 20;
const BORDER_FEATHER = 3;

function smoothProfile(values, present, length, radius) {
  const pref = new Float64Array(length + 1);
  const prefN = new Float64Array(length + 1);
  for (let i = 0; i < length; i += 1) {
    pref[i + 1] = pref[i] + values[i];
    prefN[i + 1] = prefN[i] + (present[i] ? 1 : 0);
  }
  const out = new Float64Array(length);
  for (let i = 0; i < length; i += 1) {
    const a = Math.max(0, i - radius);
    const b = Math.min(length - 1, i + radius);
    const n = prefN[b + 1] - prefN[a];
    out[i] = n > 0 ? (pref[b + 1] - pref[a]) / n : 0;
  }
  let last = null;
  for (let i = 0; i < length; i += 1) {
    if (present[i]) last = out[i];
    else if (last !== null) out[i] = last;
  }
  last = null;
  for (let i = length - 1; i >= 0; i -= 1) {
    if (present[i]) last = out[i];
    else if (last !== null) out[i] = last;
  }
  return out;
}

let borderCorrectionCache = null;
function buildBorderCorrection(warped, canon, valid, width, height) {
  const n = width * height;
  if (!borderCorrectionCache || borderCorrectionCache.length !== n * 3) {
    borderCorrectionCache = new Float32Array(n * 3);
  } else {
    borderCorrectionCache.fill(0);
  }
  const topY = new Int32Array(width).fill(height);
  const bottomY = new Int32Array(width).fill(-1);
  const leftX = new Int32Array(height).fill(width);
  const rightX = new Int32Array(height).fill(-1);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (!valid[y * width + x]) continue;
      if (topY[x] === height) topY[x] = y;
      bottomY[x] = y;
      if (leftX[y] === width) leftX[y] = x;
      rightX[y] = x;
    }
  }

  const profiles = {};
  const makeProfiles = (length, seed) => ({
    r: new Float64Array(length), g: new Float64Array(length), b: new Float64Array(length),
    n: new Uint8Array(length), seed,
  });

  // Top and bottom: average the content/canon difference over a 40 px deep band
  // for each column, then smooth along the boundary.
  const top = makeProfiles(width);
  const bottom = makeProfiles(width);
  for (let x = 0; x < width; x += 1) {
    const t0 = topY[x];
    if (t0 < height) {
      let sr = 0, sg = 0, sb = 0, c = 0;
      for (let y = t0; y < Math.min(height, t0 + BORDER_BAND); y += 1) {
        const o = (y * width + x) * 3;
        sr += warped[o] - canon[o];
        sg += warped[o + 1] - canon[o + 1];
        sb += warped[o + 2] - canon[o + 2];
        c += 1;
      }
      if (c) { top.r[x] = sr / c; top.g[x] = sg / c; top.b[x] = sb / c; top.n[x] = 1; }
    }
    const b0 = bottomY[x];
    if (b0 >= 0) {
      let sr = 0, sg = 0, sb = 0, c = 0;
      for (let y = Math.max(0, b0 - BORDER_BAND + 1); y <= b0; y += 1) {
        const o = (y * width + x) * 3;
        sr += warped[o] - canon[o];
        sg += warped[o + 1] - canon[o + 1];
        sb += warped[o + 2] - canon[o + 2];
        c += 1;
      }
      if (c) { bottom.r[x] = sr / c; bottom.g[x] = sg / c; bottom.b[x] = sb / c; bottom.n[x] = 1; }
    }
  }

  // Left and right: same idea per row.
  const left = makeProfiles(height);
  const right = makeProfiles(height);
  for (let y = 0; y < height; y += 1) {
    const l0 = leftX[y];
    if (l0 < width) {
      let sr = 0, sg = 0, sb = 0, c = 0;
      for (let x = l0; x < Math.min(width, l0 + BORDER_BAND); x += 1) {
        const o = (y * width + x) * 3;
        sr += warped[o] - canon[o];
        sg += warped[o + 1] - canon[o + 1];
        sb += warped[o + 2] - canon[o + 2];
        c += 1;
      }
      if (c) { left.r[y] = sr / c; left.g[y] = sg / c; left.b[y] = sb / c; left.n[y] = 1; }
    }
    const r0 = rightX[y];
    if (r0 >= 0) {
      let sr = 0, sg = 0, sb = 0, c = 0;
      for (let x = Math.max(0, r0 - BORDER_BAND + 1); x <= r0; x += 1) {
        const o = (y * width + x) * 3;
        sr += warped[o] - canon[o];
        sg += warped[o + 1] - canon[o + 1];
        sb += warped[o + 2] - canon[o + 2];
        c += 1;
      }
      if (c) { right.r[y] = sr / c; right.g[y] = sg / c; right.b[y] = sb / c; right.n[y] = 1; }
    }
  }

  for (const side of [top, bottom, left, right]) {
    side.sr = smoothProfile(side.r, side.n, side.r.length, BORDER_SMOOTH);
    side.sg = smoothProfile(side.g, side.n, side.g.length, BORDER_SMOOTH);
    side.sb = smoothProfile(side.b, side.n, side.b.length, BORDER_SMOOTH);
  }
  profiles.top = top; profiles.bottom = bottom; profiles.left = left; profiles.right = right;

  const correction = borderCorrectionCache;
  const choose = (x, y) => {
    let best = null;
    let bestDist = Infinity;
    if (topY[x] < height && y < topY[x]) { const d = topY[x] - y; if (d < bestDist) { bestDist = d; best = { p: top, i: x }; } }
    if (bottomY[x] >= 0 && y > bottomY[x]) { const d = y - bottomY[x]; if (d < bestDist) { bestDist = d; best = { p: bottom, i: x }; } }
    if (leftX[y] < width && x < leftX[y]) { const d = leftX[y] - x; if (d < bestDist) { bestDist = d; best = { p: left, i: y }; } }
    if (rightX[y] >= 0 && x > rightX[y]) { const d = x - rightX[y]; if (d < bestDist) { bestDist = d; best = { p: right, i: y }; } }
    if (best) return best;
    // Feather inside the valid area: use the nearest boundary when within 3 px.
    if (topY[x] < height && y - topY[x] <= BORDER_FEATHER) return { p: top, i: x };
    if (bottomY[x] >= 0 && bottomY[x] - y <= BORDER_FEATHER) return { p: bottom, i: x };
    if (leftX[y] < width && x - leftX[y] <= BORDER_FEATHER) return { p: left, i: y };
    if (rightX[y] >= 0 && rightX[y] - x <= BORDER_FEATHER) return { p: right, i: y };
    return null;
  };
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      if (valid[p] && !(topY[x] < height && y - topY[x] <= BORDER_FEATHER)
        && !(bottomY[x] >= 0 && bottomY[x] - y <= BORDER_FEATHER)
        && !(leftX[y] < width && x - leftX[y] <= BORDER_FEATHER)
        && !(rightX[y] >= 0 && rightX[y] - x <= BORDER_FEATHER)) continue;
      const pick = choose(x, y);
      if (!pick) continue;
      const o = p * 3;
      correction[o] = pick.p.sr[pick.i];
      correction[o + 1] = pick.p.sg[pick.i];
      correction[o + 2] = pick.p.sb[pick.i];
    }
  }
  return correction;
}

async function calibrateFillOffset({ calibFrame, startCanon, mapAverage, fillMask, width, height, crf, preset, workDir, id }) {
  const png = path.join(workDir, `calib_${id}.png`);
  const mp4 = path.join(workDir, `calib_${id}.mp4`);
  const dec = path.join(workDir, `calib_${id}_dec.png`);
  await writePng(calibFrame, width, height, png);
  const filter = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p";
  await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", png,
    "-vf", filter,
    "-c:v", "libx264",
    "-preset", preset,
    "-crf", String(crf),
    "-pix_fmt", "yuv420p",
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
    "-frames:v", "1",
    mp4,
  ]);
  await runFfmpeg(["-y", "-hide_banner", "-loglevel", "error", "-i", mp4, "-frames:v", "1", dec]);
  const decoded = await readRgb(dec);
  const sums = [0, 0, 0];
  let samples = 0;
  for (let p = 0; p < fillMask.length; p += 1) {
    if (!fillMask[p]) continue;
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) sums[c] += startCanon[o + c] - decoded.data[o + c];
    samples += 1;
  }
  const offset = sums.map((sum, c) => (samples ? Number((sum / samples / mapAverage[c]).toFixed(4)) : 0));
  return { offset, samples };
}

function gainFilter(gain) {
  return `lutrgb=r='clip(val*${gain[0]},0,255)':g='clip(val*${gain[1]},0,255)':b='clip(val*${gain[2]},0,255)'`;
}

function buildDezoomMask(width, height, dogBox) {
  const [x0, y0, x1, y1] = dogBox;
  const mask = new Uint8Array(width * height);
  for (let y = 140; y < height - 40; y += 1) {
    for (let x = 5; x < width - 5; x += 1) {
      if (x >= x0 - 30 && x < x1 + 30 && y >= y0 - 30 && y < y1 + 30) continue;
      mask[y * width + x] = 1;
    }
  }
  return mask;
}

// Rule 23: constant per-clip low-frequency gain map over the static room.
async function computeLightMap({ frameCount, startCanon, endCanon, width, height, readAt, extraExclude = null, dogBox }) {
  const indices = gainSampleIndices(frameCount);
  if (!indices.length) return { map: null, summary: null, samples: 0, excludedPixels: 0 };
  const frames = [];
  for (const index of indices) {
    const rgb = await readAt(index);
    frames.push(rgb?.data ?? rgb);
  }
  const hardMask = buildHardExcludeMask({ width, height, dogBox, extraMask: extraExclude });
  const motionMask = buildMotionMask({ width, height, bodyFrames: frames });
  let excludedPixels = 0;
  for (let p = 0; p < hardMask.length; p += 1) if (hardMask[p] || motionMask[p]) excludedPixels += 1;
  const info = buildGainMap({
    width, height, canonStart: startCanon, canonEnd: endCanon ?? startCanon,
    bodyFrames: frames, excludeMask: hardMask, motionMask,
    glassMask: GLASS_MASK, glassFeatherSigma: 2,
  });
  return { map: info.data, summary: info.summary, samples: indices.length, excludedPixels };
}

async function computeClipGain(files, frameCount, canon, width, height, readRgb, opts = {}) {
  const first = 4;
  const last = frameCount - 5;
  if (last < first) return { gain: [1, 1, 1], samples: 0, canon: null, body: null, excludedPixels: 0 };
  const count = Math.min(13, last - first + 1);
  const indices = [...new Set(Array.from({ length: count }, (_, i) => first + Math.round((i * (last - first)) / Math.max(1, count - 1))))];
  const pixels = [];
  const exclude = opts.excludeMask ?? null;
  let excludedPixels = 0;
  for (let y = 0; y < Math.min(340, height); y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      if (((p % 7) !== 0)) continue;
      if (exclude && exclude[p]) { excludedPixels += 1; continue; }
      pixels.push(p);
    }
  }
  for (let y = 380; y < Math.min(1050, height); y += 1) {
    for (let x = 0; x < Math.min(25, width); x += 1) {
      const p = y * width + x;
      if (((p % 7) !== 0)) continue;
      if (exclude && exclude[p]) { excludedPixels += 1; continue; }
      pixels.push(p);
    }
  }
  const n = pixels.length;
  const values = [new Float32Array(n * indices.length), new Float32Array(n * indices.length), new Float32Array(n * indices.length)];
  for (let i = 0; i < indices.length; i += 1) {
    const rgb = opts.readAt ? await opts.readAt(indices[i]) : await readRgb(files[indices[i]]);
    for (let j = 0; j < n; j += 1) {
      const o = pixels[j] * 3;
      values[0][i * n + j] = rgb.data[o];
      values[1][i * n + j] = rgb.data[o + 1];
      values[2][i * n + j] = rgb.data[o + 2];
    }
  }
  const canonSum = [0, 0, 0];
  const bodySum = [0, 0, 0];
  const temp = new Array(indices.length);
  for (let j = 0; j < n; j += 1) {
    const o = pixels[j] * 3;
    for (let c = 0; c < 3; c += 1) {
      for (let i = 0; i < indices.length; i += 1) temp[i] = values[c][i * n + j];
      temp.sort((a, b) => a - b);
      const mid = temp.length >> 1;
      const med = temp.length % 2 ? temp[mid] : (temp[mid - 1] + temp[mid]) / 2;
      canonSum[c] += canon[o + c];
      bodySum[c] += med;
    }
  }
  const gain = [0, 0, 0].map((_, c) => {
    const ratio = canonSum[c] / Math.max(1, bodySum[c]);
    return Number(Math.max(0.8, Math.min(1.25, ratio)).toFixed(6));
  });
  return {
    gain,
    samples: indices.length,
    excludedPixels,
    canon: canonSum.map((s) => Number((s / Math.max(1, n)).toFixed(3))),
    body: bodySum.map((s) => Number((s / Math.max(1, n)).toFixed(3))),
  };
}

function gainSampleIndices(frameCount) {
  const first = 4;
  const last = frameCount - 5;
  if (last < first) return [];
  const count = Math.min(13, last - first + 1);
  return [...new Set(Array.from({ length: count }, (_, i) => first + Math.round((i * (last - first)) / Math.max(1, count - 1))))];
}

function staticBackgroundPixels(width, height, excludeMask) {
  const pixels = [];
  for (let y = 0; y < Math.min(340, height); y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      if (((p % 7) !== 0)) continue;
      if (excludeMask && excludeMask[p]) continue;
      pixels.push(p);
    }
  }
  for (let y = 380; y < Math.min(1050, height); y += 1) {
    for (let x = 0; x < Math.min(25, width); x += 1) {
      const p = y * width + x;
      if (((p % 7) !== 0)) continue;
      if (excludeMask && excludeMask[p]) continue;
      pixels.push(p);
    }
  }
  return pixels;
}

function blockFrameLevels(bufferList, pixels) {
  return bufferList.map((data) => {
    const sums = [0, 0, 0];
    for (const p of pixels) {
      const o = p * 3;
      sums[0] += data[o];
      sums[1] += data[o + 1];
      sums[2] += data[o + 2];
    }
    return sums.map((sum) => sum / Math.max(1, pixels.length));
  });
}

function channelFactor(target, source) {
  return target.map((value, c) => {
    const ratio = value / Math.max(1e-6, source[c]);
    return Number(Math.max(0.8, Math.min(1.25, ratio)).toFixed(6));
  });
}

// Seedance brightens the first frames and the final latent block. The blend
// puts each ramp frame on the body -> canon straight line when the raw frame's
// static background equals the body frame it ramps from. Measure that
// background once per ramp frame and return a per-frame, per-channel gain;
// the gain is whole-frame and only the 8 ramp frames are touched.
async function computeRampFactors({ frameCount, pixels, readData }) {
  const bodyIdx = gainSampleIndices(frameCount);
  if (bodyIdx.length === 0 || pixels.length === 0) {
    return { headIndices: [], tailIndices: [], headFactors: [], tailFactors: [] };
  }
  const headIndices = [];
  for (let i = 0; i < RAMP_FRAMES; i += 1) if (i < frameCount) headIndices.push(i);
  const tailIndices = [];
  for (let k = 0; k < RAMP_FRAMES; k += 1) {
    const index = frameCount - RAMP_FRAMES + k;
    if (index >= 0) tailIndices.push(index);
  }
  const indices = [...new Set([...bodyIdx, ...headIndices, ...tailIndices])].sort((a, b) => a - b);
  const cache = new Map();
  for (const index of indices) cache.set(index, await readData(index));
  const levels = new Map();
  for (const index of indices) levels.set(index, blockFrameLevels([cache.get(index)], pixels)[0]);
  const headBodyIndex = bodyIdx[0];
  const tailBodyIndex = bodyIdx[bodyIdx.length - 1];
  const headTarget = levels.get(headBodyIndex);
  const tailTarget = levels.get(tailBodyIndex);
  if (process.env.DEBUG_RAMP) {
    const fmt = (value) => value.map((v) => v.toFixed(2)).join(",");
    console.log(`DEBUG head body ${headBodyIndex} ${fmt(headTarget)} | ` + headIndices.map((index) => `${index}:${fmt(levels.get(index))}`).join(" "));
    console.log(`DEBUG tail body ${tailBodyIndex} ${fmt(tailTarget)} | ` + tailIndices.map((index) => `${index}:${fmt(levels.get(index))}`).join(" "));
  }
  return {
    headIndices,
    tailIndices,
    headFactors: headIndices.map((index) => channelFactor(headTarget, levels.get(index))),
    tailFactors: tailIndices.map((index) => channelFactor(tailTarget, levels.get(index))),
    headTarget: headTarget.map((value) => Number(value.toFixed(4))),
    tailTarget: tailTarget.map((value) => Number(value.toFixed(4))),
    headBodyIndex,
    tailBodyIndex,
  };
}

async function applyFrameFactor(file, factor, width, height) {
  if (factor.every((value) => Math.abs(value - 1) < 1e-9)) return;
  const rgb = await readRgb(file);
  const data = Buffer.from(rgb.data);
  for (let o = 0; o < data.length; o += 3) {
    for (let c = 0; c < 3; c += 1) {
      data[o + c] = Math.max(0, Math.min(255, roundToEven(data[o + c] * factor[c])));
    }
  }
  await writePng(data, width, height, file);
}

async function encodeClip({
  framesDir, outFile, width, height, fps, crf, preset, needsScale, entryPoints = [], gain = null,
}) {
  const filters = [];
  if (gain) filters.push(gainFilter(gain));
  if (needsScale) filters.push(`scale=${width}:${height}:flags=lanczos`);
  filters.push("scale=out_color_matrix=bt709:out_range=tv");
  filters.push("format=yuv420p");
  const filter = filters.join(",");
  const keyframes = [...new Set([0, ...entryPoints])].sort((a, b) => a - b);
  const args = [
    "-y", "-hide_banner", "-loglevel", "error",
    "-framerate", String(fps),
    "-start_number", "0",
    "-i", path.join(framesDir, "f%04d.png"),
    "-vf", filter,
    "-c:v", "libx264",
    "-preset", preset,
    "-crf", String(crf),
    "-g", "9999",
    "-sc_threshold", "0",
  ];
  if (keyframes.length > 1) {
    args.push("-force_key_frames", `expr:${keyframes.map((index) => `eq(n,${index})`).join("+")}`);
  }
  args.push(
    "-pix_fmt", "yuv420p",
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
    "-movflags", "+faststart",
    "-an",
    outFile,
  );
  await runFfmpeg(args);
}

async function dogBoxDiffs(file, dogBox) {
  const [x0, y0, x1, y1] = dogBox;
  const width = x1 - x0;
  const height = y1 - y0;
  if (width <= 0 || height <= 0) throw new Error("invalid dog box");
  const { buffer } = await runFfmpegBuffer([
    "-v", "error",
    "-i", file,
    "-vf", `crop=${width}:${height}:${x0}:${y0}`,
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  const frameSize = width * height * 3;
  const frames = Math.floor(buffer.length / frameSize);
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

function baseNameNoExt(filePath) {
  return path.basename(filePath, path.extname(filePath));
}

function safeName(value) {
  return String(value).replace(/[^A-Za-z0-9._-]+/g, "_");
}

async function exists(filePath) {
  try {
    await access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function loadManifest(manifestPath, canvasOverride) {
  const absolute = path.resolve(manifestPath);
  const raw = JSON.parse(await readFile(absolute, "utf8"));
  const baseDir = path.dirname(absolute);
  const canvas = { ...DEFAULT_CANVAS, ...(raw.canvas || {}), ...(canvasOverride || {}) };
  if (canvas.width % 2 || canvas.height % 2) throw new Error("canvas width/height must be even");
  if (!Array.isArray(raw.clips) || raw.clips.length === 0) throw new Error("manifest needs a non-empty clips array");

  const clips = [];
  for (let index = 0; index < raw.clips.length; index += 1) {
    const item = raw.clips[index];
    if (!item || typeof item.file !== "string") throw new Error(`clips[${index}] needs a file`);
    if (!item.start || !item.end) throw new Error(`clips[${index}] needs start and end base ids`);
    let file = path.isAbsolute(item.file) ? item.file : path.resolve(baseDir, item.file);
    if (!existsSync(file)) file = path.resolve(item.file);
    if (!existsSync(file)) throw new Error(`cannot find clip file: ${item.file}`);
    const id = String(item.id || baseNameNoExt(item.file));
    if (clips.some((clip) => clip.id === id)) throw new Error(`duplicate clip id: ${id}`);
    let entryPoints = [];
    if (item.entryPoints !== undefined) {
      if (!Array.isArray(item.entryPoints)) throw new Error(`${id}: entryPoints must be an array of frame indices`);
      for (const value of item.entryPoints) {
        if (!Number.isInteger(value) || value < 0) {
          throw new Error(`${id}: entryPoints must be non-negative integers, got ${value}`);
        }
      }
      entryPoints = [...new Set(item.entryPoints)].sort((a, b) => a - b);
    }
    clips.push({
      id,
      file,
      originalFile: item.file,
      start: String(item.start),
      end: String(item.end),
      entryPoints,
    });
  }

  const chainsRaw = raw.chains;
  const chainList = Array.isArray(chainsRaw)
    ? chainsRaw
    : chainsRaw && typeof chainsRaw === "object"
      ? Object.entries(chainsRaw).map(([id, list]) => ({ id, clips: list }))
      : [];
  const chains = chainList.map((chain, index) => ({
    id: String(chain.id || `chain_${index + 1}`),
    clips: (chain.clips || chain.sequence || []).map((id) => baseNameNoExt(String(id))),
    cycles: Math.max(1, Number(chain.cycles || 1)),
  }));
  const ids = new Set(clips.map((clip) => clip.id));
  for (const chain of chains) {
    if (!chain.clips.length) throw new Error(`chain ${chain.id} has no clips`);
    for (const id of chain.clips) {
      if (!ids.has(id)) throw new Error(`chain ${chain.id} references unknown clip: ${id}`);
    }
  }
  return { path: absolute, canvas, clips, chains, raw };
}

function parseCsv(text) {
  const lines = text.replace(/^\uFEFF/, "").trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const header = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    const row = {};
    header.forEach((key, index) => { row[key] = values[index] ?? ""; });
    return row;
  });
}

function number(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function fmt(value, digits = 3) {
  return Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}

async function buildChain(chain, clipById, outDir, workDir, canvas, crf, preset) {
  const listFile = path.join(workDir, `chain_${safeName(chain.id)}.txt`);
  const outFile = path.join(outDir, `${safeName(chain.id)}.mp4`);
  const lines = [];
  let expectedFrames = 0;
  for (let cycle = 0; cycle < chain.cycles; cycle += 1) {
    for (const id of chain.clips) {
      const clip = clipById.get(id);
      if (!clip) throw new Error(`chain ${chain.id}: missing ${id}`);
      lines.push(`file '${clip.outFile.replace(/\\/g, "/").replace(/'/g, "'\\''")}'`);
      expectedFrames += clip.frames;
    }
  }
  await writeFile(listFile, `${lines.join("\n")}\n`, "utf8");
  let result = await runFfmpeg([
    "-y", "-hide_banner", "-loglevel", "error",
    "-f", "concat", "-safe", "0", "-i", listFile,
    "-c", "copy", "-movflags", "+faststart", "-an", outFile,
  ], { allowFail: true });
  let reencoded = false;
  if (result.code !== 0) {
    reencoded = true;
    await runFfmpeg([
      "-y", "-hide_banner", "-loglevel", "error",
      "-f", "concat", "-safe", "0", "-i", listFile,
      "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv,format=yuv420p",
      "-c:v", "libx264", "-preset", preset, "-crf", String(crf),
      "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
      "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
      "-color_range", "tv",
      "-movflags", "+faststart", "-an", outFile,
    ]);
  }
  const info = await probeInfo(outFile);
  return {
    id: chain.id,
    file: outFile,
    clips: chain.clips,
    cycles: chain.cycles,
    expectedFrames,
    frames: info.frames,
    streamCopy: !reencoded,
  };
}

async function measureBaseline(dir, canvas, dogBox, tempDir) {
  const manifestPath = path.join(dir, "manifest.json");
  if (!existsSync(manifestPath)) throw new Error(`baseline has no manifest.json: ${dir}`);
  const raw = JSON.parse(await readFile(manifestPath, "utf8"));
  if (!Array.isArray(raw.clips) || !raw.clips.length) {
    throw new Error(`baseline manifest has no clips: ${manifestPath}`);
  }
  await rm(tempDir, { recursive: true, force: true });
  await mkdir(tempDir, { recursive: true });
  const clips = [];
  for (const item of raw.clips) {
    const outFile = path.resolve(dir, item.output || path.join("clips", `${item.id}.mp4`));
    if (!existsSync(outFile)) throw new Error(`baseline clip missing: ${outFile}`);
    const first = path.join(tempDir, `${safeName(item.id)}_first.png`);
    const last = path.join(tempDir, `${safeName(item.id)}_last.png`);
    await extractFrame(outFile, 0, first);
    const probedFrames = item.frames || (await probeInfo(outFile)).frames;
    await extractFrame(outFile, Math.max(0, probedFrames - 1), last);
    const firstRgb = await readRgb(first);
    const lastRgb = await readRgb(last);
    const { frames, diffs } = await dogBoxDiffs(outFile, dogBox);
    const frameTypes = await probeFrameTypes(outFile);
    const sizeKB = Math.round((statSync(outFile).size / 1024) * 10) / 10;
    clips.push({
      id: item.id,
      start: item.start,
      end: item.end,
      file: outFile,
      frames,
      sizeKB,
      medianDiff: median(diffs),
      preSeam: frames >= 2 ? diffs[frames - 2] : null,
      frameTypes,
      firstRgb: firstRgb.data,
      lastRgb: lastRgb.data,
    });
    console.log(`  baseline ${item.id}: ${frames} frames, ${sizeKB} KB, I-frames [${frameTypes.keyframes.join(", ")}]`);
  }
  const seamPairs = [];
  for (const a of clips) {
    for (const b of clips) {
      if (a.end !== b.start) continue;
      const metrics = maeMetrics(a.lastRgb, b.firstRgb, canvas.width, canvas.height, dogBox);
      seamPairs.push({
        base: a.end,
        from: a.id,
        to: b.id,
        dog: metrics.dog,
        full: metrics.full,
        bg: metrics.bg,
      });
    }
  }
  await rm(tempDir, { recursive: true, force: true });
  return { dir, clips, seamPairs };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    process.stdout.write(HELP);
    return;
  }
  const outDir = path.resolve(opts.out);
  const canvas = { ...DEFAULT_CANVAS };
  const manifest = await loadManifest(opts.manifest, canvas);
  Object.assign(canvas, manifest.canvas);
  const clips = manifest.clips;
  if (opts.gain) {
    if (!existsSync(GLASS_MASK_PATH)) throw new Error(`missing window mask ${GLASS_MASK_PATH}`);
    GLASS_MASK = await loadGlassMask(canvas.width, canvas.height);
    let glassPixels = 0;
    for (let p = 0; p < GLASS_MASK.length; p += 1) if (GLASS_MASK[p]) glassPixels += 1;
    console.log(`Window glass mask ${glassPixels} px (dilated 4 px)`);
  }

  const clipsDir = path.join(outDir, "clips");
  const rawDir = path.join(outDir, "raw");
  const canonDir = path.join(outDir, "canon");
  const workDir = path.join(outDir, "work");
  await mkdir(clipsDir, { recursive: true });
  await mkdir(rawDir, { recursive: true });
  await mkdir(canonDir, { recursive: true });
  await mkdir(path.join(workDir, "endpoints"), { recursive: true });
  await mkdir(path.join(workDir, "verify"), { recursive: true });

  console.log(`Manifest: ${manifest.path}`);
  console.log(`Clips: ${clips.length}; chains: ${manifest.chains.length}; canvas ${canvas.width}x${canvas.height} @ ${canvas.fps} fps`);

  // Probe inputs.
  const verifyFailures = [];
  for (const clip of clips) {
    clip.info = await probeInfo(clip.file);
    if (clip.info.frames < RAMP_FRAMES * 2) throw new Error(`${clip.id}: too short for 4+4 frame ramps`);
    const outOfRange = clip.entryPoints.filter((index) => index >= clip.info.frames);
    if (outOfRange.length) {
      throw new Error(`${clip.id}: entryPoints ${outOfRange.join(", ")} outside 0..${clip.info.frames - 1}`);
    }
    const needsScale = clip.info.width !== canvas.width || clip.info.height !== canvas.height;
    clip.needsScale = needsScale;
    if (needsScale) console.warn(`  ! ${clip.id}: ${clip.info.width}x${clip.info.height} will be scaled to ${canvas.width}x${canvas.height}`);
    console.log(`  ${clip.id}: ${clip.info.frames} frames, ${clip.info.width}x${clip.info.height}, ${clip.info.fps} fps`);
  }

  // Extract endpoints and collect canon samples.
  const canonSamples = new Map();
  for (const clip of clips) {
    const first = path.join(workDir, "endpoints", `${safeName(clip.id)}_first.png`);
    const last = path.join(workDir, "endpoints", `${safeName(clip.id)}_last.png`);
    await extractFrame(clip.file, 0, first);
    await extractFrame(clip.file, clip.info.frames - 1, last);
    clip.firstEndpoint = first;
    clip.lastEndpoint = last;
    if (!canonSamples.has(clip.start)) canonSamples.set(clip.start, []);
    canonSamples.get(clip.start).push({ clipId: clip.id, which: "first", file: first });
    if (!canonSamples.has(clip.end)) canonSamples.set(clip.end, []);
    canonSamples.get(clip.end).push({ clipId: clip.id, which: "last", file: last });
  }

  // Build canon PNGs, or reuse an earlier run's canon.
  const canon = new Map();
  const canonReport = [];
  const reuseCanonDir = opts.canon ? path.resolve(opts.canon) : null;
  for (const [base, samples] of canonSamples) {
    if (reuseCanonDir) {
      const reuseFile = path.join(reuseCanonDir, `${safeName(base)}.png`);
      if (existsSync(reuseFile)) {
        const rgb = await readRgb(reuseFile);
        if (rgb.width !== canvas.width || rgb.height !== canvas.height) {
          throw new Error(`${base}: canon ${reuseFile} is ${rgb.width}x${rgb.height}`);
        }
        let file = reuseFile;
        if (opts.mixCanon) {
          file = path.join(canonDir, `${safeName(base)}.png`);
          await copyFile(reuseFile, file);
        }
        canon.set(base, { file, data: rgb.data, samples });
        canonReport.push({
          base,
          file,
          reused: true,
          samples: samples.map((sample) => `${sample.clipId}:${sample.which}`),
          count: samples.length,
        });
        console.log(`  canon ${base}: reused ${reuseFile}`);
        continue;
      }
      if (!opts.mixCanon) throw new Error(`${base}: reused canon not found: ${reuseFile}`);
      console.log(`  canon ${base}: not in ${reuseCanonDir}, building from this manifest`);
    }
    const buffers = [];
    for (const sample of samples) {
      const rgb = await readRgb(sample.file);
      if (rgb.width !== canvas.width || rgb.height !== canvas.height) {
        throw new Error(`${base}: endpoint ${sample.file} is ${rgb.width}x${rgb.height}`);
      }
      buffers.push(rgb.data);
    }
    const medianData = medianOfBuffers(buffers, canvas.width, canvas.height);
    const file = path.join(canonDir, `${safeName(base)}.png`);
    await writePng(medianData, canvas.width, canvas.height, file);
    canon.set(base, { file, data: medianData, samples });
    canonReport.push({
      base,
      file,
      samples: samples.map((sample) => `${sample.clipId}:${sample.which}`),
      count: samples.length,
    });
    console.log(`  canon ${base}: ${samples.length} endpoints -> ${file}`);
  }

  // Apply bookends and encode.
  for (const clip of clips) {
    const framesDir = path.join(workDir, "frames", safeName(clip.id));
    const files = await decodeFrames(clip.file, framesDir);
    const frameCount = files.length;
    if (frameCount !== clip.info.frames) {
      console.warn(`  ! ${clip.id}: decoded ${frameCount} frames, probed ${clip.info.frames}`);
    }
    if (frameCount < RAMP_FRAMES * 2) throw new Error(`${clip.id}: too few decoded frames`);
    const startCanon = canon.get(clip.start)?.data;
    const endCanon = canon.get(clip.end)?.data;
    if (!startCanon || !endCanon) throw new Error(`${clip.id}: missing canon for ${clip.start} or ${clip.end}`);
    let map = null;
    let humpExcludeMask = null;
    if (opts.dezoom) {
      const firstRgb = await readRgb(files[0]);
      const fit = fitAffineEcc(
        eccGray(startCanon, canvas.width, canvas.height),
        eccGray(firstRgb.data, canvas.width, canvas.height),
        buildDezoomMask(canvas.width, canvas.height, opts.dogBox),
        { levels: 4, maxIter: 100 },
      );
      const scale = eccAffineScale(fit.p);
      const valid = validMaskForAffine(fit.p, canvas.width, canvas.height);
      const invalid = new Uint8Array(canvas.width * canvas.height);
      let invalidPixels = 0;
      for (let p = 0; p < invalid.length; p += 1) {
        invalid[p] = valid[p] ? 0 : 1;
        if (invalid[p]) invalidPixels += 1;
      }
      const distToInvalid = eccDistanceToSeed(invalid, canvas.width, canvas.height);
      const excludeMask = eccDilate(invalid, canvas.width, canvas.height, 2);
      humpExcludeMask = excludeMask;
      let marginPixels = 0;
      for (let p = 0; p < valid.length; p += 1) {
        if (valid[p] && distToInvalid[p] <= 2) marginPixels += 1;
      }
      if (opts.gain) {
        const info = await computeLightMap({
          frameCount,
          startCanon,
          endCanon,
          width: canvas.width,
          height: canvas.height,
          dogBox: opts.dogBox,
          extraExclude: excludeMask,
          readAt: async (index) => {
            const rgb = await readRgb(files[index]);
            return { data: eccWarpRgb(rgb.data, canvas.width, canvas.height, fit.p), width: canvas.width, height: canvas.height };
          },
        });
        map = info.map;
        clip.gain = {
          type: "low-frequency map",
          samples: info.samples,
          excludedPixels: info.excludedPixels,
          summary: info.summary,
        };
        console.log(`  ${clip.id}: light map ${info.summary?.meanRgb.map((v) => v.toFixed(4)).join(", ")} (${info.samples} samples, ${info.excludedPixels} px excluded)`);
      }
      const fillBase = map ? divideCanonByGainMap(startCanon, map, canvas.width, canvas.height) : Buffer.from(startCanon);
      const fill = Buffer.from(fillBase);
      const fillMask = new Uint8Array(valid.length);
      for (let p = 0; p < fillMask.length; p += 1) fillMask[p] = invalid[p] || (valid[p] && distToInvalid[p] <= 2) ? 1 : 0;
      const mapAverage = map ? meanMapOverMask(map, fillMask, canvas.width, canvas.height) : [1, 1, 1];
      const calibIndex = Math.floor(frameCount / 2);
      const calibRgb = await readRgb(files[calibIndex]);
      let calibFrame = eccWarpRgb(calibRgb.data, canvas.width, canvas.height, fit.p);
      applyEdgeFill(calibFrame, fill, invalid, distToInvalid);
      if (map) calibFrame = applyGainMap(calibFrame, map, canvas.width, canvas.height);
      const calibration = await calibrateFillOffset({
        calibFrame,
        startCanon,
        mapAverage,
        fillMask,
        width: canvas.width,
        height: canvas.height,
        crf: opts.crf,
        preset: opts.preset,
        workDir,
        id: clip.id,
      });
      for (let p = 0; p < fillMask.length; p += 1) {
        if (!fillMask[p]) continue;
        const o = p * 3;
        for (let c = 0; c < 3; c += 1) fill[o + c] = Math.max(0, Math.min(255, Math.round(fill[o + c] + calibration.offset[c])));
      }
      for (let i = 0; i < frameCount; i += 1) {
        const rgb = await readRgb(files[i]);
        let warped = eccWarpRgb(rgb.data, canvas.width, canvas.height, fit.p);
        // The fill must follow Seedance's low-frequency light drift: take the
        // smoothed content-minus-canon difference just inside the valid border
        // and add it to the fill across the strip (same feather as before).
        const correction = buildBorderCorrection(warped, fillBase, valid, canvas.width, canvas.height);
        applyEdgeFill(warped, fill, invalid, distToInvalid, correction);
        if (map) warped = applyGainMap(warped, map, canvas.width, canvas.height);
        await writePng(warped, canvas.width, canvas.height, files[i]);
      }
      clip.dezoom = {
        affine: fit.p,
        scale: Number(scale.toFixed(6)),
        shift_x: Number(fit.p[2].toFixed(3)),
        shift_y: Number(fit.p[5].toFixed(3)),
        cc: Number(fit.cc.toFixed(6)),
        iterations: fit.iterations,
        invalidPixels,
        marginPixels,
        gainExcludedSamples: excludeMask.reduce((sum, value) => sum + value, 0),
        fill: "start canon / low-frequency gain map + codec calibration",
        fillOffset: calibration.offset,
        fillOffsetSamples: calibration.samples,
      };
      console.log(`  ${clip.id}: dezoom scale ${scale.toFixed(6)} shift (${fit.p[2].toFixed(2)}, ${fit.p[5].toFixed(2)}) cc ${fit.cc.toFixed(6)}; fill ${invalidPixels} px + ${marginPixels} px feather; codec offset ${calibration.offset.map((v) => v.toFixed(2)).join(", ")}`);
    } else if (opts.gain) {
      const info = await computeLightMap({
        frameCount,
        startCanon,
        endCanon,
        width: canvas.width,
        height: canvas.height,
        dogBox: opts.dogBox,
        readAt: async (index) => readRgb(files[index]),
      });
      map = info.map;
      clip.gain = {
        type: "low-frequency map",
        samples: info.samples,
        excludedPixels: info.excludedPixels,
        summary: info.summary,
      };
      for (let i = 0; i < frameCount; i += 1) {
        const rgb = await readRgb(files[i]);
        const mapped = applyGainMap(rgb.data, map, canvas.width, canvas.height);
        await writePng(mapped, canvas.width, canvas.height, files[i]);
      }
      console.log(`  ${clip.id}: light map ${info.summary?.meanRgb.map((v) => v.toFixed(4)).join(", ")} (${info.samples} samples, ${info.excludedPixels} px excluded)`);
    }
    // Seedance last-latent brightening: per-frame, whole-frame, per-channel
    // gain on the 4 head and 4 tail ramp frames only. Each frame's static
    // background is put on the body -> canon straight line before the blend.
    if (opts.humpFix && (opts.gain || opts.dezoom)) {
      const pixels = staticBackgroundPixels(canvas.width, canvas.height, humpExcludeMask);
      const humpFix = await computeRampFactors({
        frameCount,
        pixels,
        readData: async (index) => (await readRgb(files[index])).data,
      });
      for (let k = 0; k < humpFix.headIndices.length; k += 1) {
        await applyFrameFactor(files[humpFix.headIndices[k]], humpFix.headFactors[k], canvas.width, canvas.height);
      }
      for (let k = 0; k < humpFix.tailIndices.length; k += 1) {
        await applyFrameFactor(files[humpFix.tailIndices[k]], humpFix.tailFactors[k], canvas.width, canvas.height);
      }
      clip.humpFix = humpFix;
      console.log(`  ${clip.id}: head fix ${humpFix.headFactors.map((f) => f.map((v) => v.toFixed(4)).join("/")).join(" ")} tail fix ${humpFix.tailFactors.map((f) => f.map((v) => v.toFixed(4)).join("/")).join(" ")}`);
    }
    if (process.env.DUMP_PRE_RAMP) {
      const dumpDir = path.join(outDir, "work", "pre_ramp", safeName(clip.id));
      await mkdir(dumpDir, { recursive: true });
      for (const index of [0, 1, 2, 3, 4, frameCount - 5, frameCount - 4, frameCount - 3, frameCount - 2, frameCount - 1]) {
        await copyFile(files[index], path.join(dumpDir, `f${String(index).padStart(4, "0")}.png`));
      }
    }
    // The low-frequency map is already applied to every frame, so the ramp
    // blends directly into the canon.
    const startTarget = startCanon;
    const endTarget = endCanon;

    for (let i = 0; i < RAMP_FRAMES; i += 1) {
      const weight = (RAMP_FRAMES - i) / RAMP_FRAMES;
      const rgb = await readRgb(files[i]);
      if (rgb.width !== canvas.width || rgb.height !== canvas.height) {
        throw new Error(`${clip.id}: frame ${i} is ${rgb.width}x${rgb.height}`);
      }
      await writePng(blendFrame(rgb.data, startTarget, weight), canvas.width, canvas.height, files[i]);
    }
    for (let k = 0; k < RAMP_FRAMES; k += 1) {
      const index = frameCount - RAMP_FRAMES + k;
      const weight = (k + 1) / RAMP_FRAMES;
      const rgb = await readRgb(files[index]);
      await writePng(blendFrame(rgb.data, endTarget, weight), canvas.width, canvas.height, files[index]);
    }

    // Source-level ramp check (after blending, before encoding): this is the
    // number the 4-frame blend is designed to keep at or below 0.75. The
    // decoded check below additionally includes the H.264 floor.
    const sourceIndices = [...new Set([
      0, 1, 2, 3, 4,
      frameCount - 5, frameCount - 4, frameCount - 3, frameCount - 2, frameCount - 1,
    ])].filter((index) => index >= 0 && index < frameCount).sort((a, b) => a - b);
    const sourceBuffers = new Map();
    for (const index of sourceIndices) {
      const rgb = await readRgb(files[index]);
      sourceBuffers.set(index, rgb.data);
    }
    const sourcePairs = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [frameCount - 5, frameCount - 4],
      [frameCount - 4, frameCount - 3],
      [frameCount - 3, frameCount - 2],
      [frameCount - 2, frameCount - 1],
    ].filter(([a, b]) => sourceBuffers.has(a) && sourceBuffers.has(b));
    const sourceRampValues = sourcePairs.map(([a, b]) => maeMetrics(
      sourceBuffers.get(a),
      sourceBuffers.get(b),
      canvas.width,
      canvas.height,
      opts.dogBox,
    ).dog);
    clip.rampSource = {
      max: maxOf(sourceRampValues).max,
      values: sourceRampValues,
      pairs: sourcePairs,
    };

    const outFile = path.join(clipsDir, `${clip.id}.mp4`);
    await encodeClip({
      framesDir,
      outFile,
      width: canvas.width,
      height: canvas.height,
      fps: canvas.fps,
      crf: opts.crf,
      preset: opts.preset,
      needsScale: clip.needsScale,
      entryPoints: clip.entryPoints,
      gain: null,
    });
    clip.outFile = outFile;
    clip.frames = frameCount;
    clip.sizeKB = Math.round((statSync(outFile).size / 1024) * 10) / 10;
    clip.frameTypes = await probeFrameTypes(outFile);
    const expectedKeyframes = [...new Set([0, ...clip.entryPoints])].sort((a, b) => a - b);
    const actualKeyframes = clip.frameTypes.keyframes;
    const keyframesOk = expectedKeyframes.length === actualKeyframes.length
      && expectedKeyframes.every((value, index) => value === actualKeyframes[index]);
    clip.keyframesOk = keyframesOk;
    if (!keyframesOk) {
      const message = `${clip.id}: expected I-frames at [${expectedKeyframes.join(", ")}], got [${actualKeyframes.join(", ")}]`;
      verifyFailures.push(message);
      console.warn(`  ! ${message}`);
    }
    await copyFile(clip.file, path.join(rawDir, `${clip.id}.mp4`));
    if (!opts.keepFrames) await rm(framesDir, { recursive: true, force: true });
    console.log(`  encoded ${clip.id}: ${frameCount} frames, ${clip.sizeKB} KB, I-frames [${actualKeyframes.join(", ")}] -> ${outFile}`);
  }

  // Decode endpoints and measure decoded seams/ramps.
  console.log("Verifying decoded outputs...");
  const verifyDir = path.join(workDir, "verify");
  for (const clip of clips) {
    const first = path.join(verifyDir, `${safeName(clip.id)}_first.png`);
    const last = path.join(verifyDir, `${safeName(clip.id)}_last.png`);
    await extractFrame(clip.outFile, 0, first);
    await extractFrame(clip.outFile, clip.frames - 1, last);
    const firstRgb = await readRgb(first);
    const lastRgb = await readRgb(last);
    clip.firstRgb = firstRgb.data;
    clip.lastRgb = lastRgb.data;
    clip.canonVsFirst = maeMetrics(
      firstRgb.data,
      canon.get(clip.start).data,
      canvas.width,
      canvas.height,
      opts.dogBox,
    );
    clip.canonVsLast = maeMetrics(
      lastRgb.data,
      canon.get(clip.end).data,
      canvas.width,
      canvas.height,
      opts.dogBox,
    );
    const decoded = await dogBoxDiffs(clip.outFile, opts.dogBox);
    const raw = await dogBoxDiffs(clip.file, opts.dogBox);
    const n = decoded.frames;
    const headPairs = decoded.diffs.slice(0, RAMP_FRAMES);
    const tailPairs = decoded.diffs.slice(Math.max(0, n - RAMP_FRAMES - 1), n - 1);
    const rampValues = [...headPairs, ...tailPairs];
    const outsideValues = decoded.diffs.slice(RAMP_FRAMES, Math.max(RAMP_FRAMES, n - RAMP_FRAMES - 1));
    const rampMax = maxOf(rampValues);
    const rampMaxAtFrame = rampMax.index < 0
      ? null
      : (rampMax.index < RAMP_FRAMES
        ? rampMax.index + 1
        : n - RAMP_FRAMES + (rampMax.index - RAMP_FRAMES));
    const outsideMax = maxOf(outsideValues);
    const rampAdded = clip.rampSource.pairs.map(([a], index) => {
      const rawAtPair = raw.diffs[a] ?? 0;
      return Math.max(0, clip.rampSource.values[index] - rawAtPair);
    });
    clip.rampSource.addedMax = maxOf(rampAdded).max;
    clip.medianDiff = median(decoded.diffs);
    clip.preSeam = n >= 2 ? decoded.diffs[n - 2] : null;
    clip.ramp = {
      headMax: maxOf(headPairs).max,
      tailMax: maxOf(tailPairs).max,
      max: rampMax.max,
      maxAt: rampMax.index >= 0 ? rampMax.index + 1 : null,
      maxAtFrame: rampMaxAtFrame,
      outsideMax: outsideMax.max,
      median: clip.medianDiff,
      maxAll: maxOf(decoded.diffs).max,
    };
    clip.rawDog = {
      median: median(raw.diffs),
      max: maxOf(raw.diffs).max,
      maxAt: maxOf(raw.diffs).index >= 0 ? maxOf(raw.diffs).index + 1 : null,
    };
    clip.rawPreSeam = raw.frames >= 2 ? raw.diffs[raw.frames - 2] : null;
    console.log(`  ${clip.id}: ramp source ${fmt(clip.rampSource.max)} (added ${fmt(clip.rampSource.addedMax)}), decoded ${fmt(clip.ramp.max)} (outside ${fmt(clip.ramp.outsideMax)}), pre-seam ${fmt(clip.preSeam)} (raw ${fmt(clip.rawPreSeam)}), raw dog median ${fmt(clip.rawDog.median)} max ${fmt(clip.rawDog.max)}`);
  }

  // Same-base seams: every clip that ends on a base against every clip that starts on it.
  const seamPairs = [];
  for (const a of clips) {
    for (const b of clips) {
      if (a.end !== b.start) continue;
      const metrics = maeMetrics(a.lastRgb, b.firstRgb, canvas.width, canvas.height, opts.dogBox);
      seamPairs.push({
        base: a.end,
        from: a.id,
        to: b.id,
        dog: metrics.dog,
        full: metrics.full,
        bg: metrics.bg,
      });
    }
  }
  const byBase = new Map();
  for (const pair of seamPairs) {
    if (!byBase.has(pair.base)) byBase.set(pair.base, []);
    byBase.get(pair.base).push(pair);
  }
  const baseSummary = [...byBase.entries()].map(([base, pairs]) => ({
    base,
    pairs: pairs.length,
    maxDog: maxOf(pairs.map((pair) => pair.dog)).max,
    maxFull: maxOf(pairs.map((pair) => pair.full)).max,
    maxBg: maxOf(pairs.map((pair) => pair.bg)).max,
    meanDog: pairs.reduce((sum, pair) => sum + pair.dog, 0) / pairs.length,
  }));

  // Optional earlier run for a direct old-vs-new comparison.
  let baseline = null;
  let baselinePath = opts.baseline ? path.resolve(opts.baseline) : null;
  if (!baselinePath) {
    const candidate = path.resolve(outDir, "..", "bookend");
    if (candidate !== outDir && existsSync(path.join(candidate, "manifest.json"))) baselinePath = candidate;
  }
  if (baselinePath && path.resolve(baselinePath) !== outDir) {
    console.log(`Baseline: ${baselinePath}`);
    baseline = await measureBaseline(baselinePath, canvas, opts.dogBox, path.join(workDir, "baseline"));
  }

  // Compare against the raw seam table when available.
  let comparePath = opts.compareMetrics ? path.resolve(opts.compareMetrics) : null;
  if (!comparePath) {
    const candidate = path.resolve(outDir, "..", "metrics.csv");
    if (existsSync(candidate)) comparePath = candidate;
  }
  let rawCompare = [];
  if (comparePath) {
    const rows = parseCsv(await readFile(comparePath, "utf8"));
    const byKey = new Map(seamPairs.map((pair) => [`${pair.from}->${pair.to}`, pair]));
    rawCompare = rows.map((row) => {
      const from = row.from_clip;
      const to = row.to_clip;
      const book = byKey.get(`${from}->${to}`);
      const rawDog = number(row.dog_mae);
      const rawFull = number(row.full_mae);
      const rawBg = number(row.bg_mae);
      return {
        base: book?.base ?? "",
        from,
        to,
        rawDog,
        rawFull,
        rawBg,
        bookDog: book?.dog ?? null,
        bookFull: book?.full ?? null,
        bookBg: book?.bg ?? null,
        deltaDog: book && rawDog !== null ? book.dog - rawDog : null,
        deltaFull: book && rawFull !== null ? book.full - rawFull : null,
        deltaBg: book && rawBg !== null ? book.bg - rawBg : null,
      };
    });
    console.log(`Compared ${rawCompare.length} raw seams from ${comparePath}`);
  }

  // Chains.
  const chainResults = [];
  if (opts.chains && manifest.chains.length) {
    const clipById = new Map(clips.map((clip) => [clip.id, clip]));
    for (const chain of manifest.chains) {
      const result = await buildChain(chain, clipById, outDir, workDir, canvas, opts.crf, opts.preset);
      const pairByKey = new Map(seamPairs.map((pair) => [`${pair.from}->${pair.to}`, pair]));
      const seams = [];
      for (let i = 0; i < chain.clips.length; i += 1) {
        const from = chain.clips[i];
        const to = chain.clips[(i + 1) % chain.clips.length];
        const pair = pairByKey.get(`${from}->${to}`);
        seams.push({
          from,
          to,
          dog: pair?.dog ?? null,
          full: pair?.full ?? null,
        });
      }
      result.seams = seams;
      result.maxSeamDog = maxOf(seams.map((seam) => seam.dog ?? 0)).max;
      chainResults.push(result);
      console.log(`  ${result.id}: ${result.frames} frames (expected ${result.expectedFrames}), ${result.streamCopy ? "stream copy" : "re-encoded"}, max seam dog ${fmt(result.maxSeamDog)}`);
    }
  }

  // Persist a resolved manifest for the review tool and reproducibility.
  const resolvedManifest = {
    canvas,
    clips: clips.map((clip) => ({
      id: clip.id,
      file: clip.originalFile,
      start: clip.start,
      end: clip.end,
      frames: clip.frames,
      entryPoints: clip.entryPoints,
      output: path.relative(outDir, clip.outFile).replaceAll("\\", "/"),
      raw: path.relative(outDir, path.join(rawDir, `${clip.id}.mp4`)).replaceAll("\\", "/"),
    })),
    chains: manifest.chains,
  };
  await writeFile(path.join(outDir, "manifest.json"), `${JSON.stringify(resolvedManifest, null, 2)}\n`, "utf8");

  const verify = {
    generatedAt: new Date().toISOString(),
    manifest: manifest.path,
    outDir,
    canvas,
    dogBox: opts.dogBox,
    encode: {
      codec: "libx264",
      crf: opts.crf,
      preset: opts.preset,
      pixelFormat: "yuv420p",
      fps: canvas.fps,
      keyframes: "single at frame 0 (-g 9999, -sc_threshold 0)",
      entryPoints: "optional per-clip forced keyframes (-force_key_frames)",
      color: "bt709",
      faststart: true,
    },
    keyframeCheck: { ok: verifyFailures.length === 0, failures: verifyFailures },
    canon: canonReport,
    clips: clips.map((clip) => ({
      id: clip.id,
      start: clip.start,
      end: clip.end,
      frames: clip.frames,
      entryPoints: clip.entryPoints,
      sizeKB: clip.sizeKB,
      file: path.relative(outDir, clip.outFile).replaceAll("\\", "/"),
      raw: path.relative(outDir, path.join(rawDir, `${clip.id}.mp4`)).replaceAll("\\", "/"),
      canonVsFirst: clip.canonVsFirst,
      canonVsLast: clip.canonVsLast,
      preSeam: clip.preSeam,
      rawPreSeam: clip.rawPreSeam,
      medianDiff: clip.medianDiff,
      frameTypes: clip.frameTypes,
      keyframesOk: clip.keyframesOk,
      dezoom: clip.dezoom ?? null,
      gain: clip.gain ?? null,
      humpFix: clip.humpFix ?? null,
      ramp: clip.ramp,
      rampSource: clip.rampSource,
      rawDog: clip.rawDog,
    })),
    sameBase: {
      pairs: seamPairs,
      summary: baseSummary,
      overallMaxDog: maxOf(seamPairs.map((pair) => pair.dog)).max,
      overallMaxFull: maxOf(seamPairs.map((pair) => pair.full)).max,
      overallMaxBg: maxOf(seamPairs.map((pair) => pair.bg)).max,
    },
    baseline: baseline
      ? {
        dir: baseline.dir,
        clips: baseline.clips.map((clip) => ({
          id: clip.id,
          start: clip.start,
          end: clip.end,
          frames: clip.frames,
          sizeKB: clip.sizeKB,
          preSeam: clip.preSeam,
          medianDiff: clip.medianDiff,
          frameTypes: clip.frameTypes,
        })),
        seamPairs: baseline.seamPairs,
      }
      : null,
    rawCompare,
    chains: chainResults.map((chain) => ({
      id: chain.id,
      file: path.relative(outDir, chain.file).replaceAll("\\", "/"),
      clips: chain.clips,
      cycles: chain.cycles,
      frames: chain.frames,
      expectedFrames: chain.expectedFrames,
      streamCopy: chain.streamCopy,
      seams: chain.seams,
      maxSeamDog: chain.maxSeamDog,
    })),
  };
  await writeFile(path.join(outDir, "verify.json"), `${JSON.stringify(verify, null, 2)}\n`, "utf8");

  // CSV: seams
  const seamHeader = "base,from_clip,to_clip,dog_mae,full_mae,bg_mae,raw_dog_mae,raw_full_mae,raw_bg_mae,delta_dog,delta_full,delta_bg\n";
  const seamRows = seamPairs.map((pair) => {
    const raw = rawCompare.find((row) => row.from === pair.from && row.to === pair.to);
    return [
      pair.base, pair.from, pair.to,
      pair.dog.toFixed(4), pair.full.toFixed(4), pair.bg.toFixed(4),
      raw?.rawDog ?? "", raw?.rawFull ?? "", raw?.rawBg ?? "",
      raw?.deltaDog ?? "", raw?.deltaFull ?? "", raw?.deltaBg ?? "",
    ].join(",");
  });
  await writeFile(path.join(outDir, "seams.csv"), `${seamHeader}${seamRows.join("\n")}\n`, "utf8");

  // CSV: ramps
  const rampHeader = "clip,start,end,frames,entry_points,size_kb,i_frames,ramp_source_max,ramp_added_max,ramp_head_max,ramp_tail_max,ramp_max,ramp_max_at_frame,outside_max,pre_seam_step,raw_pre_seam_step,median_dog,max_dog,raw_median_dog,raw_max_dog,raw_max_at_frame\n";
  const rampRows = clips.map((clip) => [
    clip.id, clip.start, clip.end, clip.frames, clip.entryPoints.join("|"),
    clip.sizeKB, clip.frameTypes.keyframes.join("|"),
    clip.rampSource.max.toFixed(4), clip.rampSource.addedMax.toFixed(4),
    clip.ramp.headMax.toFixed(4), clip.ramp.tailMax.toFixed(4),
    clip.ramp.max.toFixed(4), clip.ramp.maxAtFrame ?? "",
    clip.ramp.outsideMax.toFixed(4), fmt(clip.preSeam), fmt(clip.rawPreSeam),
    clip.ramp.median.toFixed(4), clip.ramp.maxAll.toFixed(4),
    clip.rawDog.median.toFixed(4), clip.rawDog.max.toFixed(4), clip.rawDog.maxAt ?? "",
  ].join(","));
  await writeFile(path.join(outDir, "ramps.csv"), `${rampHeader}${rampRows.join("\n")}\n`, "utf8");

  // Markdown report.
  const maxSeamDog = verify.sameBase.overallMaxDog;
  const maxSeamFull = verify.sameBase.overallMaxFull;
  const maxRamp = maxOf(clips.map((clip) => clip.ramp.max)).max;
  const maxRampSource = maxOf(clips.map((clip) => clip.rampSource.max)).max;
  const maxRampAdded = maxOf(clips.map((clip) => clip.rampSource.addedMax)).max;
  const maxCanonVsFirst = maxOf(clips.map((clip) => clip.canonVsFirst.dog)).max;
  const maxCanonVsLast = maxOf(clips.map((clip) => clip.canonVsLast.dog)).max;
  const maxPreSeam = maxOf(clips.map((clip) => clip.preSeam ?? 0)).max;
  const maxRawPreSeam = maxOf(clips.map((clip) => clip.rawPreSeam ?? 0)).max;
  const totalSizeKB = clips.reduce((sum, clip) => sum + clip.sizeKB, 0);
  const medianOfMedians = median(clips.map((clip) => clip.medianDiff));
  let comparison = null;
  if (baseline) {
    const oldById = new Map(baseline.clips.map((clip) => [clip.id, clip]));
    const oldSeams = new Map(baseline.seamPairs.map((pair) => [`${pair.from}->${pair.to}`, pair]));
    const oldTotalKB = baseline.clips.reduce((sum, clip) => sum + clip.sizeKB, 0);
    comparison = {
      oldDir: baseline.dir,
      oldTotalKB,
      newTotalKB: totalSizeKB,
      sizeDeltaPct: oldTotalKB > 0 ? ((totalSizeKB - oldTotalKB) / oldTotalKB) * 100 : null,
      oldMaxSeam: maxOf(baseline.seamPairs.map((pair) => pair.dog)).max,
      newMaxSeam: maxSeamDog,
      oldMaxPreSeam: maxOf(baseline.clips.map((clip) => clip.preSeam ?? 0)).max,
      newMaxPreSeam: maxPreSeam,
      oldMedian: median(baseline.clips.map((clip) => clip.medianDiff)),
      newMedian: medianOfMedians,
      clips: clips.map((clip) => {
        const old = oldById.get(clip.id);
        return {
          id: clip.id,
          oldKB: old?.sizeKB ?? null,
          newKB: clip.sizeKB,
          sizeDeltaPct: old ? ((clip.sizeKB - old.sizeKB) / old.sizeKB) * 100 : null,
          oldKeyframes: old?.frameTypes.keyframes ?? [],
          newKeyframes: clip.frameTypes.keyframes,
          oldPreSeam: old?.preSeam ?? null,
          newPreSeam: clip.preSeam,
          rawPreSeam: clip.rawPreSeam,
          oldMedian: old?.medianDiff ?? null,
          newMedian: clip.medianDiff,
        };
      }),
      seams: seamPairs.map((pair) => {
        const old = oldSeams.get(`${pair.from}->${pair.to}`);
        return {
          base: pair.base,
          from: pair.from,
          to: pair.to,
          oldDog: old?.dog ?? null,
          newDog: pair.dog,
          deltaDog: old ? pair.dog - old.dog : null,
        };
      }),
    };
  }
  const runFolder = path.dirname(outDir);
  const relFromCwd = (target) => path.relative(process.cwd(), target).replaceAll("\\", "/") || ".";
  const relFromRun = (target) => path.relative(runFolder, target).replaceAll("\\", "/") || ".";
  const reviewClipFlag = relFromRun(clipsDir);
  const reviewRawFlag = relFromRun(rawDir);
  const reviewManifestFlag = relFromCwd(path.join(outDir, "manifest.json"));
  const lines = [
    "# Canon bookends - validation",
    "",
    `- Generated: ${new Date().toISOString()}`,
    `- Manifest: \`${manifest.path}\``,
    `- Output: \`${outDir}\``,
    "- Processing: 4-frame canon ramps only. No registration, colour normalisation, background lock, trim, RIFE, or any other change.",
    `- Encode: H.264 720x1280 ${canvas.fps} fps, CRF ${opts.crf}, yuv420p, BT.709, faststart, single keyframe at frame 0 (-g 9999, -sc_threshold 0).`,
    `- Dog box: x ${opts.dogBox[0]}-${opts.dogBox[2]}, y ${opts.dogBox[1]}-${opts.dogBox[3]}.`,
    "",
    "## Canon",
    "",
    "| base | endpoints | canon PNG |",
    "|---|---:|---|",
    ...canonReport.map((row) => `| ${row.base} | ${row.count} | \`${path.relative(outDir, row.file).replaceAll("\\", "/")}\` |`),
    "",
    "## Decoded seams",
    "",
    `All same-base pairs (last frame of any clip ending on the base vs first frame of any clip starting on it): **${seamPairs.length} pairs**.`,
    "Every clip's first frame is the start-base canon and its last frame is the end-base canon, so the **source seam is exactly 0** for every same-base pair. The numbers below are the decoded H.264 error at the codec floor.",
    `Max dog-box MAE **${fmt(maxSeamDog)}**, max full-frame **${fmt(maxSeamFull)}**, max background **${fmt(verify.sameBase.overallMaxBg)}**.`,
    `Codec floor check: max |decoded first - canon| dog-box **${fmt(maxCanonVsFirst)}**, max |decoded last - canon| dog-box **${fmt(maxCanonVsLast)}**.`,
    "",
    "| base | pairs | max dog | max full | max bg | mean dog |",
    "|---|---:|---:|---:|---:|---:|",
    ...baseSummary.map((row) => `| ${row.base} | ${row.pairs} | ${fmt(row.maxDog)} | ${fmt(row.maxFull)} | ${fmt(row.maxBg)} | ${fmt(row.meanDog)} |`),
    "",
    "## Frame types",
    "",
    `Keyframes verified with ${clips[0]?.frameTypes.source ?? "ffprobe"}. Each clip must have exactly one I-frame at frame 0, plus any manifest \`entryPoints\`.`,
    "",
    "| clip | frames | I | P | B | I-frame indices | entry points | status |",
    "|---|---:|---:|---:|---:|---|---|---|",
    ...clips.map((clip) => `| ${clip.id} | ${clip.frameTypes.frames} | ${clip.frameTypes.counts.I} | ${clip.frameTypes.counts.P} | ${clip.frameTypes.counts.B} | ${clip.frameTypes.keyframes.join(", ")} | ${clip.entryPoints.length ? clip.entryPoints.join(", ") : "-"} | ${clip.keyframesOk ? "ok" : "**mismatch**"} |`),
  ];
  if (verifyFailures.length) {
    lines.push("", "Keyframe mismatches:", "", ...verifyFailures.map((message) => `- ${message}`));
  }
  if (rawCompare.length) {
    lines.push(
      "",
      "### Raw seam table vs bookended",
      "",
      "| from -> to | raw dog | raw full | book dog | book full | delta dog | delta full |",
      "|---|---:|---:|---:|---:|---:|---:|",
      ...rawCompare.map((row) => `| ${row.from} -> ${row.to} | ${fmt(row.rawDog)} | ${fmt(row.rawFull)} | ${fmt(row.bookDog)} | ${fmt(row.bookFull)} | ${fmt(row.deltaDog)} | ${fmt(row.deltaFull)} |`),
    );
  }
  lines.push(
    "",
    "## Ramps and pre-seam step",
    "",
    `Max consecutive dog-box diff inside the ramps, source frames after blending and before H.264: **${fmt(maxRampSource)}**; max added by the ramp over the raw clip at the same pairs: **${fmt(maxRampAdded)}**; decoded H.264: **${fmt(maxRamp)}**.`,
    "The source number is the 4-frame blend result; the decoded number additionally contains the independent-encode codec floor (see the codec floor check above).",
    `Pre-seam step (decoded frame n-2 -> n-1): max **${fmt(maxPreSeam)}**, compared with **${fmt(maxRawPreSeam)}** in the raw source clips. With one I-frame at frame 0 the last frame is no longer an intra frame, so this step is not inflated.`,
    "",
    "| clip | start -> end | frames | I-frame indices | source ramp max | added by ramp | decoded head max | decoded tail max | decoded ramp max (frame) | pre-seam step | raw pre-seam | decoded median | raw dog median |",
    "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ...clips.map((clip) => `| ${clip.id} | ${clip.start} -> ${clip.end} | ${clip.frames} | ${clip.frameTypes.keyframes.join(", ")} | ${fmt(clip.rampSource.max)} | ${fmt(clip.rampSource.addedMax)} | ${fmt(clip.ramp.headMax)} | ${fmt(clip.ramp.tailMax)} | ${fmt(clip.ramp.max)} (${clip.ramp.maxAtFrame ?? "-"}) | ${fmt(clip.preSeam)} | ${fmt(clip.rawPreSeam)} | ${fmt(clip.medianDiff)} | ${fmt(clip.rawDog.median)} |`),
  );
  if (comparison) {
    lines.push(
      "",
      "## H.264 keyframes: v1 vs v2",
      "",
      `Baseline: \`${comparison.oldDir}\` (periodic keyframes, \`-g 24\`). New: \`${outDir}\` (single keyframe at frame 0).`,
      `Total clip size **${comparison.oldTotalKB.toFixed(1)} KB -> ${comparison.newTotalKB.toFixed(1)} KB** (${comparison.sizeDeltaPct !== null ? `${comparison.sizeDeltaPct.toFixed(1)}%` : "n/a"}).`,
      `Max decoded same-base seam dog-box **${fmt(comparison.oldMaxSeam)} -> ${fmt(comparison.newMaxSeam)}**. Max pre-seam step **${fmt(comparison.oldMaxPreSeam)} -> ${fmt(comparison.newMaxPreSeam)}** (raw source max ${fmt(maxRawPreSeam)}).`,
      `Median of per-clip decoded consecutive diffs **${fmt(comparison.oldMedian)} -> ${fmt(comparison.newMedian)}**.`,
      "With one keyframe the last frame is a P/B frame instead of an I-frame: its decoded error is no longer correlated with the next clip's intra first frame, so the decoded seam MAE rises while the pre-seam step collapses.",
      "",
      "| clip | v1 KB | v2 KB | size delta | v1 I-frames | v2 I-frames | v1 pre-seam | v2 pre-seam | raw pre-seam | v1 median | v2 median |",
      "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
      ...comparison.clips.map((row) => `| ${row.id} | ${row.oldKB !== null ? row.oldKB.toFixed(1) : "n/a"} | ${row.newKB.toFixed(1)} | ${row.sizeDeltaPct !== null ? `${row.sizeDeltaPct.toFixed(1)}%` : "n/a"} | ${row.oldKeyframes.join(", ")} | ${row.newKeyframes.join(", ")} | ${fmt(row.oldPreSeam)} | ${fmt(row.newPreSeam)} | ${fmt(row.rawPreSeam)} | ${fmt(row.oldMedian)} | ${fmt(row.newMedian)} |`),
      "",
      "| base | from -> to | v1 seam dog | v2 seam dog | delta |",
      "|---|---|---:|---:|---:|",
      ...comparison.seams.map((row) => `| ${row.base} | ${row.from} -> ${row.to} | ${fmt(row.oldDog)} | ${fmt(row.newDog)} | ${fmt(row.deltaDog)} |`),
    );
  }
  if (chainResults.length) {
    lines.push(
      "",
      "## Chains",
      "",
      "| chain | cycles | frames | expected | mode | max seam dog |",
      "|---|---:|---:|---:|---|---:|",
      ...chainResults.map((chain) => `| ${chain.id} | ${chain.cycles} | ${chain.frames} | ${chain.expectedFrames} | ${chain.streamCopy ? "stream copy" : "re-encoded"} | ${fmt(chain.maxSeamDog)} |`),
      "",
      "The chain is a stream copy of the bookended clips, so its decoded seams equal the per-clip bookended seams above. Because the clip streams are copied unchanged, each clip's frame-0 I-frame remains at the chain boundaries.",
    );
  }
  lines.push(
    "",
    "## Files",
    "",
    "- `clips/` - bookended H.264 clips.",
    "- `raw/` - byte copies of the input clips used for the review comparison.",
    "- `canon/` - per-base canon PNGs.",
    "- `*.mp4` - chain files declared in the manifest (cycles per entry).",
    "- `manifest.json` - resolved manifest for the review tool.",
    "- `seams.csv`, `ramps.csv`, `verify.json` - measurements.",
    "",
    "Review page:",
    "",
    "```powershell",
    `node scripts/review/build_review.mjs ${relFromCwd(runFolder)} --clips ${reviewClipFlag} --raw-all --raw-dir ${reviewRawFlag} --bases ${reviewManifestFlag} --chains ${reviewManifestFlag}`,
    `node scripts/review/server.mjs ${relFromCwd(runFolder)}`,
    "```",
    "",
    "Then open http://127.0.0.1:5178.",
    "",
  );
  await writeFile(path.join(outDir, "REPORT.md"), `${lines.join("\n")}\n`, "utf8");

  if (!opts.keepFrames) {
    await rm(path.join(workDir, "frames"), { recursive: true, force: true });
  }
  console.log("");
  console.log(`Bookended ${clips.length} clip(s) -> ${clipsDir}`);
  console.log(`Canon PNGs -> ${canonDir}`);
  console.log(`Keyframes: ${verifyFailures.length === 0 ? "ok" : `${verifyFailures.length} mismatch(es)`}`);
  console.log(`Total clip size: ${totalSizeKB.toFixed(1)} KB`);
  console.log(`Same-base seams: ${seamPairs.length} pairs; max dog ${fmt(maxSeamDog)}, max full ${fmt(maxSeamFull)}`);
  console.log(`Pre-seam step: max ${fmt(maxPreSeam)} (raw ${fmt(maxRawPreSeam)}); decoded median ${fmt(medianOfMedians)}`);
  console.log(`Max ramp dog-box diff: source ${fmt(maxRampSource)}, added by ramp ${fmt(maxRampAdded)}, decoded ${fmt(maxRamp)}`);
  if (comparison) {
    console.log(`vs baseline ${comparison.oldDir}: size ${comparison.oldTotalKB.toFixed(1)} -> ${comparison.newTotalKB.toFixed(1)} KB (${comparison.sizeDeltaPct !== null ? `${comparison.sizeDeltaPct.toFixed(1)}%` : "n/a"}), seam ${fmt(comparison.oldMaxSeam)} -> ${fmt(comparison.newMaxSeam)}, pre-seam ${fmt(comparison.oldMaxPreSeam)} -> ${fmt(comparison.newMaxPreSeam)}`);
  }
  console.log(`Report: ${path.join(outDir, "REPORT.md")}`);
  if (verifyFailures.length) process.exitCode = 1;
}

main().catch((error) => {
  console.error(`bookend: ${error.stack || error.message}`);
  process.exitCode = 1;
});

