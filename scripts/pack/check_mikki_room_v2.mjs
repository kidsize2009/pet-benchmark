#!/usr/bin/env node
/**
 * Independent checks for out/packs/mikki_room_v2.
 * Reads the manifest, probes every referenced file, builds the engine pose graph
 * (winddown/bedtime -> BEDTIME), and measures decoded same-pose seams.
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { FPS, FRAME_BYTES, H, NPIX, W, mae, registerBuffer } from "./room_v2_grade.mjs";

const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static");
const ROOT = process.cwd();
const packArg = process.argv.slice(2).find((value) => !value.startsWith("--"));
const PACK = path.resolve(ROOT, packArg ?? "out/packs/mikki_room_v2");
const manifest = JSON.parse(readFileSync(path.join(PACK, "manifest.json"), "utf8"));
const FLASH_ONLY = process.argv.includes("--flash-only");
const WANT_CONTACT = !process.argv.includes("--no-contact");
const DOG_BOX = { x0: 30, y0: 660, x1: 450, y1: 1200 };
const WINDOW = { x0: 20, y0: 380, x1: 200, y1: 1056 };
const STRUCT_CROP = { x0: 20, y0: 640, x1: 470, y1: 1220 };
const REGISTRATION = { s: 0.9775, tx: 0, ty: 0 };
const EDGE_DIFF_THRESHOLD = 0.006;
const MIN_COMPONENT_PX = 200;
const FLASH_LIMIT = 1.5;
const FLASH_FLOOR = 0.3;

function runProcess(bin, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { windowsHide: true });
    let stdout = "", stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });
}

async function probe(file) {
  const { code, stdout, stderr } = await runProcess("ffprobe", [
    "-v", "error",
    "-show_entries", "stream=width,height,r_frame_rate,pix_fmt,codec_name,color_space,color_primaries,color_transfer,color_range",
    "-show_entries", "format=duration",
    "-of", "json", file,
  ]);
  if (code !== 0) throw new Error(`ffprobe ${file}: ${stderr}`);
  const data = JSON.parse(stdout);
  const stream = data.streams?.[0] ?? {};
  return {
    duration: Number(data.format?.duration ?? 0),
    width: stream.width, height: stream.height, fps: stream.r_frame_rate,
    pixFmt: stream.pix_fmt, codec: stream.codec_name,
    colorSpace: stream.color_space, primaries: stream.color_primaries,
    transfer: stream.color_transfer, range: stream.color_range,
  };
}

async function extractFirstLast(file, frames) {
  const last = Math.max(0, frames - 1);
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file,
      "-vf", `select=eq(n\\,0)+eq(n\\,${last})`, "-vsync", "0",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: Buffer.concat(chunks), stderr: err }));
  });
  if (code !== 0) throw new Error(`ffmpeg extract ${file}: ${stderr}`);
  if (stdout.length < FRAME_BYTES * 2) throw new Error(`ffmpeg extract ${file}: ${stdout.length} bytes`);
  return [stdout.subarray(0, FRAME_BYTES), stdout.subarray(FRAME_BYTES, FRAME_BYTES * 2)];
}

function startFrameReader(file) {
  const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
  let stderr = "";
  child.stderr.on("data", (chunk) => (stderr += chunk));
  const iterator = child.stdout[Symbol.asyncIterator]();
  const chunks = [];
  let buffered = 0;
  const closed = new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg decode ${file}: ${stderr.slice(-2000)}`));
    });
  });
  return {
    async read() {
      while (buffered < FRAME_BYTES) {
        const { done, value } = await iterator.next();
        if (done) return { done: true };
        chunks.push(value);
        buffered += value.length;
      }
      const parts = [];
      let need = FRAME_BYTES;
      while (need > 0) {
        const chunk = chunks[0];
        if (chunk.length <= need) {
          parts.push(chunk);
          chunks.shift();
          buffered -= chunk.length;
          need -= chunk.length;
        } else {
          parts.push(chunk.subarray(0, need));
          chunks[0] = chunk.subarray(need);
          buffered -= need;
          need = 0;
        }
      }
      return { done: false, value: parts.length === 1 ? parts[0] : Buffer.concat(parts, FRAME_BYTES) };
    },
    close: () => closed,
  };
}

function windowMae(a, b) {
  let sum = 0, n = 0;
  for (let y = WINDOW.y0; y < WINDOW.y1; y++) for (let x = WINDOW.x0; x < WINDOW.x1; x++) {
    const o = (y * W + x) * 3;
    sum += (Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])) / 3;
    n++;
  }
  return sum / Math.max(1, n);
}

const SCW = STRUCT_CROP.x1 - STRUCT_CROP.x0;
const SCH = STRUCT_CROP.y1 - STRUCT_CROP.y0;
const SOBEL_X = [-1 / 8, 0, 1 / 8, -2 / 8, 0, 2 / 8, -1 / 8, 0, 1 / 8];
const SOBEL_Y = [-1 / 8, -2 / 8, -1 / 8, 0, 0, 0, 1 / 8, 2 / 8, 1 / 8];

function cropLuma(frame) {
  const luma = Buffer.alloc(SCW * SCH);
  for (let y = 0; y < SCH; y++) for (let x = 0; x < SCW; x++) {
    const o = ((y + STRUCT_CROP.y0) * W + (x + STRUCT_CROP.x0)) * 3;
    luma[y * SCW + x] = Math.round(0.299 * frame[o] + 0.587 * frame[o + 1] + 0.114 * frame[o + 2]);
  }
  return luma;
}

async function sobelEdges(frame) {
  const luma = cropLuma(frame);
  const gx = await sharp(luma, { raw: { width: SCW, height: SCH, channels: 1 } })
    .convolve({ width: 3, height: 3, kernel: SOBEL_X, scale: 1, offset: 128 }).raw().toBuffer();
  const gy = await sharp(luma, { raw: { width: SCW, height: SCH, channels: 1 } })
    .convolve({ width: 3, height: 3, kernel: SOBEL_Y, scale: 1, offset: 128 }).raw().toBuffer();
  const stride = gx.length / (SCW * SCH);
  const edges = new Float32Array(SCW * SCH);
  for (let i = 0; i < edges.length; i++) {
    const dx = (gx[i * stride] - 128) / 2040;
    const dy = (gy[i * stride] - 128) / 2040;
    edges[i] = Math.sqrt(dx * dx + dy * dy);
  }
  return edges;
}

function dogMaskCrop(frame, dayReg) {
  const raw = new Uint8Array(SCW * SCH);
  for (let y = 0; y < SCH; y++) for (let x = 0; x < SCW; x++) {
    const o = ((y + STRUCT_CROP.y0) * W + (x + STRUCT_CROP.x0)) * 3;
    const d = Math.max(
      Math.abs(frame[o] - dayReg[o]),
      Math.abs(frame[o + 1] - dayReg[o + 1]),
      Math.abs(frame[o + 2] - dayReg[o + 2]),
    );
    if (d > 25) raw[y * SCW + x] = 1;
  }
  const r = 3;
  const horiz = new Uint8Array(SCW * SCH);
  for (let y = 0; y < SCH; y++) {
    let count = 0;
    for (let x = 0; x <= r && x < SCW; x++) count += raw[y * SCW + x];
    for (let x = 0; x < SCW; x++) {
      horiz[y * SCW + x] = count > 0 ? 1 : 0;
      if (x - r >= 0) count -= raw[y * SCW + x - r];
      if (x + r + 1 < SCW) count += raw[y * SCW + x + r + 1];
    }
  }
  const mask = new Uint8Array(SCW * SCH);
  for (let x = 0; x < SCW; x++) {
    let count = 0;
    for (let y = 0; y <= r && y < SCH; y++) count += horiz[y * SCW + x];
    for (let y = 0; y < SCH; y++) {
      mask[y * SCW + x] = count > 0 ? 1 : 0;
      if (y - r >= 0) count -= horiz[(y - r) * SCW + x];
      if (y + r + 1 < SCH) count += horiz[(y + r + 1) * SCW + x];
    }
  }
  return mask;
}

const compSeen = new Uint8Array(SCW * SCH);
const compQueue = new Int32Array(SCW * SCH);

function largestComponent(binary) {
  compSeen.fill(0);
  let largest = 0;
  for (let i = 0; i < binary.length; i++) {
    if (!binary[i] || compSeen[i]) continue;
    let sp = 0, count = 0;
    compQueue[sp++] = i;
    compSeen[i] = 1;
    while (sp) {
      const p = compQueue[--sp];
      count++;
      const x = p % SCW, y = (p - x) / SCW;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= SCW || ny < 0 || ny >= SCH) continue;
        const q = ny * SCW + nx;
        if (binary[q] && !compSeen[q]) { compSeen[q] = 1; compQueue[sp++] = q; }
      }
    }
    if (count > largest) largest = count;
  }
  return largest;
}

const binaryBuf = new Uint8Array(SCW * SCH);

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

async function analyzeClip(entry, dayEntry, dayReg) {
  const gradedFile = path.join(PACK, entry.file);
  const graded = startFrameReader(gradedFile);
  const day = dayEntry && !FLASH_ONLY ? startFrameReader(path.join(PACK, dayEntry.file)) : null;
  const diffs = [];
  const flags = [];
  let prev = null, first = null, frames = 0;
  try {
    for (;;) {
      const gradedFrame = await graded.read();
      if (gradedFrame.done) break;
      if (day) {
        const dayFrame = await day.read();
        if (dayFrame.done) throw new Error(`${entry.id}: day stream ended before graded`);
        const mask = dogMaskCrop(dayFrame.value, dayReg);
        const dayEdges = await sobelEdges(dayFrame.value);
        const gradedEdges = await sobelEdges(gradedFrame.value);
        let flagged = 0;
        for (let i = 0; i < binaryBuf.length; i++) {
          binaryBuf[i] = mask[i] && Math.abs(dayEdges[i] - gradedEdges[i]) > EDGE_DIFF_THRESHOLD ? 1 : 0;
          if (binaryBuf[i]) flagged++;
        }
        if (flagged) {
          const largest = largestComponent(binaryBuf);
          if (largest > MIN_COMPONENT_PX) flags.push({ frame: frames, pixels: flagged, largest });
        }
      }
      if (prev) diffs.push(windowMae(prev, gradedFrame.value));
      if (!first) first = Buffer.from(gradedFrame.value);
      prev = Buffer.from(gradedFrame.value);
      frames++;
    }
  } finally {
    await Promise.all([graded.close(), ...(day ? [day.close()] : [])]);
  }
  const loop = frames > 1 ? windowMae(prev, first) : 0;
  const med = median(diffs);
  const head = diffs[0] ?? 0;
  const tail = diffs[frames - 2] ?? 0;
  let dayLoop = 0, dayHead = 0, dayTail = 0;
  if (dayEntry) {
    const dayFrames = frames;
    const [dayFirst, daySecond, dayPenultimate, dayLast] = await extractFrames(path.join(PACK, dayEntry.file), [0, 1, Math.max(1, dayFrames - 2), Math.max(0, dayFrames - 1)]);
    dayHead = windowMae(daySecond, dayFirst);
    dayTail = windowMae(dayLast, dayPenultimate);
    dayLoop = windowMae(dayLast, dayFirst);
  }
  const ratio = (value) => (med > 0 ? value / med : 0);
  const headLimit = Math.max(FLASH_LIMIT * med, FLASH_LIMIT * dayHead, FLASH_FLOOR);
  const tailLimit = Math.max(FLASH_LIMIT * med, FLASH_LIMIT * dayTail, FLASH_FLOOR);
  const loopLimit = Math.max(FLASH_LIMIT * med, FLASH_LIMIT * dayLoop);
  const flash = {
    frames,
    medianWindowDiff: med,
    headDiff: head,
    tailDiff: tail,
    loopDiff: loop,
    dayHeadDiff: dayHead,
    dayTailDiff: dayTail,
    dayLoopDiff: dayLoop,
    headLimit,
    tailLimit,
    loopLimit,
    headRatio: ratio(head),
    tailRatio: ratio(tail),
    loopRatio: ratio(loop),
    loopDayRatio: dayLoop > 0 ? loop / dayLoop : 0,
    violations: [
      ...(head > headLimit ? ["head"] : []),
      ...(tail > tailLimit ? ["tail"] : []),
      ...(loop > loopLimit ? ["loop"] : []),
    ],
  };
  return {
    id: entry.id,
    file: entry.file,
    phase: entry.phase,
    structureFlags: flags,
    flash,
  };
}

async function runImageChecks(manifest) {
  const plate = await sharp(path.join(ROOT, "out/room-v2/room_v2_final.png")).removeAlpha().raw().toBuffer();
  const dayReg = registerBuffer(plate, REGISTRATION);
  const dayEntries = new Map(manifest.clips.filter((clip) => clip.phase === "day").map((clip) => [clip.id, clip]));
  const targets = manifest.clips.filter((clip) => clip.phase === "morning" || clip.phase === "evening");
  const results = [];
  for (const entry of targets) {
    const base = entry.id.replace(/__(morning|evening)$/, "");
    const dayEntry = dayEntries.get(`${base}__day`);
    const result = await analyzeClip(entry, dayEntry, dayReg);
    results.push(result);
    if (result.structureFlags.length || result.flash.violations.length) {
      console.log(`  ${entry.id}: structure flags ${result.structureFlags.length}, flash ${result.flash.violations.join(",") || "ok"}`);
    } else if (results.length % 8 === 0) {
      console.log(`  image checks ${results.length}/${targets.length}`);
    }
  }
  const structureFlags = results.reduce((sum, result) => sum + result.structureFlags.length, 0);
  const flashViolations = results.reduce((sum, result) => sum + result.flash.violations.length, 0);
  const worstHead = results.reduce((best, result) => result.flash.headRatio > best.ratio ? { id: result.id, ratio: result.flash.headRatio } : best, { id: "", ratio: 0 });
  const worstTail = results.reduce((best, result) => result.flash.tailRatio > best.ratio ? { id: result.id, ratio: result.flash.tailRatio } : best, { id: "", ratio: 0 });
  const worstLoop = results.reduce((best, result) => result.flash.loopRatio > best.ratio ? { id: result.id, ratio: result.flash.loopRatio } : best, { id: "", ratio: 0 });
  const worstLoopDay = results.reduce((best, result) => result.flash.loopDayRatio > best.ratio ? { id: result.id, ratio: result.flash.loopDayRatio } : best, { id: "", ratio: 0 });
  return {
    threshold: { edgeDiff: EDGE_DIFF_THRESHOLD, componentPx: MIN_COMPONENT_PX, flashLimit: FLASH_LIMIT, flashFloor: FLASH_FLOOR },
    window: WINDOW,
    structureCrop: STRUCT_CROP,
    clips: results,
    summary: {
      morning: results.filter((result) => result.phase === "morning").length,
      evening: results.filter((result) => result.phase === "evening").length,
      structureFlags,
      clipsWithStructureFlags: results.filter((result) => result.structureFlags.length).length,
      flashViolations,
      clipsWithFlashViolations: results.filter((result) => result.flash.violations.length).length,
      worstHead, worstTail, worstLoop, worstLoopDay,
    },
  };
}

async function extractFrames(file, indices) {
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vf", `select=${expr}`, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: Buffer.concat(chunks), stderr: err }));
  });
  if (code !== 0) throw new Error(`ffmpeg extract ${file}: ${stderr}`);
  return indices.map((_, index) => stdout.subarray(index * FRAME_BYTES, (index + 1) * FRAME_BYTES));
}

async function makeContactSheet(manifest) {
  const crop = { x0: 20, y0: 380, x1: 480, y1: 1220 };
  const tileW = 230, tileH = 420;
  const gap = 8, labelW = 120, headerTop = 54, blockLabel = 30;
  const blockH = tileH * 3 + gap * 2 + blockLabel;
  const order = ["standing", "sitting", "lying", "sleeping", "armchair"];
  const poses = order.map((pose) => {
    const day = manifest.clips.find((clip) => clip.phase === "day" && clip.poseStart === pose && clip.poseEnd === pose && clip.kind === "idle");
    if (!day) return null;
    const base = day.id.replace(/__day$/, "");
    return {
      pose,
      base,
      day,
      morning: manifest.clips.find((clip) => clip.id === `${base}__morning`),
      evening: manifest.clips.find((clip) => clip.id === `${base}__evening`),
    };
  }).filter(Boolean);
  const width = labelW + 3 * tileW + 2 * gap + 20;
  const height = headerTop + poses.length * blockH + 20;
  const canvas = sharp({ create: { width, height, channels: 3, background: { r: 20, g: 22, b: 26 } } });
  const composites = [];
  const svg = [];
  svg.push(`<text x="14" y="30" fill="#e8e8e8" font-family="Segoe UI, Arial, sans-serif" font-size="19" font-weight="bold">Mikki room v2 - day / morning / evening, dog + window crop</text>`);
  svg.push(`<text x="14" y="48" fill="#9aa3ad" font-family="Segoe UI, Arial, sans-serif" font-size="12">columns: frame 0, middle frame, last frame; each tile is ${crop.x1 - crop.x0}x${crop.y1 - crop.y0} source px</text>`);
  const colLabels = ["frame 0", "middle", "last"];
  for (let c = 0; c < 3; c++) {
    svg.push(`<text x="${labelW + c * (tileW + gap) + 6}" y="48" fill="#c8d0d8" font-family="Segoe UI, Arial, sans-serif" font-size="13">${colLabels[c]}</text>`);
  }
  let y = headerTop;
  for (const item of poses) {
    svg.push(`<text x="14" y="${y + 20}" fill="#ffffff" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="bold">${item.pose}</text>`);
    svg.push(`<text x="${labelW}" y="${y + 20}" fill="#8fb7d8" font-family="Segoe UI, Arial, sans-serif" font-size="13">${item.base}</text>`);
    const rows = [
      ["day", item.day],
      ["morning", item.morning],
      ["evening", item.evening],
    ];
    for (let r = 0; r < rows.length; r++) {
      const [name, entry] = rows[r];
      const top = y + blockLabel + r * (tileH + gap);
      svg.push(`<text x="14" y="${top + tileH / 2}" fill="#cfd6de" font-family="Segoe UI, Arial, sans-serif" font-size="14">${name}</text>`);
      if (!entry) {
        svg.push(`<rect x="${labelW}" y="${top}" width="${3 * tileW + 2 * gap}" height="${tileH}" fill="#2b3038"/>`);
        svg.push(`<text x="${labelW + 12}" y="${top + 24}" fill="#7f8892" font-family="Segoe UI, Arial, sans-serif" font-size="14">no ${name} copy</text>`);
        continue;
      }
      const frames = Math.round(entry.durationSec * FPS);
      const indices = [...new Set([0, Math.floor((frames - 1) / 2), Math.max(0, frames - 1)])];
      const buffers = await extractFrames(path.join(PACK, entry.file), indices);
      for (let c = 0; c < 3; c++) {
        const tile = await sharp(buffers[c], { raw: { width: W, height: H, channels: 3 } })
          .extract({ left: crop.x0, top: crop.y0, width: crop.x1 - crop.x0, height: crop.y1 - crop.y0 })
          .resize(tileW, tileH)
          .png().toBuffer();
        composites.push({ input: tile, left: labelW + c * (tileW + gap), top });
      }
    }
    y += blockH;
  }
  svg.push(`<text x="14" y="${height - 6}" fill="#6f7882" font-family="Segoe UI, Arial, sans-serif" font-size="11">frame 0 and last are the shared graded pose canon; the checks compare all frames of the 32 morning and 32 (+MK-S-19) evening copies.</text>`);
  const overlay = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">${svg.join("")}</svg>`);
  await canvas.composite([...composites, { input: overlay, left: 0, top: 0 }]).png({ compressionLevel: 6 }).toFile(path.join(PACK, "contact-sheet.png"));
  return path.join(PACK, "contact-sheet.png");
}

const enginePhase = (phase) => (phase === "winddown" || phase === "bedtime" ? "BEDTIME" : phase.toUpperCase());

const files = [...new Set(manifest.clips.map((clip) => clip.file))].sort();
const media = {};
for (const file of files) {
  const full = path.join(PACK, file);
  const info = await probe(full);
  const size = statSync(full).size;
  media[file] = {
    ...info,
    bytes: size,
    mb: size / 1e6,
    bitrateMbps: info.duration > 0 ? (size * 8) / info.duration / 1e6 : null,
  };
}

const durationErrors = [];
for (const clip of manifest.clips) {
  const info = media[clip.file];
  if (Math.abs(info.duration - clip.durationSec) > 0.3) {
    durationErrors.push({ id: clip.id, manifest: clip.durationSec, ffprobe: info.duration });
  }
}

const mediaIssues = [];
for (const [file, info] of Object.entries(media)) {
  if (info.width !== W || info.height !== H) mediaIssues.push(`${file}: ${info.width}x${info.height}`);
  if (info.codec !== "h264") mediaIssues.push(`${file}: codec ${info.codec}`);
  if (info.pixFmt !== "yuv420p") mediaIssues.push(`${file}: pix_fmt ${info.pixFmt}`);
  if (info.fps !== "24/1") mediaIssues.push(`${file}: fps ${info.fps}`);
  if (info.colorSpace !== "bt709" || info.primaries !== "bt709" || info.transfer !== "bt709" || info.range !== "tv") {
    mediaIssues.push(`${file}: colour tags ${info.colorSpace}/${info.primaries}/${info.transfer}/${info.range}`);
  }
}

const phases = [...new Set(manifest.clips.map((clip) => enginePhase(clip.phase)))].sort();
const phaseSummary = {};
for (const phase of phases) {
  const clips = manifest.clips.filter((clip) => enginePhase(clip.phase) === phase);
  const phaseFiles = [...new Set(clips.map((clip) => clip.file))];
  const kinds = {};
  for (const clip of clips) kinds[clip.kind] = (kinds[clip.kind] ?? 0) + 1;
  const bytes = phaseFiles.reduce((sum, file) => sum + media[file].bytes, 0);
  phaseSummary[phase] = { entries: clips.length, files: phaseFiles.length, mb: bytes / 1e6, kinds };
}

const poseGraph = {};
for (const phase of phases) {
  const clips = manifest.clips.filter((clip) => enginePhase(clip.phase) === phase);
  const idles = clips.filter((clip) => clip.kind === "idle" && clip.poseStart === clip.poseEnd);
  const idlePoses = new Set(idles.map((clip) => clip.poseStart));
  const poseSet = new Set();
  const edges = [];
  for (const clip of clips) {
    poseSet.add(clip.poseStart); poseSet.add(clip.poseEnd);
    if (clip.kind === "transition") edges.push([clip.poseStart, clip.poseEnd, clip.id]);
  }
  const reachable = new Set(idlePoses);
  let changed = true;
  while (changed) {
    changed = false;
    for (const [from, to] of edges) if (reachable.has(from) && !reachable.has(to)) { reachable.add(to); changed = true; }
  }
  const missingIdle = [...reachable].filter((pose) => pose !== "empty" && !idlePoses.has(pose));
  const emptyReachable = reachable.has("empty");
  const exit = clips.some((clip) => clip.poseStart === "empty" && clip.poseEnd !== "empty" && clip.kind === "transition");
  const transitions = clips.filter((clip) => clip.kind === "transition").map((clip) => ({
    id: clip.id, from: clip.poseStart, to: clip.poseEnd,
    fromExists: poseSet.has(clip.poseStart), toExists: poseSet.has(clip.poseEnd),
  }));
  poseGraph[phase] = {
    idles: [...idlePoses].sort(), reachable: [...reachable].sort(), missingIdle,
    emptyReachable, exitPresent: exit, transitions,
  };
}

const seams = {};
for (const phase of phases) {
  const clips = manifest.clips.filter((clip) => enginePhase(clip.phase) === phase);
  const phaseFiles = [...new Set(clips.map((clip) => clip.file))];
  const cache = new Map();
  for (const file of phaseFiles) {
    const frames = Math.round(media[file].duration * FPS);
    cache.set(file, await extractFirstLast(path.join(PACK, file), frames));
  }
  const poses = new Map();
  for (const clip of clips) {
    if (!poses.has(clip.poseEnd)) poses.set(clip.poseEnd, []);
    poses.get(clip.poseEnd).push(clip);
  }
  const rows = [];
  for (const [pose, ending] of poses) {
    const starting = clips.filter((clip) => clip.poseStart === pose);
    if (!starting.length) continue;
    let maxDog = 0, maxFull = 0, count = 0, crossRoom = 0, maxCrossDog = 0;
    for (const a of ending) {
      const aFrames = cache.get(a.file);
      for (const b of starting) {
        const bFrames = cache.get(b.file);
        const dog = mae(aFrames[1], bFrames[0], DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);
        const full = mae(aFrames[1], bFrames[0]);
        maxDog = Math.max(maxDog, dog); maxFull = Math.max(maxFull, full); count++;
        const aRoom = a.phase === "night" ? "night" : "day";
        const bRoom = b.phase === "night" ? "night" : "day";
        if (aRoom !== bRoom) { crossRoom++; maxCrossDog = Math.max(maxCrossDog, dog); }
      }
    }
    rows.push({ pose, pairs: count, maxDog, maxFull, crossRoomPairs: crossRoom, maxCrossDog });
  }
  seams[phase] = rows;
  cache.clear();
}

console.log(FLASH_ONLY ? "Running flash checks..." : "Running structure + flash checks...");
const imageChecks = await runImageChecks(manifest);
writeFileSync(path.join(PACK, "IMAGE_CHECK.json"), `${JSON.stringify(imageChecks, null, 2)}\n`, "utf8");
let contactSheet = null;
if (WANT_CONTACT && !FLASH_ONLY) {
  console.log("Building contact sheet...");
  contactSheet = path.relative(PACK, await makeContactSheet(manifest)).replaceAll("\\", "/");
}

const totalBytes = files.reduce((sum, file) => sum + media[file].bytes, 0);
const check = {
  generatedAt: new Date().toISOString(),
  manifestEntries: manifest.clips.length,
  uniqueFiles: files.length,
  totalBytes,
  totalMB: totalBytes / 1e6,
  totalMiB: totalBytes / 1048576,
  durationErrors,
  mediaIssues,
  phaseSummary,
  poseGraph,
  seams,
  imageChecks: imageChecks.summary,
  contactSheet,
  maxBitrate: Object.entries(media).reduce((best, [file, info]) => info.bitrateMbps > best.mbps ? { file, mbps: info.bitrateMbps } : best, { file: "", mbps: 0 }),
};
writeFileSync(path.join(PACK, "CHECK.json"), `${JSON.stringify(check, null, 2)}\n`, "utf8");

const lines = [];
lines.push("# Mikki room-v2 pack check", "");
lines.push(`- entries: ${check.manifestEntries}; unique files: ${check.uniqueFiles}`);
lines.push(`- total: ${check.totalMB.toFixed(2)} MB (${check.totalMiB.toFixed(2)} MiB)`);
lines.push(`- duration mismatches (>0.3s): ${durationErrors.length}`);
lines.push(`- media issues: ${mediaIssues.length}`);
lines.push(`- max bitrate: ${check.maxBitrate.mbps.toFixed(2)} Mbps (${check.maxBitrate.file})`);
lines.push("", "## Structure and flash checks", "");
lines.push(`- structure: Sobel edge difference > ${imageChecks.threshold.edgeDiff} inside the dog mask, connected region > ${imageChecks.threshold.componentPx} px; **${imageChecks.summary.structureFlags} flags** in ${imageChecks.summary.clipsWithStructureFlags} clips`);
lines.push(`- flash: head/tail window diff <= max(${imageChecks.threshold.flashLimit}x median, ${imageChecks.threshold.flashLimit}x the untouched day copy's decoded step, ${imageChecks.threshold.flashFloor} absolute floor); loop seam <= max(${imageChecks.threshold.flashLimit}x median, ${imageChecks.threshold.flashLimit}x the day copy's decoded seam). **${imageChecks.summary.flashViolations} violations** in ${imageChecks.summary.clipsWithFlashViolations} clips`);
lines.push(`- worst head ratio ${imageChecks.summary.worstHead.ratio.toFixed(2)} (${imageChecks.summary.worstHead.id}); worst tail ratio ${imageChecks.summary.worstTail.ratio.toFixed(2)} (${imageChecks.summary.worstTail.id}); worst loop ratio vs median ${imageChecks.summary.worstLoop.ratio.toFixed(2)} (${imageChecks.summary.worstLoop.id}); worst loop vs day seam ${imageChecks.summary.worstLoopDay.ratio.toFixed(2)} (${imageChecks.summary.worstLoopDay.id})`);
if (contactSheet) lines.push(`- contact sheet: \`${contactSheet}\``);
lines.push("", "## Phase summary (engine aliases applied)", "");
lines.push("| phase | entries | unique files | MB | kinds |");
lines.push("|---|---:|---:|---:|---|");
for (const [phase, row] of Object.entries(phaseSummary)) {
  lines.push(`| ${phase} | ${row.entries} | ${row.files} | ${row.mb.toFixed(2)} | ${JSON.stringify(row.kinds)} |`);
}
lines.push("", "## Pose graph", "");
for (const [phase, row] of Object.entries(poseGraph)) {
  lines.push(`- ${phase}: idles ${row.idles.join(", ")}; reachable ${row.reachable.join(", ")}; missing idle ${row.missingIdle.length ? row.missingIdle.join(", ") : "none"}; empty exit ${row.exitPresent}; transitions ${row.transitions.map((t) => `${t.from}->${t.to}`).join(", ")}`);
}
lines.push("", "## Seam steps (decoded last vs first frame, same pose)", "");
lines.push("| phase | pose | pairs | max dog MAE | max full MAE | cross-room pairs | max cross-room dog |");
lines.push("|---|---|---:|---:|---:|---:|---:|");
for (const [phase, rows] of Object.entries(seams)) {
  for (const row of rows) lines.push(`| ${phase} | ${row.pose} | ${row.pairs} | ${row.maxDog.toFixed(3)} | ${row.maxFull.toFixed(3)} | ${row.crossRoomPairs} | ${row.maxCrossDog.toFixed(3)} |`);
}
writeFileSync(path.join(PACK, "CHECK.md"), `${lines.join("\n")}\n`, "utf8");
console.log(lines.join("\n"));
