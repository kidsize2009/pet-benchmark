#!/usr/bin/env node
// Exports out/packs/mikki_room_v2/grade/ (JSON + textures + reference frames)
// for GPU grading of the shipped day clips to morning/evening.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, readdir, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import {
  FPS, FRAME_BYTES, H, NPIX, W,
  buildPlateGateMask, buildPlateGlassCore, buildPlateTargetGlass, buildRegistered,
  buildRoomV2Models, dogMaskFor, extendTargetGlass, gradeFrame, keyPx, windowAlphaFor,
} from "./room_v2_grade.mjs";
import { applyGradeKit, loadGradeKit } from "./grade_kit_apply.mjs";
import { writePng16 } from "./png16.mjs";

const req = createRequire(import.meta.url);
const ffmpeg = req("ffmpeg-static");
const ROOT = process.cwd();
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const GRADE = path.join(PACK, "grade");
const REF = path.join(GRADE, "reference");
const TRANSFORM = { s: 0.9775, tx: 0, ty: 0 };

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const luma = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;

function probeDuration(file) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-hide_banner", "-i", file], { windowsHide: true });
    let err = "";
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", () => {
      const match = err.match(/Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/);
      if (!match) reject(new Error(`ffmpeg duration ${file}`));
      else resolve(Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]));
    });
  });
}

function extractFrame(file, index) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vf", `select=eq(n\\,${index})`, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => (code ? reject(new Error(err)) : resolve(Buffer.concat(chunks).subarray(0, FRAME_BYTES))));
  });
}

async function writePng(buffer, file, channels = 3) {
  await sharp(buffer, { raw: { width: W, height: H, channels } }).png({ compressionLevel: 9 }).toFile(file);
}

async function write16Png(values, file) {
  const enc = new Uint16Array(NPIX * 3);
  for (let p = 0; p < NPIX; p++) for (let c = 0; c < 3; c++) {
    const v = clamp(values[c][p], 0.6, 1.6);
    enc[p * 3 + c] = Math.round(((v - 0.6) / 1.0) * 65535);
  }
  writePng16(file, W, H, enc);
}

function medianOf(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

async function main() {
  await mkdir(REF, { recursive: true });
  const report = JSON.parse(await readFile(path.join(PACK, "export-report.json"), "utf8"));
  const models = await buildRoomV2Models({
    dayPath: path.join(ROOT, "out/room-v2/room_v2_final.png"),
    morningPath: path.join(ROOT, "out/room-v2/room_v2_morning.png"),
    eveningPath: path.join(ROOT, "out/room-v2/room_v2_evening.png"),
  });
  const regs = buildRegistered({
    day: models.day, target: models.targets.morning, gains: { v2a: models.models.morning.gain25 },
    win: models.win, ...TRANSFORM,
  });
  const regsE = buildRegistered({
    day: models.day, target: models.targets.evening, gains: { v3: models.models.evening.gainV3 },
    win: models.win, ...TRANSFORM,
  });

  const gate = buildPlateGateMask(models.win.windowMask, 1, 1);
  const targetMorning = extendTargetGlass(regs.targetReg, regs.sourceReg, regs.fillReg);
  const targetEvening = extendTargetGlass(regsE.targetReg, regsE.sourceReg, regsE.fillReg);
  const mask8 = Buffer.alloc(NPIX);
  for (let p = 0; p < NPIX; p++) mask8[p] = Math.round(clamp(gate[p], 0, 1) * 255);
  await writePng(mask8, path.join(GRADE, "window_mask.png"), 1);
  await writePng(targetMorning, path.join(GRADE, "target_glass_morning.png"));
  await writePng(targetEvening, path.join(GRADE, "target_glass_evening.png"));
  await write16Png(models.models.morning.gain25, path.join(GRADE, "lightmap_morning.png"));
  await write16Png(models.models.evening.gainV3, path.join(GRADE, "lightmap_evening.png"));

  const lutJson = (luts) => luts.map((lut) => Array.from(lut, (v) => Number(v.toFixed(6))));
  const regJson = {};
  const manifest = JSON.parse(await readFile(path.join(PACK, "manifest.json"), "utf8"));
  for (const entry of manifest.clips) {
    const base = entry.id.replace(/__(morning|evening|night)$/, "");
    regJson[entry.id] = { ...TRANSFORM, file: entry.file };
    if (!regJson[base]) regJson[base] = { ...TRANSFORM };
  }
  for (const entry of [...(report.armchairClips ?? []), ...(report.nightClips ?? [])]) regJson[entry.id] = regJson[entry.id] ?? { ...TRANSFORM };
  regJson.default = { ...TRANSFORM };

  const gradeJson = {
    version: 1,
    pack: "mikki_room_v2",
    phases: ["morning", "evening"],
    order: ["tone_curve", "matrix_offset", "light_map", "window_composite"],
    tone_curves: {
      morning: lutJson(models.models.morning.luts),
      evening: lutJson(models.models.evening.luts),
    },
    matrix: {
      morning: models.models.morning.m,
      evening: models.models.evening.m,
    },
    offset: { morning: [0, 0, 0], evening: [0, 0, 0] },
    light_map: {
      morning: { file: "lightmap_morning.png", width: W, height: H, encoding: { type: "uint16", offset: 0.6, scale: 1.0 } },
      evening: { file: "lightmap_evening.png", width: W, height: H, encoding: { type: "uint16", offset: 0.6, scale: 1.0 } },
      sampling: "bilinear; value = 0.6 + (code / 65535) * 1.0",
    },
    window: {
      mask: { file: "window_mask.png", width: W, height: H, encoding: "uint8", value: "code / 255" },
      target_glass: {
        morning: { file: "target_glass_morning.png", width: W, height: H, encoding: "uint8 RGB", sampling: "identity (registered clip space; the pack registration is constant)" },
        evening: { file: "target_glass_evening.png", width: W, height: H, encoding: "uint8 RGB", sampling: "identity (registered clip space; the pack registration is constant)" },
      },
      key: {
        formula: "max(blue, green, cloud); s(v)=clamp01(v); blue=s((b-r+3)/14)*s((l-60)/50)*s((b-g+12)/16); green=s((g-b-15)/25)*s((g-r+14)/18)*s((l-80)/50); cloud=s((l-160)/45)*s((60-sat)/24)*s((b-r+45)/22); l=(r+g+b)/3; sat=max(r,g,b)-min(r,g,b)",
        blue: { bMinusR: 3, bMinusRRange: 14, lOffset: -60, lRange: 50, bMinusG: 12, bMinusGRange: 16 },
        green: { gMinusB: -15, gMinusBRange: 25, gMinusR: 14, gMinusRRange: 18, lOffset: -80, lRange: 50 },
        cloud: { lOffset: -160, lRange: 45, satMax: 60, satRange: 24, bMinusR: 45, bMinusRRange: 22 },
        thresholds: { lo: 0.08, hi: 0.32, smoothstep: true },
      },
      luma_weight: 0.5,
      dog_rejection: {
        rule: "dog = max(|day - day_frame_0|_channels) > 25, then dilate 3 px; alpha = 0 on dog",
        threshold: 25,
        dilate: 3,
        reference: "the day clip's own frame 0 (the start canon); the app may bind it as a second texture",
      },
      wood_rejection: {
        rule: "alpha *= window_mask (registered soft plate glass mask); mullions, frame and armchair are outside it",
      },
      registration: "X = 360 + (x-360)*s + tx; Y = 640 + (y-640)*s + ty (bilinear)",
    },
    registration: regJson,
    blend: {
      windowMinutes: [30, 40],
      space: "linear light: decode sRGB to linear, lerp day/evening linear RGB, encode back",
      continuous: ["tone curve output", "matrix output", "light map", "target glass colour"],
      switch: ["dog mask at mix >= 0.5", "no switch needed for the static wood/window mask"],
      note: "Do not blend in sRGB (mid-transition darkens). Blend the two graded outputs per frame with one mix factor; the window alpha and registration are static.",
    },
  };
  await writeFile(path.join(GRADE, "grade.json"), `${JSON.stringify(gradeJson, null, 2)}\n`, "utf8");

  // Single-frame key flicker vs a 9-frame median, on the glass core.
  const core = regsMorningCore(regs);
  const coreIdx = [];
  for (let p = 0; p < NPIX; p++) if (core[p]) coreIdx.push(p);
  const flickerClips = ["MK-S-01", "MK-S-03", "MK-S-20", "MK-S-13", "MK-S-19", "MK-V-03"];
  let singleMean = 0, singleMax = 0, medMean = 0, medMax = 0;
  const flickerRows = [];
  for (const id of flickerClips) {
    const file = path.join(PACK, "clips", `${id}.mp4`);
    const duration = await probeDuration(file);
    const frames = Math.round(duration * FPS);
    const keys = [];
    for (let i = 0; i < frames; i++) {
      const frame = await extractFrame(file, i);
      const k = new Uint8Array(coreIdx.length);
      for (let j = 0; j < coreIdx.length; j++) {
        const o = coreIdx[j] * 3;
        k[j] = Math.round(255 * keyPx(frame[o], frame[o + 1], frame[o + 2]));
      }
      keys.push(k);
    }
    const single = { mean: 0, max: 0, n: 0 };
    for (let i = 1; i < frames; i++) for (let j = 0; j < coreIdx.length; j++) {
      const d = Math.abs(keys[i][j] - keys[i - 1][j]);
      single.mean += d; single.max = Math.max(single.max, d); single.n++;
    }
    const med = [];
    for (let i = 0; i < frames; i++) {
      const k = new Uint8Array(coreIdx.length);
      for (let j = 0; j < coreIdx.length; j++) {
        const vals = [];
        for (let t = Math.max(0, i - 4); t <= Math.min(frames - 1, i + 4); t++) vals.push(keys[t][j]);
        k[j] = medianOf(vals);
      }
      med.push(k);
    }
    const m = { mean: 0, max: 0, n: 0 };
    for (let i = 1; i < frames; i++) for (let j = 0; j < coreIdx.length; j++) {
      const d = Math.abs(med[i][j] - med[i - 1][j]);
      m.mean += d; m.max = Math.max(m.max, d); m.n++;
    }
    const row = {
      clip: id, frames,
      singleMean: single.mean / Math.max(1, single.n), singleMax: single.max,
      medianMean: m.mean / Math.max(1, m.n), medianMax: m.max,
    };
    flickerRows.push(row);
    singleMean = Math.max(singleMean, row.singleMean); singleMax = Math.max(singleMax, row.singleMax);
    medMean = Math.max(medMean, row.medianMean); medMax = Math.max(medMax, row.medianMax);
  }
  const maskStat = await stat(path.join(GRADE, "window_mask.png"));
  const flicker = {
    clips: flickerRows,
    singleMaxMean: singleMean, singleMax,
    medianMaxMean: medMean, medianMax: medMax,
    visible: singleMean > 1.5 || singleMax > 12,
    shaderAlternative: singleMean > 1.5 || singleMax > 12
      ? { type: "static_key", texture: "window_mask.png", bytes: maskStat.size, note: "Use the registered plate mask as alpha; skip the per-frame key." }
      : null,
  };

  // Reference frames and the reference-implementation comparison.
  const refClips = ["MK-S-01", "MK-S-03", "MK-S-13", "MK-S-19", "MK-V-03", "MK-S-20"];
  const kit = await loadGradeKit(GRADE);
  const maeRows = [];
  const refDir = REF;
  for (const id of refClips) {
    const dayFile = path.join(PACK, "clips", `${id}.mp4`);
    const morningFile = path.join(PACK, "clips", `${id}__morning.mp4`);
    const eveningFile = path.join(PACK, "clips", `${id}__evening.mp4`);
    const duration = await probeDuration(dayFile);
    const total = Math.round(duration * FPS);
    const frameSet = [...new Set([0, 30, 60, total - 1].filter((v) => v >= 0 && v < total))];
    const ref0 = await extractFrame(dayFile, 0);
    for (const index of frameSet) {
      const day = await extractFrame(dayFile, index);
      await writePng(day, path.join(refDir, `${id}_${index}_day.png`));
      const occl = dogMaskFor(day, ref0);
      for (let y = 0; y < 640; y++) for (let x = 0; x < W; x++) occl[y * W + x] = 0;
      const alphaM = windowAlphaFor(day, regs.regionReg, occl, { gate: regs.gateReg });
      const alphaE = windowAlphaFor(day, regsE.regionReg, occl, { gate: regsE.gateReg });
      const offlineM = gradeFrame(day, models.models.morning.luts, models.models.morning.m, regs.gainsReg.v2a, alphaM, occl, targetMorning);
      const offlineE = gradeFrame(day, models.models.evening.luts, models.models.evening.m, regsE.gainsReg.v3, alphaE, occl, targetEvening);
      for (const [phase, file, offline] of [["morning", morningFile, offlineM], ["evening", eveningFile, offlineE]]) {
        try { await stat(file); } catch { continue; }
        await writePng(offline, path.join(refDir, `${id}_${index}_${phase}.png`));
        const applied = applyGradeKit(day, ref0, id, phase, kit);
        const regions = {
          whole: (p) => true,
          window: (p) => { const x = p % W, y = (p - x) / W; return x >= 20 && x < 200 && y >= 380 && y < 1050; },
          cushion: (p) => { const x = p % W, y = (p - x) / W; return x >= 60 && x < 460 && y >= 720 && y < 1160; },
          wall: (p) => { const x = p % W, y = (p - x) / W; return x >= 200 && x < 260 && y >= 600 && y < 900; },
        };
        for (const [name, test] of Object.entries(regions)) {
          let sum = 0, count = 0;
          for (let p = 0; p < NPIX; p++) {
            if (!test(p)) continue;
            const o = p * 3;
            sum += Math.abs(applied[o] - offline[o]) + Math.abs(applied[o + 1] - offline[o + 1]) + Math.abs(applied[o + 2] - offline[o + 2]);
            count += 3;
          }
          maeRows.push({ clip: id, frame: index, phase, region: name, mae: sum / Math.max(1, count) });
        }
      }
    }
  }

  const sizes = {};
  for (const name of ["grade.json", "window_mask.png", "target_glass_morning.png", "target_glass_evening.png", "lightmap_morning.png", "lightmap_evening.png"]) {
    sizes[name] = (await stat(path.join(GRADE, name))).size;
  }
  let refBytes = 0;
  for (const entry of await readdir(REF)) refBytes += (await stat(path.join(REF, entry))).size;
  const summary = {
    generatedAt: new Date().toISOString(),
    transform: TRANSFORM,
    sizes,
    referenceBytes: refBytes,
    referenceFiles: (await readdir(REF)).length,
    flicker,
    mae: maeRows,
    maeMax: {
      whole: Math.max(...maeRows.filter((r) => r.region === "whole").map((r) => r.mae)),
      window: Math.max(...maeRows.filter((r) => r.region === "window").map((r) => r.mae)),
      cushion: Math.max(...maeRows.filter((r) => r.region === "cushion").map((r) => r.mae)),
      wall: Math.max(...maeRows.filter((r) => r.region === "wall").map((r) => r.mae)),
    },
  };
  await writeFile(path.join(GRADE, "REPORT.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  const md = [
    "# Grade kit",
    "",
    "| file | bytes |",
    "|---|---:|",
    ...Object.entries(sizes).map(([n, b]) => `| ${n} | ${b} |`),
    `| reference/ (${summary.referenceFiles} PNG) | ${refBytes} |`,
    "",
    "## Single-frame key vs 9-frame median",
    "",
    "| clip | frames | single mean | single max | median-9 mean | median-9 max |",
    "|---|---:|---:|---:|---:|---:|",
    ...flickerRows.map((r) => `| ${r.clip} | ${r.frames} | ${r.singleMean.toFixed(2)} | ${r.singleMax} | ${r.medianMean.toFixed(2)} | ${r.medianMax} |`),
    "",
    `flicker visible: **${flicker.visible}**${flicker.shaderAlternative ? `; propose static key (${flicker.shaderAlternative.bytes} B)` : ""}`,
    "",
    "## Reference implementation MAE",
    "",
    "| region | max MAE | target |",
    "|---|---:|---:|",
    `| whole | ${summary.maeMax.whole.toFixed(3)} | < 1.5 |`,
    `| window | ${summary.maeMax.window.toFixed(3)} | < 3 |`,
    `| cushion | ${summary.maeMax.cushion.toFixed(3)} | - |`,
    `| wall | ${summary.maeMax.wall.toFixed(3)} | - |`,
    "",
  ];
  await writeFile(path.join(GRADE, "REPORT.md"), `${md.join("\n")}\n`, "utf8");
  console.log(JSON.stringify(summary, null, 2));
}

function regsMorningCore() {
  // Registered 4 px erosion of the plate glass (clip space).
  return arguments[0].sourceReg;
}

main().catch((error) => { console.error(error); process.exit(1); });
