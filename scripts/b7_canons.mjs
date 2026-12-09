#!/usr/bin/env node
// Batch 7 stage A -> canon: build day_standing_toy from the best toy take and
// prepare the other canons used by stage B. The toy take is already dezoomed
// against the room and pasted on the empty-room plate; this applies the dezoom
// border fill (protecting dog + toy) and verifies the room outside the subject
// zone is exactly the plate again.
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import {
  H,
  W,
  dilate,
  readRgb,
  validMaskForAffine,
  writeMask,
  writeRgb,
} from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "out", "base-pack", "b7");
const BOOKEND = path.join(OUT, "bookend");
const CANON = path.join(BOOKEND, "canon");
const CANON_MASKS = path.join(CANON, "masks");
const CROPS = path.join(OUT, "canons-crops");
const METRICS = path.join(OUT, "canon_metrics.json");
const PLATE = path.join(ROOT, "out", "base-pack", "b4", "plates", "day_empty.png");
const B1_CANON = path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon");
const STAGE = path.join(OUT, "poses", "metrics.json");

const COPY_CANONS = ["day_standing", "day_sitting", "day_lying", "day_sleeping"];

async function exists(file) {
  try {
    await readFile(file);
    return true;
  } catch {
    return false;
  }
}

function loadMask(data, channels) {
  let max = 0;
  for (let p = 0; p < W * H; p += 1) {
    const o = p * channels;
    const luma = channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
    if (luma > max) max = luma;
  }
  const threshold = max <= 1 ? 0.5 : 127;
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * channels;
    const luma = channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
    mask[p] = luma > threshold ? 1 : 0;
  }
  return mask;
}

async function readMask(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== W || info.height !== H) throw new Error(`${file}: ${info.width}x${info.height}`);
  return loadMask(data, info.channels);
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

function crop3x(srcFile, outFile, box, pad = 24) {
  const left = Math.max(0, box.minx - pad);
  const top = Math.max(0, box.miny - pad);
  const width = Math.min(W - left, box.width + pad * 2);
  const height = Math.min(H - top, box.height + pad * 2);
  return sharp(srcFile)
    .extract({ left, top, width, height })
    .resize(width * 3, height * 3, { kernel: "lanczos3" })
    .jpeg({ quality: 92 })
    .toFile(outFile)
    .then(() => ({ left, top, width, height }));
}

async function main() {
  await mkdir(CANON, { recursive: true });
  await mkdir(CANON_MASKS, { recursive: true });
  await mkdir(CROPS, { recursive: true });

  const records = [];
  for (const name of COPY_CANONS) {
    const source = path.join(B1_CANON, `${name}.png`);
    const target = path.join(CANON, `${name}.png`);
    if (!(await exists(source))) throw new Error(`missing base canon ${source}`);
    await copyFile(source, target);
    records.push({ name, source: path.relative(ROOT, source).replaceAll("\\", "/"), canon: path.relative(ROOT, target).replaceAll("\\", "/") });
  }
  await copyFile(PLATE, path.join(CANON, "day_empty.png"));

  const stage = JSON.parse(await readFile(STAGE, "utf8"));
  if (!stage.best?.passes) throw new Error("b7_canons: no passing day_standing_toy take; refusing to build the canon");
  const source = stage.results.find((result) => result.key === stage.best.key);
  if (!source) throw new Error("b7_canons: best result not found");

  const alignedFile = path.resolve(ROOT, source.frames.aligned);
  const subjectMaskFile = path.resolve(ROOT, source.masks.subject_aligned);
  const zoneFile = path.resolve(ROOT, source.masks.zone);
  const aligned = await readRgb(alignedFile);
  const subject = await readMask(subjectMaskFile);
  const zone = await readMask(zoneFile);
  const plate = await readRgb(PLATE);
  if (aligned.width !== W || aligned.height !== H) throw new Error(`${alignedFile}: ${aligned.width}x${aligned.height}`);

  const valid = validMaskForAffine(source.dezoom.affine, W, H);
  const protect = dilate(subject, W, H, 6);
  const data = Buffer.from(aligned.data);
  let filled = 0;
  for (let p = 0; p < valid.length; p += 1) {
    if (valid[p] || protect[p]) continue;
    const o = p * 3;
    data[o] = plate.data[o];
    data[o + 1] = plate.data[o + 1];
    data[o + 2] = plate.data[o + 2];
    filled += 1;
  }

  let maxOutside = 0;
  let maeSum = 0;
  let outsidePixels = 0;
  for (let p = 0; p < zone.length; p += 1) {
    if (zone[p]) continue;
    const o = p * 3;
    let diff = 0;
    for (let c = 0; c < 3; c += 1) diff = Math.max(diff, Math.abs(data[o + c] - plate.data[o + c]));
    if (diff > maxOutside) maxOutside = diff;
    maeSum += diff;
    outsidePixels += 1;
  }
  if (maxOutside !== 0) throw new Error(`day_standing_toy: room outside subject zone max ${maxOutside}`);

  const canonFile = path.join(CANON, "day_standing_toy.png");
  await writeRgb(data, W, H, canonFile);
  const canonMaskFile = path.join(CANON_MASKS, "day_standing_toy_subject.png");
  await writeMask(subject, W, H, canonMaskFile);
  const dogBox = bbox(subject);
  const crop = await crop3x(canonFile, path.join(CROPS, "day_standing_toy_canon_3x.jpg"), dogBox);

  const record = {
    name: "day_standing_toy",
    source_take: source.key,
    source_aligned: source.frames.aligned,
    canon: path.relative(ROOT, canonFile).replaceAll("\\", "/"),
    canon_subject_mask: path.relative(ROOT, canonMaskFile).replaceAll("\\", "/"),
    crop3x: path.relative(ROOT, path.join(CROPS, "day_standing_toy_canon_3x.jpg")).replaceAll("\\", "/"),
    dezoom: source.dezoom,
    border_fill: { pixels: filled, source: "out/base-pack/b4/plates/day_empty.png" },
    room_outside_zone: { max: maxOutside, mae: outsidePixels ? Number((maeSum / outsidePixels).toFixed(6)) : 0, pixels: outsidePixels },
    subject: { box: dogBox, area: dogBox?.area ?? 0 },
    crop,
  };
  records.push(record);
  console.log(`day_standing_toy: ${source.key} -> ${record.canon}; fill ${filled} px; roomMax ${maxOutside}; subject ${dogBox?.width}x${dogBox?.height}`);

  await writeFile(METRICS, `${JSON.stringify({ generated_at: new Date().toISOString(), run: "b7-canons", plate: path.relative(ROOT, PLATE).replaceAll("\\", "/"), records }, null, 2)}\n`, "utf8");
}

await main();
