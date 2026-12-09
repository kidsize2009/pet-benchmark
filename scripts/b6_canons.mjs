#!/usr/bin/env node
// Batch 6 stage B: build the five room-place canons from the approved stage A
// pose takes plus the best bowls_eat retake. The source frame is already
// dezoomed against the room and pasted on the empty-room plate; this script
// applies the dezoom border fill (plate where the warp has no valid source)
// and verifies that the room outside the dog zone is the plate again.
import { createRequire } from "node:module";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import {
  H,
  W,
  dilate,
  distanceToSeed,
  readRgb,
  validMaskForAffine,
  writeMask,
  writeRgb,
} from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const OUT = path.join(ROOT, "out", "base-pack", "b6");
const BOOKEND = path.join(OUT, "bookend");
const CANON = path.join(BOOKEND, "canon");
const CANON_MASKS = path.join(CANON, "masks");
const CROPS = path.join(OUT, "canons-crops");
const METRICS = path.join(OUT, "canon_metrics.json");
const PLATE = path.join(ROOT, "out", "base-pack", "b4", "plates", "day_empty.png");
const STAGE = path.join(OUT, "poses", "metrics.json");
const RETAKE = path.join(OUT, "poses", "retake", "metrics.json");

const MAP = [
  { source: "window_a", name: "day_window_sill", place: "window" },
  { source: "door_a", name: "day_door_wait", place: "door" },
  { source: "door_b", name: "day_door", place: "door" },
  { source: "bowls_b", name: "day_bowls", place: "bowls" },
  { source: "bowls_eat_best", name: "day_bowls_eat", place: "bowls", retake: true },
];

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

  const stage = JSON.parse(await readFile(STAGE, "utf8"));
  const stageByKey = new Map(stage.results.map((result) => [result.key, result]));
  const retake = JSON.parse(await readFile(RETAKE, "utf8"));
  if (!retake.best?.passes) throw new Error("b6_canons: bowls_eat retake did not pass; refusing to build day_bowls_eat");
  const retakeResult = retake.results.find((result) => result.key === retake.best.key);
  if (!retakeResult) throw new Error("b6_canons: retake best result not found");

  const plate = await readRgb(PLATE);
  const records = [];

  for (const item of MAP) {
    const source = item.retake ? retakeResult : stageByKey.get(item.source);
    if (!source) throw new Error(`missing source ${item.source}`);
    const alignedFile = path.resolve(ROOT, source.frames.aligned);
    const dogMaskFile = path.resolve(ROOT, source.masks.dog_aligned);
    const zoneFile = path.resolve(ROOT, source.masks.zone);
    const aligned = await readRgb(alignedFile);
    const dog = await readMask(dogMaskFile);
    const zone = await readMask(zoneFile);
    if (aligned.width !== W || aligned.height !== H) throw new Error(`${alignedFile}: ${aligned.width}x${aligned.height}`);

    // Dezoom border fill: the warp has no valid source in the outer strip.
    // Replace those pixels with the empty-room plate unless they are part of
    // the dog (or its 6 px feather), then write the canon.
    const valid = validMaskForAffine(source.dezoom.affine, W, H);
    const protect = dilate(dog, W, H, 6);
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

    // Room outside the feathered dog zone must be exactly the plate.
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
    if (maxOutside !== 0) throw new Error(`${item.name}: room outside dog zone max ${maxOutside}`);

    const canonFile = path.join(CANON, `${item.name}.png`);
    await writeRgb(data, W, H, canonFile);
    const canonMaskFile = path.join(CANON_MASKS, `${item.name}_dog.png`);
    await writeMask(dog, W, H, canonMaskFile);
    const dogBox = bbox(dog);
    const crop = await crop3x(canonFile, path.join(CROPS, `${item.name}_canon_3x.jpg`), dogBox);

    const record = {
      name: item.name,
      place: item.place,
      source_take: item.retake ? retakeResult.key : item.source,
      source_aligned: source.frames.aligned,
      canon: path.relative(ROOT, canonFile).replaceAll("\\", "/"),
      canon_dog_mask: path.relative(ROOT, canonMaskFile).replaceAll("\\", "/"),
      crop3x: path.relative(ROOT, path.join(CROPS, `${item.name}_canon_3x.jpg`)).replaceAll("\\", "/"),
      dezoom: source.dezoom,
      border_fill: { pixels: filled, source: "out/base-pack/b4/plates/day_empty.png" },
      room_outside_zone: { max: maxOutside, mae: outsidePixels ? Number((maeSum / outsidePixels).toFixed(6)) : 0, pixels: outsidePixels },
      dog: { box: dogBox, area: dogBox?.area ?? 0 },
      crop,
    };
    records.push(record);
    console.log(`${item.name}: ${record.source_take} -> ${record.canon}; fill ${filled} px; roomMax ${maxOutside}; dog ${dogBox?.width}x${dogBox?.height}`);
  }

  await writeFile(METRICS, `${JSON.stringify({ generated_at: new Date().toISOString(), run: "b6-canons", plate: path.relative(ROOT, PLATE).replaceAll("\\", "/"), records }, null, 2)}\n`, "utf8");
}

await main();
