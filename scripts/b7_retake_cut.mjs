#!/usr/bin/env node
// Rule 24 batch-7 retakes: process the 15 s round trips, find the empty runs
// with a dog/difference mask, cut the empty -> empty middle at the middle of
// the first and last run, and ramp both cuts to the day_empty canon.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { access, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobe = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return "ffprobe";
  }
})();

const OUT = path.join(ROOT, "out", "base-pack", "b7", "retakes");
const RAW = path.join(OUT, "raw");
const TRIPS_BOOKEND = path.join(OUT, "trips-bookend");
const CUT_RAW = path.join(OUT, "cut-raw");
const BOOKEND = path.join(OUT, "bookend");
const CANDIDATES_RAW = path.join(OUT, "candidates-raw");
const CANDIDATES = path.join(OUT, "candidates");
const WORK = path.join(OUT, "work");
const CUTS = path.join(OUT, "cuts.json");
const CANON = path.join(ROOT, "out", "base-pack", "b7", "bookend", "canon");
const DAY_EMPTY = path.join(CANON, "day_empty.png");
const DAY_STANDING = path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon", "day_standing.png");
const W = 720;
const H = 1280;
const FPS = 24;
const FRAME_BYTES = W * H * 3;
const EMPTY_PIXELS = 3000;
const MIN_RUN = 8;
const ROI_Y0 = 300;
const ROI_Y1 = 1240;
const ROI_STEP = 2;

const IDS = ["MK-R-06", "MK-R-09", "MK-R-10"];
const CANDIDATES_BY_ID = {
  "MK-R-06": { head: "MK-S-16b", tail: "MK-S-17b" },
  "MK-R-09": { head: "MK-S-16c", tail: "MK-S-17c" },
  "MK-R-10": { head: "MK-S-16d", tail: "MK-S-17d" },
};

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
}

function runProcess(bin, argv, { inherit = false } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true, stdio: inherit ? ["ignore", "inherit", "inherit"] : ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    if (!inherit) {
      child.stdout.on("data", (chunk) => (stdout += chunk));
      child.stderr.on("data", (chunk) => (stderr += chunk));
    }
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2000)}`));
    });
  });
}

async function probe(file) {
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "24/1").split("/").map(Number);
  return {
    width: Number(stream.width),
    height: Number(stream.height),
    fps: den ? num / den : num,
    frames: Number(stream.nb_read_frames ?? 0),
  };
}

async function runBookend(manifest, outDir, { dezoom = false, gain = false } = {}) {
  const argv = [
    path.join(ROOT, "scripts", "pack", "bookend.mjs"),
    "--manifest", manifest,
    "--out", outDir,
    "--canon", CANON,
    "--mix-canon",
    "--no-chains",
  ];
  if (dezoom) argv.push("--dezoom");
  if (gain) argv.push("--gain");
  console.log(`\n[bookend] ${path.relative(ROOT, manifest)} -> ${path.relative(ROOT, outDir)}${dezoom ? " --dezoom" : ""}${gain ? " --gain" : ""}`);
  await runProcess(process.execPath, argv, { inherit: true });
}

async function loadRaw(file) {
  return (await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true })).data;
}

function frameScore(frame, canon, out) {
  let cnt = 0;
  let sum = 0;
  let n = 0;
  let minx = W;
  let miny = H;
  let maxx = -1;
  let maxy = -1;
  for (let y = ROI_Y0; y < ROI_Y1; y += ROI_STEP) {
    for (let x = 0; x < W; x += ROI_STEP) {
      const o = (y * W + x) * 3;
      let d = 0;
      for (let c = 0; c < 3; c += 1) d = Math.max(d, Math.abs(frame[o + c] - canon[o + c]));
      sum += d;
      n += 1;
      if (d > 40) {
        cnt += 1;
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
      }
    }
  }
  out.count = cnt;
  out.mean = Number((sum / Math.max(1, n)).toFixed(4));
  out.bbox = maxx >= 0 ? { minx, miny, maxx, maxy } : null;
}

async function analyzeFrames(file, canon) {
  const expected = await probe(file);
  const frames = [];
  await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    let pending = Buffer.alloc(0);
    let stderr = "";
    let index = 0;
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.stdout.on("data", (chunk) => {
      pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
      while (pending.length >= FRAME_BYTES) {
        const frame = pending.subarray(0, FRAME_BYTES);
        const score = {};
        frameScore(frame, canon, score);
        frames.push({ index, ...score, empty: score.count < EMPTY_PIXELS });
        index += 1;
        pending = pending.subarray(FRAME_BYTES);
      }
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) reject(new Error(`ffmpeg ${file}: ${stderr.slice(-1200)}`));
      else resolve();
    });
  });
  if (frames.length !== expected.frames) {
    console.warn(`  ! ${path.basename(file)}: decoded ${frames.length}, probed ${expected.frames}`);
  }
  return { info: expected, frames };
}

function runsOf(frames) {
  const runs = [];
  let start = null;
  for (const frame of frames) {
    if (frame.empty && start == null) start = frame.index;
    if (!frame.empty && start != null) {
      runs.push({ start, end: frame.index - 1, length: frame.index - start });
      start = null;
    }
  }
  if (start != null) runs.push({ start, end: frames.length - 1, length: frames.length - start });
  return runs;
}

async function trim(file, startFrame, endFrame, outFile) {
  await mkdir(path.dirname(outFile), { recursive: true });
  await runProcess(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", file,
    "-vf", `select='between(n\\,${startFrame}\\,${endFrame})',setpts=N/FRAME_RATE/TB,scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv,format=yuv420p`,
    "-r", String(FPS), "-an",
    "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-movflags", "+faststart",
    outFile,
  ]);
}

async function writeManifest(file, clips) {
  await writeFile(file, `${JSON.stringify({
    canvas: { width: W, height: H, fps: FPS },
    clips,
    chains: [],
  }, null, 2)}\n`, "utf8");
}

async function main() {
  for (const dir of [RAW, TRIPS_BOOKEND, CUT_RAW, BOOKEND, CANDIDATES_RAW, CANDIDATES, WORK]) await mkdir(dir, { recursive: true });
  if (!(await exists(DAY_EMPTY))) throw new Error(`missing ${DAY_EMPTY}`);
  if (!(await exists(DAY_STANDING))) throw new Error(`missing ${DAY_STANDING}`);

  const missing = [];
  const tripClips = [];
  for (const id of IDS) {
    const file = path.join(RAW, `${id}.mp4`);
    if (!(await exists(file))) {
      missing.push(id);
      continue;
    }
    tripClips.push({ id, file: `raw/${id}.mp4`, start: "day_standing", end: "day_standing" });
  }
  if (tripClips.length === 0) throw new Error("no raw trips to process");

  const tripsManifest = path.join(OUT, "trips.manifest.json");
  await writeManifest(tripsManifest, tripClips);
  const processedTrips = tripClips.map((clip) => path.join(TRIPS_BOOKEND, "clips", `${clip.id}.mp4`));
  const haveProcessedTrips = (await Promise.all(processedTrips.map((file) => exists(file)))).every(Boolean);
  if (haveProcessedTrips) {
    console.log(`[bookend] trips already processed; reuse ${path.relative(ROOT, TRIPS_BOOKEND)}`);
  } else {
    await runBookend(tripsManifest, TRIPS_BOOKEND, { dezoom: true, gain: true });
  }

  const canon = await loadRaw(DAY_EMPTY);
  const records = [];

  for (const clip of tripClips) {
    const id = clip.id;
    const processed = path.join(TRIPS_BOOKEND, "clips", `${id}.mp4`);
    if (!(await exists(processed))) throw new Error(`${id}: missing ${processed}`);
    const analysis = await analyzeFrames(processed, canon);
    const runs = runsOf(analysis.frames);
    const first = runs[0] ?? null;
    const last = runs.length > 1 ? runs[runs.length - 1] : null;
    const clean = Boolean(first && last && first.length >= MIN_RUN && last.length >= MIN_RUN);
    console.log(`\n[${id}] ${analysis.info.frames} frames; empty runs ${runs.map((run) => `${run.start}-${run.end} (${run.length})`).join(", ") || "none"}`);
    const record = {
      id,
      source: path.relative(ROOT, path.join(RAW, `${id}.mp4`)).replaceAll("\\", "/"),
      processed_trip: path.relative(ROOT, processed).replaceAll("\\", "/"),
      frames: analysis.info.frames,
      empty_runs: runs,
      first_run: first,
      last_run: last,
      clean,
      flags: [],
    };
    if (!first || first.length < MIN_RUN) record.flags.push("first empty run missing or shorter than 8 frames");
    if (!last || last.length < MIN_RUN) record.flags.push("last empty run missing or shorter than 8 frames");
    if (!clean) {
      console.log(`  ! ${id}: no clean empty runs; raw trip kept, no cut`);
      records.push(record);
      continue;
    }

    const cutStart = first.start + Math.floor((first.length - 1) / 2);
    const cutEnd = last.start + Math.floor((last.length - 1) / 2);
    record.cut_frames = [cutStart, cutEnd];
    record.cut_lead_empty = cutStart - first.start;
    record.cut_tail_empty = last.end - cutEnd;
    const cutRaw = path.join(CUT_RAW, `${id}.mp4`);
    await trim(processed, cutStart, cutEnd, cutRaw);
    const cutInfo = await probe(cutRaw);
    record.cut_frames_count = cutInfo.frames;
    if (cutInfo.frames !== cutEnd - cutStart + 1) {
      record.flags.push(`cut frames ${cutInfo.frames} != requested ${cutEnd - cutStart + 1}`);
    }

    const headEnd = Math.min(analysis.info.frames - 1, first.start + Math.min(8, Math.floor(first.length / 2)));
    const tailStart = Math.max(0, last.start + Math.floor(last.length / 2) - 8);
    const headRaw = path.join(CANDIDATES_RAW, `${CANDIDATES_BY_ID[id].head}_${id}_head.mp4`);
    const tailRaw = path.join(CANDIDATES_RAW, `${CANDIDATES_BY_ID[id].tail}_${id}_tail.mp4`);
    await trim(processed, 0, headEnd, headRaw);
    await trim(processed, tailStart, analysis.info.frames - 1, tailRaw);
    record.candidates = {
      head: { id: CANDIDATES_BY_ID[id].head, raw: path.relative(ROOT, headRaw).replaceAll("\\", "/"), frames: [0, headEnd] },
      tail: { id: CANDIDATES_BY_ID[id].tail, raw: path.relative(ROOT, tailRaw).replaceAll("\\", "/"), frames: [tailStart, analysis.info.frames - 1] },
    };
    await writeFile(path.join(WORK, `${id}_empty.json`), `${JSON.stringify({
      id,
      frames: analysis.info.frames,
      empty_pixels_threshold: EMPTY_PIXELS,
      runs,
      cut_frames: [cutStart, cutEnd],
      cut_lead_empty: record.cut_lead_empty,
      cut_tail_empty: record.cut_tail_empty,
    }, null, 2)}\n`, "utf8");
    records.push(record);
  }

  const cutClips = records.filter((record) => record.clean).map((record) => ({
    id: record.id,
    file: `cut-raw/${record.id}.mp4`,
    start: "day_empty",
    end: "day_empty",
  }));
  if (cutClips.length) {
    const cutManifest = path.join(OUT, "cut.manifest.json");
    await writeManifest(cutManifest, cutClips);
    await runBookend(cutManifest, BOOKEND);
    for (const clip of cutClips) {
      const outFile = path.join(BOOKEND, "clips", `${clip.id}.mp4`);
      const record = records.find((item) => item.id === clip.id);
      record.output = path.relative(ROOT, outFile).replaceAll("\\", "/");
      record.output_frames = (await probe(outFile)).frames;
    }
  }

  await writeFile(CUTS, `${JSON.stringify({
    generated_at: new Date().toISOString(),
    empty_pixels_threshold: EMPTY_PIXELS,
    min_run: MIN_RUN,
    missing,
    records,
  }, null, 2)}\n`, "utf8");
  console.log(`\nwrote ${path.relative(ROOT, CUTS)} (${records.length} trips, ${cutClips.length} cuts)`);
}

await main();
