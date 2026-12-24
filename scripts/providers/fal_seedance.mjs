#!/usr/bin/env node
/**
 * fal_seedance.mjs - Seedance 2.0 image-to-video provider on fal.ai.
 *
 * Endpoint is fixed to bytedance/seedance-2.0/image-to-video (not fast/mini/enterprise).
 * Key comes from the FAL_KEY environment variable only; never printed or logged.
 *
 * Flow: upload the anchor to fal storage -> queue.submit -> persist the request_id
 * in out/loops-20/raw/_fal_pending.json BEFORE any polling -> poll queue.status ->
 * queue.result -> download the mp4 -> log the cost in out/loops-20/costs.csv.
 *
 * Resume-safe: a pending record with a request_id is polled, never resubmitted.
 * A downloaded record is skipped. A failed record is not retried automatically.
 *
 * Usage:
 *   node scripts/providers/fal_seedance.mjs --jobs out/loops-20/stage3b_jobs.json [--only=MK-S-50,MK-S-59]
 *   node scripts/providers/fal_seedance.mjs --id MK-S-50 --file MK-S-50_fal.mp4 \
 *        --start out/loops-20/anchors3/MK-S-50a_anchor.png --prompt-file out/loops-20/stage3b/MK-S-50.prompt.txt \
 *        --why "fal.ai after Replicate outage; anchor size approved by Pavel"
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { isPreparedName, runPrepareInput, verifyPrepared } from "../anchors/prepare_input_lib.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

const ENDPOINT = "bytedance/seedance-2.0/image-to-video";
const dryRun = process.argv.slice(2).includes("--dry-run");
const MOCK_DIR = path.join(ROOT, "build", "mock_fal");
const RUN_REL = (() => {
  const argv = process.argv.slice(2);
  const eq = argv.find((item) => item.startsWith("--run="));
  if (eq) return eq.slice("--run=".length);
  const idx = argv.indexOf("--run");
  return idx >= 0 && argv[idx + 1] && !argv[idx + 1].startsWith("--") ? argv[idx + 1] : "out/loops-20";
})();
const RUN = path.resolve(ROOT, RUN_REL);
const RAW = dryRun ? MOCK_DIR : path.join(RUN, "raw");
const PENDING = path.join(RAW, "_fal_pending.json");
const COSTS = dryRun ? path.join(MOCK_DIR, "costs.csv") : path.join(RUN, "costs.csv");
const DURATION = 5;
const RATE_PER_SECOND = 0.3034;
const ESTIMATE = Number((DURATION * RATE_PER_SECOND).toFixed(4));
const DEFAULT_CAP = 10;
const DEFAULT_TAG = "loops20-stage3b";
const ANIMAL = argValue("animal") || process.env.PAWSCREEN_ANIMAL || "mikki";
const PHASE_ARG = argValue("phase");

function argValue(name) {
  const argv = process.argv.slice(2);
  const eq = argv.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = argv.indexOf(`--${name}`);
  return idx >= 0 && argv[idx + 1] && !argv[idx + 1].startsWith("--") ? argv[idx + 1] : null;
}
const INPUT_ROOT = dryRun ? path.join(MOCK_DIR, "inputs_root") : RUN;

const args = process.argv.slice(2);
const arg = (name) => {
  const eq = args.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = args.indexOf(`--${name}`);
  if (idx >= 0 && args[idx + 1] && !args[idx + 1].startsWith("--")) return args[idx + 1];
  return null;
};

if (!dryRun && !process.env.FAL_KEY) {
  console.error("FAL_KEY is not set; stopping before any fal.ai request.");
  process.exit(2);
}
if (!dryRun) fal.config({ credentials: process.env.FAL_KEY });

const now = () => new Date().toISOString();
const money = (value) => Number(value.toFixed(4));
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function exists(file) { try { await access(file); return true; } catch { return false; } }
function csvCell(value) { const text = String(value ?? ""); return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text; }
const COST_KEYS = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i += 1; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell.replace(/\r$/, "")); rows.push(row); }
  return rows;
}
async function spentSoFar(tag) {
  if (!(await exists(COSTS))) return 0;
  const rows = parseCsv(await readFile(COSTS, "utf8"));
  let total = 0;
  for (const cells of rows.slice(1)) {
    if (!String(cells[9] || "").includes(`run=${tag}`)) continue;
    if (String(cells[2] || "") !== "fal") continue;
    const actual = Number(cells[5]);
    const estimate = Number(cells[4]);
    total += Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
  }
  return total;
}
async function appendCost(row) {
  const header = `${COST_KEYS.join(",")}\n`;
  if (!(await exists(COSTS))) { await mkdir(path.dirname(COSTS), { recursive: true }); await writeFile(COSTS, header, "utf8"); }
  await appendFile(COSTS, `${COST_KEYS.map((key) => csvCell(row[key])).join(",")}\n`, "utf8");
}

async function readPending() {
  try { return JSON.parse(await readFile(PENDING, "utf8")); } catch { return []; }
}
async function writePending(list) {
  await mkdir(RAW, { recursive: true });
  await writeFile(PENDING, `${JSON.stringify(list, null, 2)}\n`, "utf8");
}

async function uploadAnchor(start) {
  const buf = await readFile(path.join(ROOT, start));
  return fal.storage.upload(new Blob([buf], { type: "image/png" }));
}

async function download(url, dest) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status}`);
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
}

async function pollResult(requestId) {
  const deadline = Date.now() + 40 * 60 * 1000;
  let last = null;
  while (Date.now() < deadline) {
    const status = await fal.queue.status(ENDPOINT, { requestId, logs: false });
    last = status.status;
    if (status.status === "COMPLETED") return fal.queue.result(ENDPOINT, { requestId });
    if (status.status !== "IN_QUEUE" && status.status !== "IN_PROGRESS") {
      throw new Error(`fal queue status ${status.status || "unknown"}`);
    }
    await sleep(5000);
  }
  throw new Error(`fal request timed out (last status ${last})`);
}

function phaseOfJob(job) {
  if (job.phase) return job.phase;
  if (PHASE_ARG) return PHASE_ARG;
  const probe = `${job.start || ""} ${job.id || ""}`.toLowerCase();
  if (probe.includes("night")) return "night";
  if (probe.includes("morning")) return "morning";
  if (probe.includes("evening")) return "evening";
  return "day";
}

function resolvePreparedFile(file, { animal, phase, jobId, role }) {
  const abs = path.isAbsolute(file) ? file : path.resolve(ROOT, file);
  if (isPreparedName(abs)) {
    const prep = verifyPrepared(abs);
    if (prep.meta?.phase && prep.meta.phase !== phase) {
      throw new Error(`[${jobId}] prepared ${role} ${file} is phase ${prep.meta.phase}, expected ${phase}`);
    }
    return prep;
  }
  // Original anchor: prepare once; never resubmit an unprepared frame.
  const prep = runPrepareInput({ anchor: abs, animal, phase, outRoot: INPUT_ROOT, jobId, role });
  return prep;
}

function originalOf(prep, fallback) {
  return String(prep.meta?.anchor || fallback || prep.file).replaceAll("\\", "/");
}

function reusePreparedPair(entry, job, animal, phase, noLast) {
  const stored = entry?.inputs_prepared;
  if (!stored) return null;
  const norm = (v) => String(v ?? "").replaceAll("\\", "/");
  const originalStart = job.original_start || (isPreparedName(job.start) ? null : job.start);
  const originalEnd = noLast ? null : (job.original_end || (isPreparedName(job.end) ? null : (job.end ?? job.start)));
  if (stored.animal !== animal || stored.phase !== phase) return null;
  if (originalStart && norm(stored.start_original) !== norm(originalStart)) return null;
  if (!originalStart && stored.start_prepared && !norm(stored.start_prepared).endsWith(`/${path.basename(job.start)}`)) return null;
  if (originalEnd && norm(stored.end_original) !== norm(originalEnd)) return null;
  try {
    const start = verifyPrepared(stored.start_prepared);
    if (start.meta?.phase && start.meta.phase !== phase) return null;
    const end = noLast ? null : (stored.end_prepared ? verifyPrepared(stored.end_prepared) : start);
    return { animal, phase, start, end, reused: true };
  } catch {
    return null;
  }
}

function resolvePreparedPair(job, entry, { animal, phase }, noLast) {
  const reused = reusePreparedPair(entry, job, animal, phase, noLast);
  if (reused) {
    console.log(`[${job.id}] prepared inputs reused from pending (${animal}, ${phase})`);
    return reused;
  }
  const start = resolvePreparedFile(job.start, { animal, phase, jobId: job.id, role: "start" });
  let end = null;
  if (!noLast) {
    if (job.end == null || job.end === job.start) end = start;
    else end = resolvePreparedFile(job.end, { animal, phase, jobId: job.id, role: "end" });
  }
  const originalStart = job.original_start || originalOf(start, job.start);
  const originalEnd = noLast ? null : (job.original_end || originalOf(end || start, job.end ?? job.start));
  const prepared = { animal, phase, start, end, reused: false };
  prepared.originalStart = originalStart;
  prepared.originalEnd = originalEnd;
  prepared.stored = {
    animal, phase,
    start_original: originalStart, start_prepared: start.file, start_json: start.json, start_case: start.case,
    end_original: originalEnd, end_prepared: end ? end.file : null, end_json: end ? end.json : null, end_case: end ? end.case : null,
  };
  return prepared;
}

async function generateClip(job, { cap, tag }) {
  const id = job.id;
  const version = Number(job.version ?? 1);
  const label = `Seedance ${id}${version > 1 ? ` v${version}` : ""}`;
  const file = job.file;
  const dest = path.join(RAW, file);
  const noLastFlag = Boolean(job.no_last_frame || args.includes("--no-last-frame"));
  if (dryRun) {
    await mkdir(RAW, { recursive: true });
    const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
    const animal = job.animal || ANIMAL;
    const phase = phaseOfJob(job);
    const prepared = resolvePreparedPair(job, null, { animal, phase }, noLastFlag);
    const endRel = noLastFlag ? null : (prepared.end ? prepared.end.file : prepared.start.file);
    console.log(`[${id}] dry-run inputs (${animal}, ${phase}): start ${job.original_start || job.start} -> ${prepared.start.file}; end ${job.original_end || job.end || job.start} -> ${endRel ?? "none"}`);
    await writeFile(dest, Buffer.from("dry-run mock fal video\n"));
    const rel = path.relative(ROOT, dest).replaceAll("\\", "/");
    await writeFile(dest.replace(/\.mp4$/, ".prediction.json"), `${JSON.stringify({ id, endpoint: ENDPOINT, request_id: `mock-fal-${id}`, status: "DRY_RUN", received_at: now() }, null, 2)}\n`, "utf8");
    await writeFile(dest.replace(/\.mp4$/, ".prompt.json"), `${JSON.stringify({
      id, version, start: prepared.start.file, end: endRel,
      start_prepared: prepared.start.file, end_prepared: endRel ? prepared.end?.file ?? prepared.start.file : null,
      start_original: prepared.originalStart, end_original: prepared.originalEnd,
      animal, phase, endpoint: ENDPOINT, full_prompt: prompt.trim(), why: job.why ?? null,
      request_id: `mock-fal-${id}`, file: rel, generated_at: now(), dry_run: true,
    }, null, 2)}\n`, "utf8");
    await appendCost({
      timestamp: now(), label, provider: "fal", model: ENDPOINT, estimate_usd: 0, actual_usd: "",
      job_id: `mock-fal-${id}`, status: "dry-run", output: rel,
      note: `run=${tag}; dry-run mock; no real submission`,
    });
    console.log(`[${id}] dry-run -> ${rel}`);
    return { id, dry_run: true, output: rel };
  }
  const pendingList = await readPending();
  let entry = pendingList.find((item) => item.id === id && item.file === file);

  if (await exists(dest)) {
    console.log(`[${id}] ${path.relative(ROOT, dest)} already exists; skip`);
    return { id, skipped: true };
  }

  if (entry && entry.request_id && !["failed", "downloaded"].includes(entry.status)) {
    console.log(`[${id}] resuming fal request ${entry.request_id} (${entry.status}); no resubmit`);
  } else if (entry && entry.status === "failed") {
    throw new Error(`[${id}] previous fal request ${entry.request_id} failed; not resubmitting automatically`);
  } else {
    const spent = await spentSoFar(tag);
    if (spent + ESTIMATE > cap + 1e-9) {
      throw new Error(`HARD CAP: ${label} would project $${money(spent + ESTIMATE)} > $${money(cap)}`);
    }
    const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : null);
    if (!prompt || !prompt.trim()) throw new Error(`[${id}] missing prompt`);
    const animal = job.animal || ANIMAL;
    const phase = phaseOfJob(job);
    const prepared = resolvePreparedPair(job, entry, { animal, phase }, noLastFlag);
    const startUpload = prepared.start.file;
    const endUpload = noLastFlag ? null : (prepared.end ? prepared.end.file : prepared.start.file);
    console.log(`[${id}] inputs (${animal}, ${phase}): start ${prepared.originalStart} -> ${startUpload}; end ${prepared.originalEnd ?? "none"} -> ${endUpload ?? "none"} (${prepared.reused ? "reused" : "prepared"})`);
    const anchorUrl = await uploadAnchor(startUpload);
    const endUrl = noLastFlag ? null : (endUpload !== startUpload ? await uploadAnchor(endUpload) : anchorUrl);
    const input = {
      prompt: prompt.trim(),
      image_url: anchorUrl,
      duration: String(DURATION),
      aspect_ratio: "9:16",
      resolution: "720p",
      generate_audio: false,
      codec: "H264",
    };
    if (!noLastFlag) input.end_image_url = endUrl;
    const submitted = await fal.queue.submit(ENDPOINT, { input });
    entry = {
      id, version, file,
      start: prepared.originalStart, end: noLastFlag ? null : (prepared.originalEnd ?? prepared.originalStart),
      start_prepared: startUpload, end_prepared: noLastFlag ? null : endUpload,
      start_original: prepared.originalStart, end_original: noLastFlag ? null : (prepared.originalEnd ?? prepared.originalStart),
      inputs_prepared: prepared.stored || {
        animal, phase,
        start_original: prepared.originalStart, start_prepared: startUpload, start_json: prepared.start.json, start_case: prepared.start.case,
        end_original: noLastFlag ? null : (prepared.originalEnd ?? prepared.originalStart),
        end_prepared: noLastFlag ? null : endUpload, end_json: prepared.end ? prepared.end.json : null, end_case: prepared.end ? prepared.end.case : null,
      },
      request_id: submitted.request_id,
      endpoint: ENDPOINT,
      submitted_at: now(),
      status: "submitted",
      anchor_url: anchorUrl,
      end_url: endUrl,
      prompt: prompt.trim(),
    };
    pendingList.push(entry);
    await writePending(pendingList);
    console.log(`[${id}] submitted ${submitted.request_id}`);
  }

  let result;
  try {
    result = await pollResult(entry.request_id);
  } catch (error) {
    entry.status = "failed";
    entry.error = String(error.message || error).slice(0, 400);
    entry.failed_at = now();
    await writePending(pendingList);
    await appendCost({
      timestamp: now(), label, provider: "fal", model: ENDPOINT, estimate_usd: ESTIMATE, actual_usd: "",
      job_id: entry.request_id, status: "failed", output: "",
      note: `run=${tag}; duration=${DURATION}s; rate=${RATE_PER_SECOND}/s; ${String(error.message || error).slice(0, 300)}`,
    });
    throw error;
  }

  const videoUrl = result?.data?.video?.url;
  if (!videoUrl) throw new Error(`[${id}] fal returned no video url`);
  await download(videoUrl, dest);
  await writeFile(dest.replace(/\.mp4$/, ".prediction.json"), `${JSON.stringify({ id, endpoint: ENDPOINT, request_id: entry.request_id, status: "COMPLETED", output: result.data, seed: result.data?.seed ?? null, received_at: now() }, null, 2)}\n`, "utf8");
  await writeFile(dest.replace(/\.mp4$/, ".prompt.json"), `${JSON.stringify({
    id, version, start: entry.start_prepared || entry.start_prepared || job.start,
    end: (job.no_last_frame || args.includes("--no-last-frame")) ? null : (entry.end_prepared || entry.end_prepared || job.end || job.start),
    start_prepared: entry.start_prepared || null, end_prepared: entry.end_prepared || null,
    start_original: entry.start_original || job.original_start || job.start,
    end_original: (job.no_last_frame || args.includes("--no-last-frame")) ? null : (entry.end_original || job.original_end || job.end || job.start),
    duration: DURATION, endpoint: ENDPOINT, action: job.action ?? null, full_prompt: (entry.prompt ?? job.prompt ?? "").trim() || null, suffix_ids: job.suffix_ids ?? null, why: job.why ?? null, request_id: entry.request_id, file: path.relative(ROOT, dest).replaceAll("\\", "/"), generated_at: now(),
  }, null, 2)}\n`, "utf8");

  entry.status = "downloaded";
  entry.downloaded_at = now();
  entry.output = path.relative(ROOT, dest).replaceAll("\\", "/");
  await writePending(pendingList);

  await appendCost({
    timestamp: now(), label, provider: "fal", model: ENDPOINT, estimate_usd: ESTIMATE, actual_usd: "",
    job_id: entry.request_id, status: "ok", output: entry.output,
    note: `run=${tag}; attempt=1; duration=${DURATION}s; anchor=${path.basename(job.start, ".png")}; provider=fal; rate=${RATE_PER_SECOND}/s; estimate used (fal does not report a cost); why=${job.why ?? ""}`,
  });
  console.log(`[${id}] -> ${entry.output}`);
  return { id, request_id: entry.request_id, output: entry.output, estimated_usd: ESTIMATE };
}

async function main() {
  const cap = Number(arg("cap") ?? DEFAULT_CAP);
  const tag = arg("tag") ?? DEFAULT_TAG;
  let jobs = [];
  const jobsFile = arg("jobs");
  if (jobsFile) {
    const data = JSON.parse(await readFile(path.join(ROOT, jobsFile), "utf8"));
    jobs = Array.isArray(data) ? data : data.jobs;
  } else if (arg("id")) {
    jobs = [{
      id: arg("id"),
      file: arg("file"),
      start: arg("start"),
      end: arg("end") ?? null,
      original_start: arg("original-start") ?? null,
      original_end: arg("original-end") ?? null,
      animal: arg("animal") ?? null,
      phase: arg("phase") ?? null,
      version: Number(arg("version") ?? 1),
      prompt_file: arg("prompt-file"),
      why: arg("why"),
    }];
  }
  const only = arg("only") ? new Set(arg("only").split(",").map((s) => s.trim()).filter(Boolean)) : null;
  jobs = jobs.filter((job) => !only || only.has(job.id));
  if (!jobs.length) { console.log("no jobs"); return; }
  for (const job of jobs) {
    if (!job.file) job.file = `${job.id}_fal.mp4`;
    await generateClip(job, { cap, tag });
  }
}

await main();
