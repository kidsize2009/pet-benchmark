#!/usr/bin/env node
/**
 * seedance_fallback.mjs - Replicate-primary Seedance provider with fal fallback.
 *
 * Rules:
 *  - Replicate is primary. The prediction id is written to the pending file BEFORE polling.
 *  - If there is no output after --timeout-min (default 15), cancel is attempted ONCE,
 *    the attempt is logged, and the same clip is submitted to fal via
 *    scripts/providers/fal_seedance.mjs. Replicate is NEVER resubmitted.
 *  - A late Replicate output is downloaded once and logged as an extra take.
 *  - --dry-run runs the whole flow with a mock (no network, no real submissions).
 *
 * Usage:
 *   node scripts/providers/seedance_fallback.mjs --jobs out/loops-20/stage3e_jobs.json \
 *        --tag loops20-stage3e --cap 13
 *   node scripts/providers/seedance_fallback.mjs --dry-run --self-check
 */
import { spawn, spawnSync } from "node:child_process";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { preparedStem, runPrepareInput, verifyPrepared } from "../anchors/prepare_input_lib.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

const args = process.argv.slice(2);
const arg = (name) => {
  const eq = args.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = args.indexOf(`--${name}`);
  if (idx >= 0 && args[idx + 1] && !args[idx + 1].startsWith("--")) return args[idx + 1];
  return null;
};
const has = (name) => args.includes(`--${name}`);

const DRY = has("dry-run");
const SELF_CHECK = has("self-check");
const RUN_REL = arg("run") ?? "out/loops-20";
const RUN = path.resolve(ROOT, RUN_REL);
const RAW = path.join(RUN, "raw");
const MOCK_DIR = path.join(ROOT, "build", "mock_replicate");
// Self-check runs in an isolated folder so repeated runs never see stale pending state.
const SELF_CHECK_DIR = path.join(ROOT, "build", "seedance_selfcheck", `run-${Date.now()}`);
let STORE = DRY ? (SELF_CHECK ? path.join(SELF_CHECK_DIR, "replicate") : MOCK_DIR) : RAW;
let FAL_STORE = DRY ? path.join(ROOT, "build", "mock_fal") : RAW;
let PENDING = path.join(STORE, "_replicate_pending.json");
let COSTS = DRY ? (SELF_CHECK ? path.join(SELF_CHECK_DIR, "costs.csv") : path.join(MOCK_DIR, "costs.csv")) : path.join(RUN, "costs.csv");
let FALLBACK_LOG = path.join(STORE, "fallback_log.jsonl");
const ANIMAL = arg("animal") ?? process.env.PAWSCREEN_ANIMAL ?? "mikki";
const PHASE_ARG = arg("phase");
const DO_PREPARE = !DRY || SELF_CHECK;
const INPUT_ROOT = DRY && SELF_CHECK ? path.join(SELF_CHECK_DIR, "inputs_root") : RUN;
const MODEL = "bytedance/seedance-2.0";
const API = "https://api.replicate.com/v1";
const DURATION = 5;
const REPLICATE_EST = 0.18 * DURATION;
const TIMEOUT_MIN = Number(arg("timeout-min") ?? 15);
const TAG = arg("tag") ?? "loops20-stage3e";
const CAP = Number(arg("cap") ?? 0);

if (!DRY && !process.env.REPLICATE_API_TOKEN) {
  console.error("REPLICATE_API_TOKEN is not set; stopping before any request.");
  process.exit(2);
}
if (!DRY && !process.env.FAL_KEY) {
  console.error("FAL_KEY is not set; stopping before any request.");
  process.exit(2);
}
if (!DRY) fal.config({ credentials: process.env.FAL_KEY });

const now = () => new Date().toISOString();
const money = (v) => Number(Number(v).toFixed(4));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function exists(p) { try { await access(p); return true; } catch { return false; } }
function csvCell(v) { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (q) { if (ch === '"' && text[i + 1] === '"') { cell += '"'; i += 1; } else if (ch === '"') q = false; else cell += ch; }
    else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell.replace(/\r$/, "")); rows.push(row); }
  return rows;
}
async function appendCost(row) {
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  if (!(await exists(COSTS))) {
    await mkdir(path.dirname(COSTS), { recursive: true });
    await writeFile(COSTS, `${keys.join(",")}\n`, "utf8");
  }
  await appendFile(COSTS, `${keys.map((k) => csvCell(row[k])).join(",")}\n`, "utf8");
}
async function spent(tag) {
  if (!(await exists(COSTS))) return 0;
  const rows = parseCsv(await readFile(COSTS, "utf8"));
  let total = 0;
  for (const cells of rows.slice(1)) {
    if (!String(cells[9] || "").includes(`run=${tag}`)) continue;
    const a = Number(cells[5]), e = Number(cells[4]);
    total += Number.isFinite(a) && a > 0 ? a : (Number.isFinite(e) ? e : 0);
  }
  return total;
}
async function log(action, detail) {
  await mkdir(path.dirname(FALLBACK_LOG), { recursive: true });
  await appendFile(FALLBACK_LOG, `${JSON.stringify({ timestamp: now(), action, ...detail })}\n`, "utf8");
}
async function readPending() { try { return JSON.parse(await readFile(PENDING, "utf8")); } catch { return []; } }
async function writePending(list) { await mkdir(STORE, { recursive: true }); await writeFile(PENDING, `${JSON.stringify(list, null, 2)}\n`, "utf8"); }

/* ---------- mock provider ---------- */
const mock = { created: 0, polls: {}, canceled: {}, slow: null, fast: null, downloads: [], cancels: 0, inputs: [], slowIds: new Set() };
function mockCreate(input) {
  mock.created += 1;
  mock.inputs.push(input);
  const id = `mock-pred-${mock.created}`;
  mock.polls[id] = 0;
  if (!mock.slow) mock.slow = id; else mock.fast = id;
  if (String(input?.prompt ?? "").toLowerCase().includes("timeout")) mock.slowIds.add(id);
  return id;
}
function mockPoll(id) {
  mock.polls[id] = (mock.polls[id] || 0) + 1;
  const n = mock.polls[id];
  if (id === mock.slow || mock.slowIds.has(id)) {
    if (n <= 2) return { id, status: "processing" };
    if (mock.canceled[id] && n >= 3) return { id, status: "succeeded", output: `mock://replicate/${id}.mp4`, metrics: {} };
    return { id, status: "processing" };
  }
  return { id, status: "succeeded", output: `mock://replicate/${id}.mp4`, metrics: {} };
}
function mockCancel(id) { mock.cancels += 1; mock.canceled[id] = true; return { ok: true, status: 202, text: "canceled (mock)" }; }

/* ---------- provider calls ---------- */
function phaseOfJob(job) {
  if (job.phase) return job.phase;
  if (PHASE_ARG) return PHASE_ARG;
  const probe = `${job.start || ""} ${job.id || ""}`.toLowerCase();
  if (probe.includes("night")) return "night";
  if (probe.includes("morning")) return "morning";
  if (probe.includes("evening")) return "evening";
  return "day";
}

async function ensurePrepared(job, entry, pending) {
  const endOriginal = job.end && job.end !== job.start ? job.end : null;
  if (!DO_PREPARE) {
    return { start: { file: job.start }, end: { file: endOriginal ?? job.start }, reused: false, prepared: false };
  }
  const animal = job.animal || ANIMAL;
  const phase = phaseOfJob(job);
  const norm = (v) => String(v ?? "").replaceAll("\\", "/");
  const stored = entry.inputs_prepared;
  if (stored && stored.animal === animal && stored.phase === phase
    && norm(stored.start_original) === norm(job.start)
    && norm(stored.end_original) === norm(endOriginal)) {
    try {
      const start = verifyPrepared(stored.start_prepared);
      const end = stored.end_prepared ? verifyPrepared(stored.end_prepared) : start;
      await log("inputs_reused", {
        id: job.id, animal, phase,
        start_original: job.start, start_prepared: start.file,
        end_original: endOriginal, end_prepared: endOriginal ? end.file : null,
      });
      console.log(`[${job.id}] inputs reused from pending (${animal}, ${phase}): start ${job.start} -> ${start.file}; end ${endOriginal ?? job.start} -> ${endOriginal ? end.file : start.file}`);
      return { start, end, reused: true, prepared: true };
    } catch (error) {
      await log("inputs_prepared_invalid_reprepare", { id: job.id, error: String(error.message || error).slice(0, 300) });
    }
  }
  const start = runPrepareInput({ anchor: job.start, animal, phase, outRoot: INPUT_ROOT, jobId: job.id, role: "start" });
  const end = endOriginal
    ? runPrepareInput({ anchor: endOriginal, animal, phase, outRoot: INPUT_ROOT, jobId: job.id, role: "end" })
    : start;
  const prepared = {
    animal, phase,
    start_original: job.start, start_prepared: start.file, start_json: start.json, start_case: start.case,
    end_original: endOriginal,
    end_prepared: endOriginal ? end.file : null,
    end_json: endOriginal ? end.json : null,
    end_case: endOriginal ? end.case : null,
  };
  entry.inputs_prepared = prepared;
  await writePending(pending);
  await log("inputs_prepared", { id: job.id, reused: false, ...prepared });
  console.log(`[${job.id}] inputs prepared (${animal}, ${phase}): start ${job.start} -> ${start.file} (${start.case}); end ${endOriginal ?? job.start} -> ${endOriginal ? end.file : start.file} (${endOriginal ? end.case : start.case})`);
  return { start, end, reused: false, prepared: true };
}

async function uploadImage(file) {
  if (DRY) return `mock://image/${path.basename(file)}`;
  const buf = await readFile(path.join(ROOT, file));
  return fal.storage.upload(new Blob([buf], { type: "image/png" }));
}
async function createPrediction(input) {
  if (DRY) return mockCreate(input);
  for (let waits = 0; ; waits += 1) {
    const res = await fetch(`${API}/models/${MODEL}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 6) { await sleep(20000 * (waits + 1)); continue; }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 400)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}
async function pollPrediction(id) {
  if (DRY) return mockPoll(id);
  const res = await fetch(`${API}/predictions/${encodeURIComponent(id)}`, {
    headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
  });
  if (!res.ok) return { id, status: `http_${res.status}` };
  return res.json();
}
async function cancelPrediction(id) {
  if (DRY) return mockCancel(id);
  const res = await fetch(`${API}/predictions/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
    headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
  });
  return { ok: res.ok, status: res.status, text: (await res.text()).slice(0, 300) };
}
function outputUrl(pred) {
  const out = pred?.output;
  if (typeof out === "string" && out) return out;
  if (Array.isArray(out)) { const v = out.find((x) => typeof x === "string"); if (v) return v; }
  return null;
}
async function download(url, dest) {
  if (DRY) {
    mock.downloads.push(dest);
    await mkdir(path.dirname(dest), { recursive: true });
    await writeFile(dest, Buffer.from(`dry-run mock replicate video ${path.basename(dest)}\n`));
    return;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status}`);
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
}

/* ---------- fal fallback ---------- */
async function submitFal(job, prepared) {
  const promptDir = path.join(ROOT, "build", "seedance_prompts");
  await mkdir(promptDir, { recursive: true });
  const promptFile = path.join(promptDir, `${job.id}.txt`);
  const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
  if (!prompt || !prompt.trim()) throw new Error(`[${job.id}] missing prompt for fal fallback`);
  await writeFile(promptFile, prompt.trim(), "utf8");
  const falFile = job.file.replace(/\.mp4$/, "_fal.mp4");
  const startFile = prepared?.start?.file ?? job.start;
  const endFile = prepared?.end?.file ?? job.end;
  const childArgs = [
    path.join(ROOT, "scripts", "providers", "fal_seedance.mjs"),
    "--id", job.id,
    "--file", falFile,
    "--start", startFile,
    "--original-start", job.start,
    "--animal", job.animal || ANIMAL,
    "--phase", phaseOfJob(job),
    "--prompt-file", path.relative(ROOT, promptFile).replaceAll("\\", "/"),
    "--why", `${job.why ?? ""}; fallback after Replicate timeout`.trim(),
    "--tag", TAG,
    "--run", RUN_REL,
  ];
  if (endFile) childArgs.push("--end", endFile);
  if (job.end) childArgs.push("--original-end", job.end);
  if (CAP > 0) childArgs.push("--cap", String(CAP));
  if (job.no_last_frame) childArgs.push("--no-last-frame");
  if (DRY) childArgs.push("--dry-run");
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, childArgs, { cwd: ROOT, stdio: "inherit" });
    child.on("error", reject);
    child.on("close", (code) => code === 0 ? resolve() : reject(new Error(`fal fallback exited ${code}`)));
  });
  return falFile;
}

/* ---------- late Replicate recovery ---------- */
async function recoverLate(job, entry, pending) {
  if (!entry?.prediction_id || entry.late_downloaded) return false;
  const pred = await pollPrediction(entry.prediction_id);
  if (pred.status !== "succeeded") return false;
  const url = outputUrl(pred);
  if (!url) return false;
  const lateFile = path.join(STORE, job.file.replace(/\.mp4$/, "_late.mp4"));
  if (await exists(lateFile)) { entry.late_downloaded = true; entry.late_output = path.relative(ROOT, lateFile).replaceAll("\\", "/"); await writePending(pending); return false; }
  await download(url, lateFile);
  await writeFile(lateFile.replace(/\.mp4$/, ".prediction.json"), `${JSON.stringify(pred, null, 2)}\n`, "utf8");
  entry.late_downloaded = true;
  entry.late_output = path.relative(ROOT, lateFile).replaceAll("\\", "/");
  entry.late_at = now();
  await writePending(pending);
  await log("late_replicate_output", { id: job.id, prediction_id: entry.prediction_id, output: entry.late_output, note: "downloaded once as an extra take" });
  await appendCost({
    timestamp: now(), label: `Seedance ${job.id} late`, provider: "replicate", model: MODEL, estimate_usd: 0, actual_usd: "",
    job_id: entry.prediction_id, status: "late", output: entry.late_output,
    note: `run=${TAG}; late Replicate output after fallback; downloaded once as an extra take; cost already counted in the timeout row`,
  });
  return true;
}

/* ---------- main flow ---------- */
async function runJob(job, pending) {
  const file = job.file;
  const dest = path.join(STORE, file);
  let entry = pending.find((e) => e.id === job.id && e.file === file);
  if (!entry) {
    entry = { id: job.id, file, start: job.start, end: job.end ?? null, prompt_file: job.prompt_file ?? null, why: job.why ?? null, status: "new", cancel_attempts: 0, created_at: now() };
    pending.push(entry);
    await writePending(pending);
  }

  // already complete (primary) -> skip, no late duplicate
  if (entry.status === "downloaded" && (await exists(dest))) {
    console.log(`[${job.id}] already downloaded; skip`);
    return;
  }
  if (entry.fal_fallback && entry.late_downloaded) {
    console.log(`[${job.id}] fallback + late take already recorded; skip`);
    return;
  }
  if (entry.fal_fallback) {
    await recoverLate(job, entry, pending);
    console.log(`[${job.id}] fal fallback already recorded; late check done; no Replicate resubmit`);
    return;
  }

  const prepared = await ensurePrepared(job, entry, pending);
  let predictionId = entry.prediction_id;
  if (!predictionId) {
    if (CAP > 0) {
      const s = await spent(TAG);
      if (s + REPLICATE_EST > CAP + 1e-9) throw new Error(`HARD CAP: ${job.id} would project $${money(s + REPLICATE_EST)} > $${money(CAP)}`);
    }
    const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
    if (!prompt || !prompt.trim()) throw new Error(`[${job.id}] missing prompt`);
    const startPrepared = prepared.start.file;
    const endPrepared = prepared.end?.file ?? startPrepared;
    const anchorUrl = await uploadImage(startPrepared);
    const endUrl = job.end && job.end !== job.start && endPrepared ? await uploadImage(endPrepared) : anchorUrl;
    const input = {
      image: anchorUrl,
      prompt: prompt.trim(),
      duration: DURATION,
      resolution: "720p",
      aspect_ratio: "9:16",
      generate_audio: false,
    };
    if (!job.no_last_frame) input.last_frame_image = endUrl;
    predictionId = await createPrediction(input);
    entry.prediction_id = predictionId;
    entry.status = "submitted";
    entry.submitted_at = now();
    entry.anchor_url = anchorUrl;
    entry.end_url = endUrl;
    await writePending(pending); // prediction id persisted BEFORE polling
    await log("replicate_submitted", { id: job.id, prediction_id: predictionId });
    console.log(`[${job.id}] submitted ${predictionId}`);
  } else {
    await log("replicate_resume", { id: job.id, prediction_id: predictionId, status: entry.status });
    console.log(`[${job.id}] resuming ${predictionId} (${entry.status}); no resubmit`);
  }

  // poll up to the timeout
  const stepMs = DRY ? 10 : 5000;
  const maxPolls = DRY ? 2 : Math.ceil((TIMEOUT_MIN * 60 * 1000) / stepMs);
  let pred = null;
  for (let polls = 0; polls < maxPolls; polls += 1) {
    pred = await pollPrediction(predictionId);
    const st = String(pred.status || "").toLowerCase();
    if (st === "succeeded" || st === "failed" || st === "canceled") break;
    if (polls + 1 < maxPolls) await sleep(stepMs);
  }

  const status = String(pred?.status || "").toLowerCase();
  if (status === "succeeded") {
    const url = outputUrl(pred);
    if (!url) throw new Error(`[${job.id}] replicate succeeded without output URL`);
    await download(url, dest);
    await writeFile(dest.replace(/\.mp4$/, ".prediction.json"), `${JSON.stringify(pred, null, 2)}\n`, "utf8");
    entry.status = "downloaded"; entry.downloaded_at = now();
    entry.output = path.relative(ROOT, dest).replaceAll("\\", "/");
    await writePending(pending);
    await log("replicate_output", { id: job.id, prediction_id: predictionId, output: entry.output });
    await appendCost({
      timestamp: now(), label: `Seedance ${job.id}`, provider: "replicate", model: MODEL, estimate_usd: REPLICATE_EST, actual_usd: "",
      job_id: predictionId, status: "ok", output: entry.output,
      note: `run=${TAG}; duration=${DURATION}s; Replicate primary; provider did not report cost; estimate used`,
    });
    console.log(`[${job.id}] -> ${entry.output}`);
    return;
  }
  if (status === "failed" || status === "canceled") {
    entry.status = "failed"; entry.error = String(pred?.error || status).slice(0, 400); entry.failed_at = now();
    await writePending(pending);
    await appendCost({
      timestamp: now(), label: `Seedance ${job.id}`, provider: "replicate", model: MODEL, estimate_usd: REPLICATE_EST, actual_usd: "",
      job_id: predictionId, status: "failed", output: "",
      note: `run=${TAG}; Replicate ${status}; not resubmitted; ${entry.error}`,
    });
    console.log(`[${job.id}] Replicate ${status}; not resubmitted`);
    return;
  }

  // timeout -> cancel once -> fal fallback
  entry.status = "timed_out"; entry.timed_out_at = now(); entry.timeout_min = TIMEOUT_MIN;
  await writePending(pending);
  await log("replicate_timeout", { id: job.id, prediction_id: predictionId, timeout_min: TIMEOUT_MIN });
  await appendCost({
    timestamp: now(), label: `Seedance ${job.id}`, provider: "replicate", model: MODEL, estimate_usd: REPLICATE_EST, actual_usd: "",
    job_id: predictionId, status: "timeout", output: "",
    note: `run=${TAG}; no output after ${TIMEOUT_MIN} min; cancel attempted once; fal fallback next; provider did not report cost; estimate used`,
  });

  if (!entry.cancel_attempts) {
    let c;
    try { c = await cancelPrediction(predictionId); }
    catch (e) { c = { ok: false, status: 0, text: String(e.message || e).slice(0, 300) }; }
    entry.cancel_attempts = 1;
    entry.cancel_result = c;
    entry.canceled_at = now();
    await writePending(pending);
    await log("replicate_cancel", { id: job.id, prediction_id: predictionId, ok: c.ok, status: c.status, text: c.text });
    console.log(`[${job.id}] cancel attempted once: ${c.status} ${c.ok ? "ok" : "failed"}`);
  } else {
    await log("replicate_cancel_skipped", { id: job.id, prediction_id: predictionId, note: "already attempted once" });
  }

  try {
    const falFile = await submitFal(job, prepared);
    entry.fal_fallback = true;
    entry.fal_output = path.relative(ROOT, path.join(FAL_STORE, falFile)).replaceAll("\\", "/");
    entry.fal_at = now();
    entry.status = "fal_fallback";
    await writePending(pending);
    await log("fal_fallback_done", { id: job.id, output: entry.fal_output });
    console.log(`[${job.id}] fal fallback -> ${entry.fal_output}`);
  } catch (e) {
    entry.fal_error = String(e.message || e).slice(0, 400);
    entry.status = "fallback_failed";
    await writePending(pending);
    await log("fal_fallback_failed", { id: job.id, error: entry.fal_error });
    console.error(`[${job.id}] fal fallback FAILED: ${entry.fal_error}`);
    return;
  }

  // a late Replicate output is downloaded once, as an extra take
  await recoverLate(job, entry, pending);
}

async function runAll(jobs) {
  const pending = await readPending();
  for (const job of jobs) await runJob(job, pending);
}

async function loadJobs() {
  const jobsFile = arg("jobs");
  if (jobsFile) {
    const data = JSON.parse(await readFile(path.join(ROOT, jobsFile), "utf8"));
    return Array.isArray(data) ? data : data.jobs;
  }
  if (arg("id")) {
    return [{ id: arg("id"), file: arg("file") ?? `${arg("id")}.mp4`, start: arg("start"), end: arg("end") ?? null, prompt_file: arg("prompt-file"), prompt: arg("prompt"), why: arg("why") ?? "", animal: arg("animal") ?? null, phase: arg("phase") ?? null }];
  }
  if (DRY && SELF_CHECK) {
    // Real anchors of both kinds: send_as_is (room-v2 bases) and preshrink (anchors on the pack plate).
    return [
      { id: "MOCK-TIMEOUT", file: "MOCK-TIMEOUT.mp4", start: "out/room-v2/bases/base_day_sitting_S18_c2.png", prompt: "mock prompt for the timeout job", why: "dry-run timeout job", animal: "mikki", phase: "day" },
      { id: "MOCK-TIMEOUT-END", file: "MOCK-TIMEOUT-END.mp4", start: "out/room-v2/bases/base_day_sitting_S18_c2.png", end: "out/room-v2/bases/base_day_standing_S18.png", prompt: "mock prompt for the timeout end!=start job", why: "dry-run timeout end frame job", animal: "mikki", phase: "day" },
      { id: "MOCK-END", file: "MOCK-END.mp4", start: "out/loops-20/anchors3d/MK-S-57_anchor.png", end: "out/loops-20/anchors3/MK-S-50a_anchor.png", prompt: "mock prompt for the end!=start job", why: "dry-run end frame job", animal: "mikki", phase: "day" },
      { id: "MOCK-OK", file: "MOCK-OK.mp4", start: "out/loops-20/anchors3/MK-S-59b_anchor.png", prompt: "mock prompt for the normal job", why: "dry-run normal job", animal: "mikki", phase: "night" },
    ];
  }
  return [];
}

async function readPrepareLogCount() {
  try {
    const text = await readFile(FALLBACK_LOG, "utf8");
    return text.split("\n").filter((line) => line.includes('"action":"inputs_prepared"')).length;
  } catch {
    return 0;
  }
}

async function readFalPrompt(id) {
  try {
    return JSON.parse(await readFile(path.join(FAL_STORE, `${id}_fal.prompt.json`), "utf8"));
  } catch {
    return null;
  }
}

async function main() {
  const jobs = await loadJobs();
  if (!jobs.length) { console.log("no jobs"); return; }
  if (DRY && SELF_CHECK) {
    await runAll(jobs);
    const first = { created: mock.created, cancels: mock.cancels, downloads: mock.downloads.length };
    const prepareCountFirst = await readPrepareLogCount();
    const pendingAfterFirst = await readPending();
    const preparedNamesOk = [];
    const pendingPrepared = {};
    for (const job of jobs) {
      const entry = pendingAfterFirst.find((e) => e.id === job.id);
      const ip = entry?.inputs_prepared;
      const endAnchor = job.end && job.end !== job.start ? job.end : job.start;
      const expStart = `${preparedStem(job.start, job.phase)}.png`;
      const expEnd = `${preparedStem(endAnchor, job.phase)}.png`;
      let ok = Boolean(ip && ip.animal === (job.animal || ANIMAL) && ip.phase === job.phase
        && String(ip.start_prepared).endsWith(`/${expStart}`)
        && path.basename(String(ip.start_prepared)) === expStart
        && (job.end && job.end !== job.start ? String(ip.end_prepared || "").endsWith(`/${expEnd}`) : true));
      if (ok) {
        try {
          verifyPrepared(ip.start_prepared);
          if (job.end && job.end !== job.start) verifyPrepared(ip.end_prepared);
        } catch { ok = false; }
      }
      preparedNamesOk.push(ok);
      pendingPrepared[job.id] = { start: ip?.start_prepared, end: ip?.end_prepared, expectedStart: expStart, expectedEnd: expEnd };
    }
    // Replicate mock received prepared start and end for every job.
    const replicatePreparedOk = mock.inputs.length === jobs.length && jobs.every((job) => {
      const expStart = `${preparedStem(job.start, job.phase)}.png`;
      const endAnchor = job.end && job.end !== job.start ? job.end : job.start;
      const expEnd = `${preparedStem(endAnchor, job.phase)}.png`;
      return mock.inputs.some((inp) => String(inp.image).endsWith(`/${expStart}`)
        && String(inp.last_frame_image).endsWith(`/${expEnd}`));
    });
    // fal mock received prepared start and end for the jobs that fell back to fal.
    const falJobs = ["MOCK-TIMEOUT", "MOCK-TIMEOUT-END"];
    const falPreparedOk = [];
    for (const id of falJobs) {
      const p = await readFalPrompt(id);
      const job = jobs.find((j) => j.id === id);
      const expStart = `${preparedStem(job.start, job.phase)}.png`;
      const endAnchor = job.end && job.end !== job.start ? job.end : job.start;
      const expEnd = `${preparedStem(endAnchor, job.phase)}.png`;
      const startOk = Boolean(p && (String(p.start_prepared || p.start).endsWith(`/${expStart}`)
        || String(p.start_prepared || p.start) === pendingPrepared[id].start));
      const endOk = Boolean(p && (String(p.end_prepared || p.end).endsWith(`/${expEnd}`)
        || String(p.end_prepared || p.end) === pendingPrepared[id].end));
      const originalsOk = Boolean(p && String(p.start_original || "") === job.start
        && (job.end ? String(p.end_original || "") === job.end : true));
      falPreparedOk.push(startOk && endOk && originalsOk);
    }
    // Second run: completed/fallback jobs are skipped, nothing prepared twice.
    await runAll(jobs);
    const second = { created: mock.created, cancels: mock.cancels, downloads: mock.downloads.length };
    const prepareCountSecond = await readPrepareLogCount();
    const reuseOk = prepareCountSecond === prepareCountFirst;

    // Resume path: a pending job with status timed_out and entry.inputs_prepared must reuse it
    // (no new prepare_input call) and pass the reused prepared frames to fal.
    const resumeJob = {
      id: "MOCK-RESUME", file: "MOCK-RESUME.mp4",
      start: "out/loops-20/anchors3/MK-S-59b_anchor.png", end: null,
      prompt: "mock prompt for the resume path job", why: "resume from pending", animal: "mikki", phase: "night",
    };
    const resumeSource = pendingAfterFirst.find((e) => e.id === "MOCK-OK").inputs_prepared;
    const pendingForResume = await readPending();
    pendingForResume.push({
      id: resumeJob.id, file: resumeJob.file, start: resumeJob.start, end: null,
      prompt_file: null, why: resumeJob.why, status: "timed_out", cancel_attempts: 0,
      created_at: now(), prediction_id: "mock-resume-slow",
      inputs_prepared: resumeSource,
    });
    await writePending(pendingForResume);
    mock.polls["mock-resume-slow"] = 0;
    mock.slowIds.add("mock-resume-slow");
    const prepareCountBeforeResume = await readPrepareLogCount();
    await runAll([resumeJob]);
    const prepareCountAfterResume = await readPrepareLogCount();
    const resumePrompt = await readFalPrompt("MOCK-RESUME");
    const resumeReuseOk = prepareCountAfterResume === prepareCountBeforeResume
      && Boolean(resumePrompt)
      && String(resumePrompt.start_prepared || resumePrompt.start) === resumeSource.start_prepared
      && String(resumePrompt.start_original || "") === resumeJob.start;

    const endCheck = {
      prepared_names_ok: preparedNamesOk.every(Boolean),
      prepared_names_detail: preparedNamesOk,
      replicate_prepared_ok: replicatePreparedOk,
      fal_prepared_ok: falPreparedOk.every(Boolean),
      fal_prepared_detail: falPreparedOk,
      prepare_not_repeated: reuseOk,
      resume_reuses_inputs_prepared: resumeReuseOk,
      prepare_counts: { first: prepareCountFirst, second: prepareCountSecond, before_resume: prepareCountBeforeResume, after_resume: prepareCountAfterResume },
      pending_prepared: Object.fromEntries(Object.entries(pendingPrepared).map(([k, v]) => [k, { start: v.start, end: v.end }])),
    };
    const ok = mock.created === jobs.length && second.created === first.created
      && Object.values(endCheck).filter((v) => typeof v === "boolean").every(Boolean);
    console.log(JSON.stringify({ self_check: true, first, second, created_total: mock.created, end_frame_check: endCheck, ok }, null, 2));
    return;
  }
  await runAll(jobs);
}
await main();
