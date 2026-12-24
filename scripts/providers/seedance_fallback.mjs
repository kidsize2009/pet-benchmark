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
import { spawn } from "node:child_process";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";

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
const STORE = DRY ? MOCK_DIR : RAW;
const FAL_STORE = DRY ? path.join(ROOT, "build", "mock_fal") : RAW;
const PENDING = path.join(STORE, "_replicate_pending.json");
const COSTS = DRY ? path.join(MOCK_DIR, "costs.csv") : path.join(RUN, "costs.csv");
const FALLBACK_LOG = path.join(STORE, "fallback_log.jsonl");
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
async function submitFal(job) {
  const promptDir = path.join(ROOT, "build", "seedance_prompts");
  await mkdir(promptDir, { recursive: true });
  const promptFile = path.join(promptDir, `${job.id}.txt`);
  const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
  if (!prompt || !prompt.trim()) throw new Error(`[${job.id}] missing prompt for fal fallback`);
  await writeFile(promptFile, prompt.trim(), "utf8");
  const falFile = job.file.replace(/\.mp4$/, "_fal.mp4");
  const childArgs = [
    path.join(ROOT, "scripts", "providers", "fal_seedance.mjs"),
    "--id", job.id,
    "--file", falFile,
    "--start", job.start,
    "--prompt-file", path.relative(ROOT, promptFile).replaceAll("\\", "/"),
    "--why", `${job.why ?? ""}; fallback after Replicate timeout`.trim(),
    "--tag", TAG,
    "--run", RUN_REL,
  ];
  if (job.end) childArgs.push("--end", job.end);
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

  let predictionId = entry.prediction_id;
  if (!predictionId) {
    if (CAP > 0) {
      const s = await spent(TAG);
      if (s + REPLICATE_EST > CAP + 1e-9) throw new Error(`HARD CAP: ${job.id} would project $${money(s + REPLICATE_EST)} > $${money(CAP)}`);
    }
    const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
    if (!prompt || !prompt.trim()) throw new Error(`[${job.id}] missing prompt`);
    const anchorUrl = await uploadImage(job.start);
    const endUrl = job.end && job.end !== job.start ? await uploadImage(job.end) : anchorUrl;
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
    const falFile = await submitFal(job);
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
    return [{ id: arg("id"), file: arg("file") ?? `${arg("id")}.mp4`, start: arg("start"), end: arg("end") ?? null, prompt_file: arg("prompt-file"), prompt: arg("prompt"), why: arg("why") ?? "" }];
  }
  if (DRY && SELF_CHECK) {
    return [
      { id: "MOCK-TIMEOUT", file: "MOCK-TIMEOUT.mp4", start: "build/guide_64a.png", prompt: "mock prompt for the timeout job", why: "dry-run timeout job" },
      { id: "MOCK-TIMEOUT-END", file: "MOCK-TIMEOUT-END.mp4", start: "out/onb-hero/anchors/onb_cushion_green.png", end: "out/onb-hero/anchors/onb_sit_green_comp_sharp.png", prompt: "mock prompt for the timeout end!=start job", why: "dry-run timeout end frame job" },
      { id: "MOCK-END", file: "MOCK-END.mp4", start: "out/onb-hero/anchors/onb_cushion_green.png", end: "out/onb-hero/anchors/onb_sit_green_comp_sharp.png", prompt: "mock prompt for the end!=start job", why: "dry-run end frame job" },
      { id: "MOCK-OK", file: "MOCK-OK.mp4", start: "build/guide_64a.png", prompt: "mock prompt for the normal job", why: "dry-run normal job" },
    ];
  }
  return [];
}

async function main() {
  const jobs = await loadJobs();
  if (!jobs.length) { console.log("no jobs"); return; }
  if (DRY && SELF_CHECK) {
    await runAll(jobs);
    const first = { created: mock.created, cancels: mock.cancels, downloads: mock.downloads.length };
    await runAll(jobs);
    const second = { created: mock.created, cancels: mock.cancels, downloads: mock.downloads.length };
    // verify both providers send the entry's own end frame; existing no-end jobs keep start=end behavior
    const repEndOk = mock.inputs.some((inp) => String(inp.image).endsWith("onb_cushion_green.png") && String(inp.last_frame_image).endsWith("onb_sit_green_comp_sharp.png"));
    const repDefaultOk = mock.inputs.some((inp) => String(inp.image).endsWith("guide_64a.png") && inp.last_frame_image === inp.image);
    const mockPrompts = {};
    for (const f of ["MOCK-TIMEOUT_fal.prompt.json", "MOCK-TIMEOUT-END_fal.prompt.json"]) {
      try { mockPrompts[f] = JSON.parse(await readFile(path.join(FAL_STORE, f), "utf8")); } catch { mockPrompts[f] = null; }
    }
    const falEndOk = Boolean(mockPrompts["MOCK-TIMEOUT-END_fal.prompt.json"] && String(mockPrompts["MOCK-TIMEOUT-END_fal.prompt.json"].end).endsWith("onb_sit_green_comp_sharp.png"));
    const falDefaultOk = Boolean(mockPrompts["MOCK-TIMEOUT_fal.prompt.json"] && mockPrompts["MOCK-TIMEOUT_fal.prompt.json"].end === "build/guide_64a.png");
    const endCheck = { replicate_end_frame_ok: repEndOk, replicate_default_ok: repDefaultOk, fal_end_frame_ok: falEndOk, fal_default_ok: falDefaultOk };
    const ok = mock.created === jobs.length && second.created === first.created && Object.values(endCheck).every(Boolean);
    console.log(JSON.stringify({ self_check: true, first, second, created_total: mock.created, end_frame_check: endCheck, ok }, null, 2));
    return;
  }
  await runAll(jobs);
}
await main();
