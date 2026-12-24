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

async function generateClip(job, { cap, tag }) {
  const id = job.id;
  const version = Number(job.version ?? 1);
  const label = `Seedance ${id}${version > 1 ? ` v${version}` : ""}`;
  const file = job.file;
  const dest = path.join(RAW, file);
  if (dryRun) {
    await mkdir(RAW, { recursive: true });
    const prompt = job.prompt ?? (job.prompt_file ? await readFile(path.join(ROOT, job.prompt_file), "utf8") : "");
    await writeFile(dest, Buffer.from("dry-run mock fal video\n"));
    const rel = path.relative(ROOT, dest).replaceAll("\\", "/");
    const endRel = (job.no_last_frame || args.includes("--no-last-frame")) ? null : (job.end ?? job.start);
    await writeFile(dest.replace(/\.mp4$/, ".prediction.json"), `${JSON.stringify({ id, endpoint: ENDPOINT, request_id: `mock-fal-${id}`, status: "DRY_RUN", received_at: now() }, null, 2)}\n`, "utf8");
    await writeFile(dest.replace(/\.mp4$/, ".prompt.json"), `${JSON.stringify({ id, version, start: job.start, end: endRel, endpoint: ENDPOINT, full_prompt: prompt.trim(), why: job.why ?? null, request_id: `mock-fal-${id}`, file: rel, generated_at: now(), dry_run: true }, null, 2)}\n`, "utf8");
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
    const anchorUrl = await uploadAnchor(job.start);
    const noLast = job.no_last_frame || args.includes("--no-last-frame");
    const endPath = job.end ?? job.start;
    const endUrl = noLast ? null : (endPath !== job.start ? await uploadAnchor(endPath) : anchorUrl);
    const input = {
      prompt: prompt.trim(),
      image_url: anchorUrl,
      duration: String(DURATION),
      aspect_ratio: "9:16",
      resolution: "720p",
      generate_audio: false,
      codec: "H264",
    };
    if (!noLast) input.end_image_url = endUrl;
    const submitted = await fal.queue.submit(ENDPOINT, { input });
    entry = {
      id, version, file, start: job.start, end: endPath,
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
  await writeFile(dest.replace(/\.mp4$/, ".prompt.json"), `${JSON.stringify({ id, version, start: job.start, end: (job.no_last_frame || args.includes("--no-last-frame")) ? null : (job.end ?? job.start), duration: DURATION, endpoint: ENDPOINT, action: job.action ?? null, full_prompt: (entry.prompt ?? job.prompt ?? "").trim() || null, suffix_ids: job.suffix_ids ?? null, why: job.why ?? null, request_id: entry.request_id, file: path.relative(ROOT, dest).replaceAll("\\", "/"), generated_at: now() }, null, 2)}\n`, "utf8");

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
