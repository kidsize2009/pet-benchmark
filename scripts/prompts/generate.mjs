#!/usr/bin/env node
import path from "node:path";
import {
  ROOT,
  SEEDANCE_MODEL,
  SEEDANCE_RATE_USD_S,
  exists,
  latestVersion,
  loadEntries,
  resolveRepoPath,
  toRepoPath,
  writeEntryFile,
} from "./lib.mjs";

const HELP = `Usage: node scripts/prompts/generate.mjs [--ids ID,ID] [--all] [options]

Options:
  --dry-run           Print prompt and cost only. No network, no env, no spend.
  --cap <usd>         Hard budget cap. Required for a real run.
  --version <n>       Prompt version to use (default: latest).
  --out <dir>         Output root (default: out/prompt-runs).
  --run <tag>         Run tag stored in the take note and costs.csv.
  --costs <file>      Append one row per generation attempt to this CSV.
  --help              Show this help.

Real runs use Replicate ${SEEDANCE_MODEL} at $${SEEDANCE_RATE_USD_S}/s and write
each take back into prompts/library/mikki/<ID>.json.
`;

function parseArgs(argv) {
  const opts = { ids: [], all: false, dryRun: false, cap: null, version: null, out: path.join(ROOT, "out", "prompt-runs"), run: null, costs: null };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--ids") opts.ids.push(...String(argv[++i] || "").split(",").map((value) => value.trim()).filter(Boolean));
    else if (arg === "--all") opts.all = true;
    else if (arg === "--dry-run") opts.dryRun = true;
    else if (arg === "--cap") opts.cap = Number(argv[++i]);
    else if (arg === "--version") opts.version = Number(argv[++i]);
    else if (arg === "--out") opts.out = path.resolve(argv[++i]);
    else if (arg === "--run") opts.run = String(argv[++i] || "").trim() || null;
    else if (arg === "--costs") opts.costs = path.resolve(argv[++i]);
    else if (arg.startsWith("--")) throw new Error(`Unknown option: ${arg}`);
    else opts.ids.push(arg);
  }
  return opts;
}

const opts = parseArgs(process.argv.slice(2));
if (opts.help) {
  process.stdout.write(HELP);
  process.exit(0);
}

const all = await loadEntries();
const selected = opts.all ? all : all.filter(({ entry }) => opts.ids.includes(entry.id));
if (selected.length === 0) {
  console.error("No entries selected. Use --ids or --all.");
  process.exit(2);
}

const jobs = [];
for (const { file, entry } of selected) {
  const version = opts.version == null
    ? latestVersion(entry)
    : entry.versions.find((item) => Number(item.v) === opts.version);
  if (!version) {
    console.error(`${entry.id}: version not found`);
    process.exit(2);
  }
  const duration = Number(entry.duration);
  if (!Number.isFinite(duration) || duration <= 0) {
    console.error(`${entry.id}: invalid duration`);
    process.exit(2);
  }
  const estimate = Number((duration * SEEDANCE_RATE_USD_S).toFixed(4));
  jobs.push({ file, entry, version, duration, estimate });
}

const total = Number(jobs.reduce((sum, job) => sum + job.estimate, 0).toFixed(4));
console.log(`Selected ${jobs.length} entr${jobs.length === 1 ? "y" : "ies"}; estimated cost $${total.toFixed(4)}${opts.cap == null ? "" : ` / cap $${opts.cap.toFixed(4)}`}`);
for (const job of jobs) {
  console.log("");
  console.log(`[${job.entry.id}] v${job.version.v} ${job.entry.type} ${job.duration}s est=$${job.estimate.toFixed(4)}`);
  console.log(`start: ${job.entry.start}`);
  console.log(`end:   ${job.entry.end}`);
  console.log(`prompt: ${job.version.full_prompt}`);
}

if (opts.dryRun) {
  console.log("");
  console.log("Dry run: no calls, no files written, no cost.");
  process.exit(0);
}

if (opts.cap == null || !Number.isFinite(opts.cap)) {
  console.error("Real generation requires --cap <usd>.");
  process.exit(2);
}
if (total > opts.cap) {
  console.error(`Budget cap exceeded: $${total.toFixed(4)} > $${opts.cap.toFixed(4)}`);
  process.exit(2);
}
for (const job of jobs) {
  for (const value of [job.entry.start, job.entry.end]) {
    if (!(await exists(resolveRepoPath(value)))) {
      console.error(`${job.entry.id}: file not found: ${value}`);
      process.exit(2);
    }
  }
}

const { config: loadEnv } = await import("dotenv");
const { fal } = await import("@fal-ai/client");
loadEnv({ path: path.join(ROOT, ".env") });
const FAL_KEY = process.env.FAL_KEY ?? "";
const REP_TOKEN = process.env.REPLICATE_API_TOKEN ?? "";
if (!FAL_KEY) throw new Error("FAL_KEY missing");
if (!REP_TOKEN) throw new Error("REPLICATE_API_TOKEN missing");
fal.config({ credentials: FAL_KEY });

const REP_API = "https://api.replicate.com/v1";
const headers = () => ({ Authorization: `Bearer ${REP_TOKEN}`, "Content-Type": "application/json" });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function createPrediction(input) {
  for (let waits = 0; ; ) {
    let res;
    try {
      res = await fetch(`${REP_API}/models/${SEEDANCE_MODEL}/predictions`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ input }),
      });
    } catch (error) {
      waits += 1;
      if (waits > 6) throw error;
      console.warn(`[create] transient network error (${error.message}); retry ${waits}/6`);
      await sleep(5000 * waits);
      continue;
    }
    if (res.status === 429 && waits < 12) {
      waits += 1;
      await sleep(25000 * waits);
      continue;
    }
    if (res.status >= 500 && waits < 6) {
      waits += 1;
      await sleep(5000 * waits);
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 400)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function waitPrediction(id) {
  const deadline = Date.now() + 30 * 60 * 1000;
  let transient = 0;
  while (Date.now() < deadline) {
    await sleep(4000);
    let res;
    try {
      res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, { headers: { Authorization: `Bearer ${REP_TOKEN}` } });
    } catch (error) {
      transient += 1;
      console.warn(`[poll] transient network error (${error.message}); keeping prediction ${id}; retry ${transient}`);
      await sleep(Math.min(20000, 2000 * transient));
      continue;
    }
    if (!res.ok) {
      if (res.status === 429 || res.status >= 500) {
        transient += 1;
        console.warn(`[poll] HTTP ${res.status}; keeping prediction ${id}; retry ${transient}`);
        await sleep(Math.min(20000, 2000 * transient));
        continue;
      }
      throw new Error(`replicate poll ${res.status}`);
    }
    const data = await res.json();
    const status = String(data.status || "").toLowerCase();
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${String(data.error || "")}`);
  }
  throw new Error("replicate prediction timed out");
}

function outputUrl(prediction) {
  const output = prediction.output;
  if (typeof output === "string" && output) return output;
  if (Array.isArray(output)) {
    const value = output.find((item) => typeof item === "string");
    if (value) return value;
  }
  throw new Error("replicate returned no output URL");
}

function predictionCost(prediction) {
  const metrics = prediction.metrics || {};
  for (const value of [prediction.cost, prediction.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

const runStamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\..+$/, "");
const runDir = path.join(opts.out, runStamp);
const runTag = opts.run || "";
let spent = 0;

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

async function appendCost(row) {
  if (!opts.costs) return;
  const { access, appendFile, mkdir, writeFile } = await import("node:fs/promises");
  let present = true;
  try {
    await access(opts.costs);
  } catch {
    present = false;
  }
  if (!present) {
    await mkdir(path.dirname(opts.costs), { recursive: true });
    await writeFile(opts.costs, "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n", "utf8");
  }
  const header = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(opts.costs, `${header.map((key) => csvCell(row[key])).join(",")}\n`, "utf8");
}

for (const job of jobs) {
  if (spent + job.estimate > opts.cap) {
    console.error(`Stopping before ${job.entry.id}: cap would be exceeded.`);
    break;
  }
  console.log("");
  console.log(`[${job.entry.id}] uploading start/end frames`);
  const startBuffer = await (await import("node:fs/promises")).readFile(resolveRepoPath(job.entry.start));
  const endBuffer = await (await import("node:fs/promises")).readFile(resolveRepoPath(job.entry.end));
  const imageUrl = await fal.storage.upload(new Blob([startBuffer], { type: "image/png" }));
  const lastUrl = job.entry.start === job.entry.end
    ? imageUrl
    : await fal.storage.upload(new Blob([endBuffer], { type: "image/png" }));

  const input = {
    image: imageUrl,
    last_frame_image: lastUrl,
    prompt: job.version.full_prompt,
    duration: job.duration,
    resolution: "720p",
    aspect_ratio: "9:16",
    generate_audio: false,
  };
  let final = null;
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    let predictionId = null;
    let prediction = null;
    try {
      console.log(`[${job.entry.id}] prediction (attempt ${attempt})`);
      predictionId = await createPrediction(input);
      prediction = await waitPrediction(predictionId);
      const { mkdir, writeFile } = await import("node:fs/promises");
      await mkdir(runDir, { recursive: true });
      const outFile = path.join(runDir, `${job.entry.id}.mp4`);
      const download = await fetch(outputUrl(prediction));
      if (!download.ok) throw new Error(`download ${download.status}`);
      await writeFile(outFile, Buffer.from(await download.arrayBuffer()));
      await writeFile(path.join(runDir, `${job.entry.id}.prediction.json`), `${JSON.stringify(prediction, null, 2)}\n`, "utf8");
      const actual = predictionCost(prediction);
      const cost = actual ?? job.estimate;
      spent += cost;
      await appendCost({
        timestamp: new Date().toISOString(),
        label: `Seedance ${job.entry.id}`,
        provider: "replicate",
        model: SEEDANCE_MODEL,
        estimate_usd: job.estimate,
        actual_usd: actual ?? "",
        job_id: predictionId,
        status: "ok",
        output: toRepoPath(outFile),
        note: `run=${runTag}; duration=${job.duration}s; attempt=${attempt}; ${actual == null ? "provider did not report cost; estimate used" : "provider-reported cost"}`,
      });
      final = { prediction, predictionId, outFile, cost, actual, attempt };
      break;
    } catch (error) {
      const actual = prediction ? predictionCost(prediction) : null;
      const cost = actual ?? job.estimate;
      spent += cost;
      await appendCost({
        timestamp: new Date().toISOString(),
        label: `Seedance ${job.entry.id}`,
        provider: "replicate",
        model: SEEDANCE_MODEL,
        estimate_usd: job.estimate,
        actual_usd: actual ?? "",
        job_id: predictionId || "",
        status: attempt >= 2 ? "rejected" : "retry",
        output: "",
        note: `run=${runTag}; duration=${job.duration}s; attempt=${attempt}; ${String(error.message || error).slice(0, 400)}`,
      });
      console.error(`[${job.entry.id}] attempt ${attempt} failed: ${error.message}`);
      if (attempt >= 2) throw error;
      if (spent + job.estimate > opts.cap) throw new Error(`${job.entry.id}: retry would exceed the budget cap`);
      console.warn(`[${job.entry.id}] retrying once`);
      await sleep(5000);
    }
  }
  if (!final) throw new Error(`${job.entry.id}: no final take`);
  job.entry.takes.push({
    v: job.version.v,
    run: toRepoPath(runDir),
    file: toRepoPath(final.outFile),
    prediction_id: final.predictionId,
    cost: final.cost,
    verdict: null,
    defects: [],
    note: `generated ${new Date().toISOString()}; run=${runTag}; attempt=${final.attempt}; ${final.actual == null ? "provider did not report cost; estimate used" : "provider-reported cost"}`,
    flags: { jerks: null, ramp: null, cushion: null, return_to_anchor: null },
  });
  await writeEntryFile(job.file, job.entry);
  console.log(`[${job.entry.id}] -> ${toRepoPath(final.outFile)} $${final.cost.toFixed(4)}`);
}
console.log("");
console.log(`Done. Estimated/charged this run: $${spent.toFixed(4)}.`);
