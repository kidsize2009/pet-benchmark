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
  --help              Show this help.

Real runs use Replicate ${SEEDANCE_MODEL} at $${SEEDANCE_RATE_USD_S}/s and write
each take back into prompts/library/mikki/<ID>.json.
`;

function parseArgs(argv) {
  const opts = { ids: [], all: false, dryRun: false, cap: null, version: null, out: path.join(ROOT, "out", "prompt-runs") };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--ids") opts.ids.push(...String(argv[++i] || "").split(",").map((value) => value.trim()).filter(Boolean));
    else if (arg === "--all") opts.all = true;
    else if (arg === "--dry-run") opts.dryRun = true;
    else if (arg === "--cap") opts.cap = Number(argv[++i]);
    else if (arg === "--version") opts.version = Number(argv[++i]);
    else if (arg === "--out") opts.out = path.resolve(argv[++i]);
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
    const res = await fetch(`${REP_API}/models/${SEEDANCE_MODEL}/predictions`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 12) {
      waits += 1;
      await sleep(25000 * waits);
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
  while (Date.now() < deadline) {
    await sleep(4000);
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, { headers: { Authorization: `Bearer ${REP_TOKEN}` } });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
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
let spent = 0;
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

  console.log(`[${job.entry.id}] prediction`);
  const predictionId = await createPrediction({
    image: imageUrl,
    last_frame_image: lastUrl,
    prompt: job.version.full_prompt,
    duration: job.duration,
    resolution: "720p",
    aspect_ratio: "9:16",
    generate_audio: false,
  });
  const prediction = await waitPrediction(predictionId);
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
  job.entry.takes.push({
    v: job.version.v,
    run: toRepoPath(runDir),
    file: toRepoPath(outFile),
    prediction_id: predictionId,
    cost,
    verdict: null,
    defects: [],
    note: `generated ${new Date().toISOString()}; ${actual == null ? "provider did not report cost; estimate used" : "provider-reported cost"}`,
    flags: { jerks: null, ramp: null, cushion: null, return_to_anchor: null },
  });
  await writeEntryFile(job.file, job.entry);
  console.log(`[${job.entry.id}] -> ${toRepoPath(outFile)} $${cost.toFixed(4)}`);
}
console.log("");
console.log(`Done. Estimated/charged this run: $${spent.toFixed(4)}.`);
