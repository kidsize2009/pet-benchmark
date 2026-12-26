// Shared helpers for the aquarium layered prototype (out/aquarium-proto).
// Replicate + fal calls, ledger/costs.csv with a hard $5 cap, small fs helpers.
import path from "node:path";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const ROOT = path.resolve(HERE, "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

export const FAL_KEY = process.env.FAL_KEY ?? "";
export const REP_TOKEN = process.env.REPLICATE_API_TOKEN ?? "";
if (!FAL_KEY) throw new Error("FAL_KEY is missing");
if (!REP_TOKEN) throw new Error("REPLICATE_API_TOKEN is missing");
fal.config({ credentials: FAL_KEY });

export const OUT = path.join(ROOT, "out", "aquarium-proto");
export const BUILD = path.join(ROOT, "build", "aquarium-proto");
export const INPUTS = path.join(ROOT, "inputs", "aquarium");
export const CAP_USD = 5.0;
export const COSTS_CSV = path.join(OUT, "costs.csv");
export const STATE_PATH = path.join(OUT, ".ledger.json");

export const MODELS = {
  birefnetImage: {
    slug: "men1scus/birefnet",
    version: "f74986db0355b58403ed20963af156525e2891ea3c2d499bfbfb2a28cd87c5d7",
    rateUsdS: 0.0014,
    estimateUsd: 0.01,
  },
  birefnetVideo: {
    slug: "sprited/birefnet-video",
    version: "d4fd02a2eaddddfd6fbe77570e7408b3f15ee4dcf2ded407ace7a0f9d114ae87",
    rateUsdS: 0.000975,
    estimateUsd: 0.15,
  },
  seedance: {
    slug: "bytedance/seedance-2.0",
    estimateUsd: 0.9,
  },
};

export function log(...args) {
  console.log(new Date().toISOString(), ...args);
}
export const money = (n) => Number(n.toFixed(4)).toFixed(4);
export const round6 = (n) => Number(n.toFixed(6));

export async function exists(file) {
  try { await access(file); return true; } catch { return false; }
}
export async function ensureDir(dir) { await mkdir(dir, { recursive: true }); }
export async function readJson(file) { return JSON.parse(await readFile(file, "utf8")); }
export async function writeJson(file, value) {
  await ensureDir(path.dirname(file));
  await writeFile(file, JSON.stringify(value, null, 2), "utf8");
}
export function toRepoPath(file) {
  return path.relative(ROOT, file).replace(/\\/g, "/");
}

// ------------------------------------------------------------------ ledger
export async function loadLedger() {
  if (await exists(STATE_PATH)) {
    try {
      const state = await readJson(STATE_PATH);
      return { spent: Number(state.spent ?? 0), entries: Array.isArray(state.entries) ? state.entries : [] };
    } catch { /* start fresh */ }
  }
  return { spent: 0, entries: [] };
}

export async function saveLedger(ledger) {
  await writeJson(STATE_PATH, ledger);
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export async function appendCost(row) {
  await ensureDir(OUT);
  if (!(await exists(COSTS_CSV))) {
    await writeFile(
      COSTS_CSV,
      "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n",
      "utf8",
    );
  }
  const header = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS_CSV, `${header.map((k) => csvCell(row[k])).join(",")}\n`, "utf8");
}

export async function reserveBudget(ledger, estimateUsd, label) {
  if (ledger.spent + estimateUsd > CAP_USD + 1e-9) {
    throw new Error(`Budget cap: ${label} estimate $${money(estimateUsd)} would exceed $${money(CAP_USD)} (spent $${money(ledger.spent)})`);
  }
}

export function recordSpend(ledger, entry, actualUsd) {
  const actual = actualUsd == null ? null : round6(actualUsd);
  const charged = actual ?? entry.estimateUsd;
  entry.actualUsd = actual;
  entry.chargedUsd = charged;
  ledger.spent = round6(ledger.spent + charged);
  ledger.entries.push(entry);
  return ledger;
}

// ------------------------------------------------------------------ Replicate
const REP_API = "https://api.replicate.com/v1";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function repHeaders() {
  return { Authorization: `Bearer ${REP_TOKEN}`, "Content-Type": "application/json" };
}

async function repCreateVersion(version, input) {
  for (let waits = 0; ;) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30000);
    let res;
    try {
      res = await fetch(`${REP_API}/predictions`, {
        method: "POST",
        headers: repHeaders(),
        body: JSON.stringify({ version, input }),
        signal: ctrl.signal,
      });
    } catch (error) {
      // Do not auto-resubmit: a POST that dropped mid-flight may still have
      // created (and billed) a prediction. Surface it for an explicit decision.
      throw new Error(`replicate create network error (not retried to avoid double billing): ${error.message}`);
    } finally {
      clearTimeout(timer);
    }
    if (res.status === 429 && waits < 8) {
      waits++;
      log(`  replicate create 429 (wait ${waits}/8)`);
      await sleep(25000);
      continue;
    }
    const body = await res.text().catch(() => "");
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${body.slice(0, 400)}`);
    const data = JSON.parse(body);
    if (!data.id) throw new Error("replicate create returned no id");
    return data;
  }
}

async function repCreateModel(slug, input) {
  for (let waits = 0; ;) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30000);
    let res;
    try {
      res = await fetch(`${REP_API}/models/${slug}/predictions`, {
        method: "POST",
        headers: repHeaders(),
        body: JSON.stringify({ input }),
        signal: ctrl.signal,
      });
    } catch (error) {
      throw new Error(`replicate create network error (not retried to avoid double billing): ${error.message}`);
    } finally {
      clearTimeout(timer);
    }
    if (res.status === 429 && waits < 8) {
      waits++;
      log(`  replicate create 429 (wait ${waits}/8)`);
      await sleep(25000);
      continue;
    }
    const body = await res.text().catch(() => "");
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${body.slice(0, 400)}`);
    const data = JSON.parse(body);
    if (!data.id) throw new Error("replicate create returned no id");
    return data;
  }
}

export async function repPoll(id) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30000);
  try {
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${REP_TOKEN}` },
      signal: ctrl.signal,
    });
    if (res.status === 429 || res.status >= 500) throw new Error(`replicate poll HTTP ${res.status}`);
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      const e = new Error(`replicate poll ${res.status}: ${body.slice(0, 200)}`);
      e.httpStatus = res.status;
      throw e;
    }
    return res.json();
  } finally {
    clearTimeout(timer);
  }
}

export async function repWait(id, timeoutMs = 30 * 60 * 1000) {
  const deadline = Date.now() + timeoutMs;
  let transient = 0;
  while (Date.now() < deadline) {
    await sleep(4000);
    let p;
    try {
      p = await repPoll(id);
      transient = 0;
    } catch (error) {
      if (error.httpStatus && error.httpStatus !== 429 && error.httpStatus < 500) throw error;
      transient++;
      log(`poll network error for ${id} (${transient}): ${error.message}; keeping same prediction`);
      await sleep(Math.min(20000, 3000 * transient));
      continue;
    }
    const st = String(p.status ?? "").toLowerCase();
    if (st === "succeeded") return p;
    if (st === "failed" || st === "canceled") {
      const err = String(p.error ?? st);
      const e = new Error(`replicate prediction ${st}: ${err}`);
      e.prediction = p;
      throw e;
    }
  }
  throw new Error("replicate prediction timed out");
}

export function repOutputUrl(pred) {
  const out = pred.output;
  if (typeof out === "string" && out) return out;
  if (Array.isArray(out)) {
    const v = out.find((x) => typeof x === "string");
    if (v) return v;
  }
  throw new Error("replicate returned no output URL");
}

export function repCost(pred) {
  const metrics = pred.metrics || {};
  for (const value of [pred.cost, pred.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

export async function uploadToFal(file, mime) {
  const buf = await readFile(file);
  let lastError = null;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      return await fal.storage.upload(new Blob([buf], { type: mime }));
    } catch (error) {
      lastError = error;
      log(`fal upload attempt ${attempt} failed: ${error.message}`);
      await sleep(3000 * attempt);
    }
  }
  throw lastError;
}

export async function download(url, dest) {
  let lastError = null;
  for (let attempt = 1; attempt <= 10; attempt++) {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 180000);
      let res;
      try {
        res = await fetch(url, { signal: ctrl.signal });
        if (!res.ok) throw new Error(`download ${url} failed ${res.status}`);
        const buf = Buffer.from(await res.arrayBuffer());
        await ensureDir(path.dirname(dest));
        await writeFile(dest, buf);
        return;
      } finally {
        clearTimeout(timer);
      }
    } catch (error) {
      lastError = error;
      log(`download attempt ${attempt} failed: ${error.message}`);
      await sleep(Math.min(15000, 2000 * attempt));
    }
  }
  throw lastError;
}

// Runs one Replicate call end-to-end with ledger reservation + cost logging.
// Returns { outFile, predictionId, costUsd, chargedUsd, prediction }.
export async function paidReplicate({
  kind, // "version" | "model"
  slug, version, rateUsdS, estimateUsd,
  input, label, note = "", outFile, timeoutMs = 30 * 60 * 1000,
  throwOnError = true,
}) {
  const ledger = await loadLedger();
  await reserveBudget(ledger, estimateUsd, label);
  const echo = kind === "version"
    ? `${slug}@${String(version).slice(0, 12)}`
    : `${slug}`;
  log(`PAID ${label}: ${echo} estimate=$${money(estimateUsd)} (spent=$${money(ledger.spent)} / cap $${money(CAP_USD)})`);
  let predictionId = "";
  let prediction = null;
  try {
    const created = kind === "version"
      ? await repCreateVersion(version, input)
      : await repCreateModel(slug, input);
    predictionId = created.id;
    prediction = await repWait(predictionId, timeoutMs);
    let actual = repCost(prediction);
    if (actual == null && rateUsdS != null) {
      const pt = Number(prediction.metrics?.predict_time ?? 0);
      if (pt > 0) actual = round6(pt * rateUsdS);
    }
    const url = repOutputUrl(prediction);
    await download(url, outFile);
    const entry = {
      timestamp: new Date().toISOString(),
      label, model: echo, estimateUsd, jobId: predictionId,
      status: "ok", output: toRepoPath(outFile), note,
    };
    recordSpend(ledger, entry, actual);
    await saveLedger(ledger);
    await appendCost({
      timestamp: entry.timestamp, label, provider: "replicate", model: echo,
      estimate_usd: estimateUsd, actual_usd: actual ?? "",
      job_id: predictionId, status: "ok", output: entry.output,
      note: `${note}${note ? "; " : ""}${actual == null ? "provider did not report cost; estimate used" : "provider-reported cost"}`,
    });
    log(`DONE ${label}: id=${predictionId} actual=$${actual == null ? "n/a" : money(actual)} charged=$${money(entry.chargedUsd)} spent=$${money(ledger.spent)} -> ${entry.output}`);
    return { outFile, predictionId, costUsd: entry.chargedUsd, actualUsd: actual, prediction };
  } catch (error) {
    const actual = prediction ? repCost(prediction) : null;
    const charged = actual ?? (predictionId ? estimateUsd : 0);
    const message = String(error?.message ?? error).slice(0, 600);
    const entry = {
      timestamp: new Date().toISOString(),
      label, model: echo, estimateUsd, jobId: predictionId,
      status: "failed", output: "", note, error: message,
    };
    if (charged > 0) recordSpend(ledger, entry, actual);
    else ledger.entries.push(entry);
    await saveLedger(ledger);
    await appendCost({
      timestamp: entry.timestamp, label, provider: "replicate", model: echo,
      estimate_usd: estimateUsd, actual_usd: actual ?? "",
      job_id: predictionId, status: "failed", output: "", note: `${note}${note ? "; " : ""}${message}`.slice(0, 900),
    });
    log(`FAILED ${label}: id=${predictionId || "-"} error=${message}`);
    if (!throwOnError) return { outFile: null, predictionId, costUsd: charged, actualUsd: actual, prediction, error: message };
    error.predictionId = predictionId;
    error.prediction = prediction;
    throw error;
  }
}
