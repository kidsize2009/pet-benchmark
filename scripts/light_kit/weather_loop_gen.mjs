#!/usr/bin/env node
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { createHash } from "node:crypto";
import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

const args = process.argv.slice(2);
const arg = (name, def = null) => {
  const eq = args.find((a) => a.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] && !args[i + 1].startsWith("--") ? args[i + 1] : def;
};
const WEATHER = arg("weather", "rain");
const VARIANT = arg("variant", "B");
const CAP = Number(arg("cap", "1.00"));
const TIMEOUT_MIN = Number(arg("timeout-min", "15"));
const MODEL = "bytedance/seedance-2.0";
const API = "https://api.replicate.com/v1";
const DURATION = 5;
const RATE_PER_SECOND = 0.18;
const ESTIMATE = Number((DURATION * RATE_PER_SECOND).toFixed(4));

const PROMPTS = {
  rain: "Static tripod shot. Outside the arched window, steady rain keeps falling evenly from the first frame to the last, always at the same speed, strength and angle as in the image. The grey clouds drift very slowly and the wet grass moves slightly in the wind. The rain is only outside, behind the glass. The room, the window frame, the armchair, the plaid, the striped cushion, the rug and the door remain completely frozen, rigid and locked in position. The light in the room does not change. No lightning, no people, no animals, nothing new appears. The video starts in exactly the first image and ends in exactly the last image.",
  snow: "Static tripod shot. Outside the arched window, soft snow keeps falling calmly and evenly from the first frame to the last, always at the same slow speed and density, with snowflakes of different sizes drifting gently down in front of the sky and in front of the snowy hills. The snowy hills stay still and keep their shape. The snow is only outside, behind the glass. The room, the window frame, the armchair, the plaid, the striped cushion, the rug and the door remain completely frozen, rigid and locked in position. The light in the room does not change. No wind gusts, no people, no animals, nothing new appears. The video starts in exactly the first image and ends in exactly the last image.",
};

const FRAME = path.join(ROOT, "out", "light_kit", "weather_rooms", `${WEATHER}_${VARIANT}_composite.png`);
const OUT = path.join(ROOT, "out", "light_kit", "weather_loops");
const RAW_DIR = path.join(OUT, "raw");
const RAW = path.join(RAW_DIR, `${WEATHER}.mp4`);
const PRED_JSON = path.join(RAW_DIR, `${WEATHER}.prediction.json`);
const COSTS = path.join(OUT, "costs.csv");
const GEN_JSON = path.join(OUT, `generation_${WEATHER}.json`);
const PROMPT_TXT = path.join(OUT, `prompt_${WEATHER}.txt`);
const BUILD = path.join(ROOT, "build", "light_kit", "weather_loops");
const STATE = path.join(BUILD, `gen_state_${WEATHER}.json`);
const PROMPT = PROMPTS[WEATHER] || null;

function statePathFor(weather) { return path.join(BUILD, `gen_state_${weather}.json`); }
function canResume(state, weather) {
  return Boolean(
    state && state.weather === weather && state.status === "submitted" &&
    typeof state.prediction_id === "string" && state.prediction_id &&
    Number.isInteger(state.row_index)
  );
}

const HEADER = "timestamp,label,provider,model,estimate_usd,actual_usd,prediction_id,status,output,note";
const now = () => new Date().toISOString();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function csvCell(v) { const s = String(v ?? ""); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') q = false;
      else cell += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell.replace(/\r$/, "")); rows.push(row); }
  return rows;
}
async function readCosts() {
  if (!existsSync(COSTS)) return [];
  const rows = parseCsv(await readFile(COSTS, "utf8"));
  return rows.slice(1);
}
async function writeCosts(rows) {
  const lines = [HEADER, ...rows.map((r) => r.map(csvCell).join(","))];
  await writeFile(COSTS, lines.join("\n") + "\n", "utf8");
}
function committed(rows) {
  return rows.reduce((s, r) => s + (Number(r[5]) || Number(r[4]) || 0), 0);
}
async function readState(weather = WEATHER) {
  try { return JSON.parse(await readFile(statePathFor(weather), "utf8")); } catch { return {}; }
}
async function writeState(weather, obj) {
  await mkdir(BUILD, { recursive: true });
  await writeFile(statePathFor(weather), JSON.stringify(obj, null, 2) + "\n", "utf8");
}
function outputUrl(pred) {
  const out = pred?.output;
  if (typeof out === "string" && out) return out;
  if (Array.isArray(out)) return out.find((x) => typeof x === "string") || null;
  return null;
}
async function createPrediction(input) {
  for (let waits = 0; ; waits++) {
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
    return data;
  }
}
async function pollPrediction(id) {
  const res = await fetch(`${API}/predictions/${encodeURIComponent(id)}`, {
    headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
  });
  if (!res.ok) return { id, status: `http_${res.status}` };
  return res.json();
}
async function cancelPrediction(id) {
  const res = await fetch(`${API}/predictions/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
    headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
  });
  return { ok: res.ok, status: res.status, text: (await res.text()).slice(0, 300) };
}

async function main() {
  if (!PROMPT) throw new Error(`unknown weather "${WEATHER}" (known: ${Object.keys(PROMPTS).join(", ")})`);
  loadEnv({ path: path.join(ROOT, ".env") });
  if (!process.env.REPLICATE_API_TOKEN) throw new Error("REPLICATE_API_TOKEN missing (loaded via .env, never printed)");
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing (needed only for image hosting, never printed)");
  await mkdir(RAW_DIR, { recursive: true });
  await mkdir(BUILD, { recursive: true });

  if (existsSync(RAW) && existsSync(PRED_JSON)) {
    const rows = await readCosts();
    const row = rows.find((r) => r[1] === `${WEATHER} loop` && r[7] === "ok" && r[8] === path.relative(ROOT, RAW).replace(/\\/g, "/"));
    if (row) {
      console.log(`[loop_gen] raw already exists, skip: ${path.relative(ROOT, RAW)}`);
      return;
    }
  }

  let rows = await readCosts();
  const spent = committed(rows);
  const state = await readState();
  const resumable = canResume(state, WEATHER) && Boolean(rows[state.row_index]);
  let predictionId = resumable ? state.prediction_id : null;
  let rowIdx = resumable ? state.row_index : null;
  let frameSha = state.frame_sha256 || null;
  if (!resumable) {
    if (spent + ESTIMATE > CAP + 1e-9) throw new Error(`HARD CAP: committed $${spent.toFixed(4)} + $${ESTIMATE} > $${CAP}`);
    const frameBuf = await readFile(FRAME);
    frameSha = createHash("sha256").update(frameBuf).digest("hex");
    fal.config({ credentials: process.env.FAL_KEY });
    const imageUrl = await fal.storage.upload(new Blob([frameBuf], { type: "image/png" }));
    const input = {
      image: imageUrl,
      last_frame_image: imageUrl,
      prompt: PROMPT,
      duration: DURATION,
      resolution: "720p",
      aspect_ratio: "9:16",
      generate_audio: false,
    };
    rows.push([now(), `${WEATHER} loop`, "replicate", MODEL, String(ESTIMATE), "", "", "planned", "", `run=weather_loop; take=1; single take; duration=${DURATION}s; rate=${RATE_PER_SECOND}/s; frame=${path.relative(ROOT, FRAME).replace(/\\/g, "/")}; frame_sha256=${frameSha}; prompt exact; provider did not report cost; estimate used`]);
    rowIdx = rows.length - 1;
    await writeCosts(rows);
    await writeFile(PROMPT_TXT, PROMPT + "\n", "utf8");
    await writeFile(GEN_JSON, JSON.stringify({
      weather: WEATHER, variant: VARIANT, model: MODEL, provider: "replicate", take: 1,
      frame: path.relative(ROOT, FRAME).replace(/\\/g, "/"), frame_sha256: frameSha,
      prompt: PROMPT, duration_s: DURATION, resolution: "720p", aspect_ratio: "9:16",
      generate_audio: false, estimate_usd: ESTIMATE, cap_usd: CAP, timeout_min: TIMEOUT_MIN,
    }, null, 2) + "\n", "utf8");
    let created;
    try {
      created = await createPrediction(input);
    } catch (err) {
      const msg = String(err?.message || err).slice(0, 400);
      rows[rowIdx][5] = "0";
      rows[rowIdx][7] = "rejected";
      rows[rowIdx][9] += `; provider rejection: ${msg}`;
      await writeCosts(rows);
      await writeState(WEATHER, { weather: WEATHER, frame_sha256: frameSha, status: "rejected", error: msg, row_index: rowIdx });
      throw new Error(`provider rejection, stopping (no retry): ${msg}`);
    }
    predictionId = created.id;
    rows[rowIdx][6] = predictionId;
    rows[rowIdx][7] = "submitted";
    await writeCosts(rows);
    await writeState(WEATHER, { weather: WEATHER, frame_sha256: frameSha, status: "submitted", prediction_id: predictionId, row_index: rowIdx, submitted_at: now() });
    console.log(`[loop_gen] submitted ${predictionId}`);
  } else {
    console.log(`[loop_gen] resuming ${predictionId} (no resubmit)`);
  }

  const stepMs = 5000;
  const maxPolls = Math.ceil((TIMEOUT_MIN * 60 * 1000) / stepMs);
  let pred = null;
  for (let polls = 0; polls < maxPolls; polls++) {
    pred = await pollPrediction(predictionId);
    const st = String(pred.status || "").toLowerCase();
    if (st === "succeeded" || st === "failed" || st === "canceled") break;
    if (polls + 1 < maxPolls) await sleep(stepMs);
  }
  const status = String(pred?.status || "").toLowerCase();
  if (status === "succeeded") {
    const url = outputUrl(pred);
    if (!url) throw new Error("replicate succeeded without output URL");
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`download ${resp.status}`);
    const buf = Buffer.from(await resp.arrayBuffer());
    await writeFile(RAW, buf);
    await writeFile(PRED_JSON, JSON.stringify(pred, null, 2) + "\n", "utf8");
    const rel = path.relative(ROOT, RAW).replace(/\\/g, "/");
    rows[rowIdx][5] = "";
    rows[rowIdx][6] = predictionId;
    rows[rowIdx][7] = "ok";
    rows[rowIdx][8] = rel;
    rows[rowIdx][9] += `; downloaded ${buf.length} bytes; sha256=${createHash("sha256").update(buf).digest("hex")}`;
    await writeCosts(rows);
    await writeState(WEATHER, { weather: WEATHER, frame_sha256: frameSha, status: "ok", prediction_id: predictionId, row_index: rowIdx, output: rel, downloaded_at: now() });
    console.log(`[loop_gen] ok ${rel} (${buf.length} bytes), committed=$${committed(rows).toFixed(4)}`);
    return;
  }
  if (status === "failed" || status === "canceled") {
    const msg = String(pred?.error || status).slice(0, 400);
    rows[rowIdx][5] = rows[rowIdx][5] || "0";
    rows[rowIdx][7] = "rejected";
    rows[rowIdx][9] += `; provider rejection: ${msg}`;
    await writeCosts(rows);
    await writeState(WEATHER, { weather: WEATHER, frame_sha256: frameSha, status: "rejected", prediction_id: predictionId, row_index: rowIdx, error: msg });
    throw new Error(`provider rejected (${status}), stopping (no retry): ${msg}`);
  }
  rows[rowIdx][5] = rows[rowIdx][5] || "0";
  rows[rowIdx][7] = "timeout";
  rows[rowIdx][9] += `; no output after ${TIMEOUT_MIN} min; cancel attempted once; stopping`;
  await writeCosts(rows);
  let c;
  try { c = await cancelPrediction(predictionId); } catch (e) { c = { ok: false, status: 0, text: String(e?.message || e).slice(0, 300) }; }
  await writeState(WEATHER, { weather: WEATHER, frame_sha256: frameSha, status: "timeout", prediction_id: predictionId, row_index: rowIdx, canceled_at: now(), cancel_result: c });
  throw new Error(`timeout after ${TIMEOUT_MIN} min; cancel attempted once (${c.status} ${c.ok ? "ok" : "failed"}); stopping`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) main().catch((e) => { console.error("[loop_gen]", String(e?.message || e)); process.exit(1); });

export { PROMPTS, statePathFor, canResume };
