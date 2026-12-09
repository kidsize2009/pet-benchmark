#!/usr/bin/env node
// Rule 24 batch-7 retakes: generate the three round trips from the b1
// day_standing canon (first and last frame both show Mikki), 15 s, 720p 9:16,
// no audio. The empty middle is cut later. One take each; provider rejection
// retries once only if the hard budget still allows it.
import { spawn } from "node:child_process";
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });
fal.config({ credentials: process.env.FAL_KEY ?? "" });

const OUT = path.join(ROOT, "out", "base-pack", "b7", "retakes");
const RAW = path.join(OUT, "raw");
const COSTS = path.join(OUT, "costs.csv");
const START = "out/base-pack/b1/bookend/canon/day_standing.png";
const MODEL = "bytedance/seedance-2.0";
const RATE = 0.3024;
const CAP = 18.0;
const DURATION = 15;
const REP_API = "https://api.replicate.com/v1";
const RUN_TAG = "b7-retakes";
const EST = Number((DURATION * RATE).toFixed(4));

const ROOM =
  "The floor, rug, armchair, plaid blanket, wooden door, hanging leash, two bowls and blue-and-white striped cushion stay completely still and locked in place. Nothing new appears in the room: no people, no hands, no extra objects, and no changes to the furniture, door, leash, bowls or cushion.";
const DOG =
  "Keep the dog exactly the same dog as in the first image: a small long-bodied black-and-tan dachshund with a black spiked collar and a plain blank round silver tag. The tag stays completely blank, with no text, letters, numbers or logo. His long floppy ears stay soft and hang down, and his ears never stand upright. His tail stays thin and smooth and never looks fluffy. He wears no clothing, harness or other accessory.";
const EDGES =
  "Only the dog moves. He leaves the room only past the right edge of the frame and comes back in only past the right edge. While he is outside the frame the room is completely empty with no dog and no other animal. He starts from the exact pose of the first image, standing on the blue-and-white striped cushion, and ends in exactly the same pose on the cushion.";

const TRIPS = [
  {
    id: "MK-R-06",
    action:
      "The action starts immediately, in the first second. Mikki hops off the cushion and runs out past the right edge. The room stays empty for about two seconds. Then only his head and front paws peek in from the right edge at floor level, he looks around the room and at the viewer, and ducks back out. The room stays empty for about one second. Then he trots back in and stands on the cushion in exactly the first image pose.",
  },
  {
    id: "MK-R-09",
    action:
      "The action starts immediately, in the first second. Mikki hops off the cushion and runs out past the right edge. The room stays empty for about two seconds. Then he runs back in, does one fast happy lap around the blue-and-white striped rug with his thin smooth tail streaming behind him, and runs out past the right edge again. The room stays empty for about one second. Then he trots back in and stands on the cushion as in the first image.",
  },
  {
    id: "MK-R-10",
    action:
      "The action starts immediately, in the first second. Mikki hops off the cushion and runs out past the right edge. The room stays empty for about two seconds. Then he trots in with a soft beige house slipper clearly held in his mouth, drops it on the blue-and-white striped rug, sniffs it, picks it up again and trots out past the right edge with it. The slipper enters visibly with him in his mouth and leaves with him; it never appears from nowhere. The room stays empty for about one second. Then he trots back in without the slipper and stands on the cushion as in the first image.",
  },
];

let spent = 0;
const now = () => new Date().toISOString();
const money = (value) => Number(value.toFixed(4)).toFixed(4);

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell || row.length) {
    row.push(cell.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows;
}

async function loadSpent() {
  if (!(await exists(COSTS))) return 0;
  const rows = parseCsv(await readFile(COSTS, "utf8"));
  if (rows.length <= 1) return 0;
  let total = 0;
  for (const cells of rows.slice(1)) {
    if (!cells[1]) continue;
    const actual = Number(cells[5]);
    const estimate = Number(cells[4]);
    total += Number.isFinite(actual) && actual > 0 ? actual : (Number.isFinite(estimate) ? estimate : 0);
  }
  return total;
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) {
    await mkdir(path.dirname(COSTS), { recursive: true });
    await writeFile(COSTS, header, "utf8");
  }
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS, `${keys.map((key) => csvCell(row[key])).join(",")}\n`, "utf8");
}

function before(label, estimate) {
  const projected = spent + estimate;
  console.log(`[budget] ${label}: +$${money(estimate)} -> $${money(projected)} / cap $${money(CAP)}`);
  if (projected > CAP + 1e-9) throw new Error(`HARD CAP: ${label} would project $${money(projected)} > $${money(CAP)}`);
}

function settle(estimate, actual) {
  spent = Number((spent - estimate + (actual ?? estimate)).toFixed(6));
}

function settleAttempt(estimate, actual) {
  spent = Number((spent + (actual ?? estimate)).toFixed(6));
}

function predictionCost(prediction) {
  const metrics = prediction?.metrics ?? {};
  for (const value of [prediction?.cost, prediction?.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

function outputUrl(prediction) {
  const output = prediction?.output;
  if (typeof output === "string" && output) return output;
  if (Array.isArray(output)) {
    const value = output.find((item) => typeof item === "string");
    if (value) return value;
  }
  throw new Error("replicate returned no output URL");
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function createPrediction(input) {
  for (let waits = 0; ; waits += 1) {
    const res = await fetch(`${REP_API}/models/${MODEL}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 10) {
      await sleep(20000 * (waits + 1));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 500)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function waitPrediction(id) {
  const deadline = Date.now() + 45 * 60 * 1000;
  while (Date.now() < deadline) {
    await sleep(5000);
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` },
    });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status || "").toLowerCase();
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${String(data.error || "")}`);
  }
  throw new Error("replicate prediction timed out");
}

async function probeFrames(file) {
  const ffprobe = (await import("node:module")).createRequire(import.meta.url)("ffprobe-static").path;
  return new Promise((resolve, reject) => {
    const child = spawn(ffprobe, ["-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", file], { windowsHide: true });
    let out = "";
    let err = "";
    child.stdout.on("data", (chunk) => (out += chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`ffprobe ${file}: ${err.slice(-500)}`));
        return;
      }
      const stream = JSON.parse(out).streams?.[0] ?? {};
      resolve({
        width: Number(stream.width),
        height: Number(stream.height),
        fps: String(stream.r_frame_rate || "24/1"),
        frames: Number(stream.nb_read_frames ?? 0),
      });
    });
  });
}

async function generateOne(trip, imageUrl, attempt) {
  const prompt = `${trip.action} ${DOG} ${ROOM} ${EDGES}`;
  await before(`${trip.id} attempt ${attempt}`, EST);
  let predictionId = null;
  let prediction = null;
  try {
    predictionId = await createPrediction({
      image: imageUrl,
      last_frame_image: imageUrl,
      prompt,
      duration: DURATION,
      resolution: "720p",
      aspect_ratio: "9:16",
      generate_audio: false,
    });
    console.log(`[${trip.id}] submitted ${predictionId}`);
    prediction = await waitPrediction(predictionId);
    const file = path.join(RAW, `${trip.id}.mp4`);
    await mkdir(RAW, { recursive: true });
    const download = await fetch(outputUrl(prediction));
    if (!download.ok) throw new Error(`download ${download.status}`);
    await writeFile(file, Buffer.from(await download.arrayBuffer()));
    await writeFile(path.join(RAW, `${trip.id}.prediction.json`), `${JSON.stringify(prediction, null, 2)}\n`, "utf8");
    await writeFile(path.join(RAW, `${trip.id}.prompt.json`), `${JSON.stringify({
      id: trip.id,
      start: START,
      end: START,
      duration: DURATION,
      prompt,
      action: trip.action,
      edge_rules: EDGES,
      character: DOG,
      room: ROOM,
      prediction_id: predictionId,
      file: path.relative(ROOT, file).replaceAll("\\", "/"),
      generated_at: now(),
    }, null, 2)}\n`, "utf8");
    const actual = predictionCost(prediction);
    settleAttempt(EST, actual);
    await appendCost({
      timestamp: now(),
      label: `Seedance ${trip.id} round trip`,
      provider: "replicate",
      model: MODEL,
      estimate_usd: EST,
      actual_usd: actual ?? "",
      job_id: predictionId,
      status: "ok",
      output: path.relative(ROOT, file).replaceAll("\\", "/"),
      note: `run=${RUN_TAG}; attempt=${attempt}; duration=${DURATION}s; anchors=day_standing/day_standing; ${actual == null ? "provider did not report cost; estimate used" : "provider-reported cost"}`,
    });
    const info = await probeFrames(file);
    console.log(`[${trip.id}] -> ${path.relative(ROOT, file)} ${info.frames} frames ${info.width}x${info.height}`);
    return { trip, file, predictionId, actual, info, prompt };
  } catch (error) {
    const actual = predictionCost(prediction);
    settleAttempt(EST, actual);
    await appendCost({
      timestamp: now(),
      label: `Seedance ${trip.id} round trip`,
      provider: "replicate",
      model: MODEL,
      estimate_usd: EST,
      actual_usd: actual ?? "",
      job_id: predictionId || "",
      status: attempt >= 2 ? "rejected" : "retry",
      output: "",
      note: `run=${RUN_TAG}; attempt=${attempt}; duration=${DURATION}s; ${String(error.message || error).slice(0, 400)}`,
    });
    console.log(`[${trip.id}] attempt ${attempt} failed: ${error.message}`);
    if (attempt >= 2) throw error;
    if (spent + EST > CAP) {
      throw new Error(`${trip.id}: provider rejection, but a retry would exceed the $${CAP} cap`);
    }
    console.log(`[${trip.id}] retrying once`);
    await sleep(5000);
    return generateOne(trip, imageUrl, attempt + 1);
  }
}

async function main() {
  const dryRun = process.argv.includes("--dry-run");
  await mkdir(RAW, { recursive: true });
  spent = await loadSpent();
  console.log(`Existing retake spend $${money(spent)} / cap $${money(CAP)}; ${TRIPS.length} trips at $${money(EST)} each`);

  const startPath = path.resolve(ROOT, START);
  if (!(await exists(startPath))) throw new Error(`missing start canon ${START}`);
  for (const trip of TRIPS) {
    const prompt = `${trip.action} ${DOG} ${ROOM} ${EDGES}`;
    console.log("");
    console.log(`[${trip.id}] ${DURATION}s 720p 9:16 no audio; ${START} -> ${START}; est $${money(EST)}`);
    console.log(prompt);
    if (dryRun) continue;
    if (await exists(path.join(RAW, `${trip.id}.mp4`))) {
      console.log(`[${trip.id}] raw take already exists; skip`);
    }
  }

  const pending = dryRun ? [] : [];
  for (const trip of TRIPS) {
    if (!(await exists(path.join(RAW, `${trip.id}.mp4`)))) pending.push(trip);
  }
  if (dryRun) {
    const missing = [];
    for (const trip of TRIPS) {
      if (!(await exists(path.join(RAW, `${trip.id}.mp4`)))) missing.push(trip);
    }
    console.log("");
    console.log(`Dry run: ${missing.length} pending, estimated $${money(EST * missing.length)}. No network, no spend.`);
    return;
  }
  if (pending.length === 0) {
    console.log("All three raw takes exist; nothing to generate.");
    return;
  }
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing");
  if (!process.env.REPLICATE_API_TOKEN) throw new Error("REPLICATE_API_TOKEN missing");

  const startBuffer = await readFile(startPath);
  const imageUrl = await fal.storage.upload(new Blob([startBuffer], { type: "image/png" }));
  console.log(`Uploaded ${START}`);

  const results = await Promise.all(pending.map((trip) => generateOne(trip, imageUrl, 1)));
  console.log("");
  for (const result of results) {
    console.log(`${result.trip.id}: ${path.relative(ROOT, result.file)} ${result.info.frames} frames $${money(result.actual ?? EST)}`);
  }
  const finalSpent = await loadSpent();
  console.log(`Total retake spend $${money(finalSpent)} / cap $${money(CAP)}`);
}

await main();
