#!/usr/bin/env node
import { appendFile, mkdir, readFile, writeFile, access } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });
fal.config({ credentials: process.env.FAL_KEY ?? "" });

const OUT = path.join(ROOT, "out", "base-pack", "b5");
const METRICS = path.join(OUT, "bookend", "work", "metrics");
const VISION = path.join(OUT, "vision");
const SHEETS = path.join(VISION, "sheets");
const COSTS = path.join(OUT, "costs.csv");
const REP_API = "https://api.replicate.com/v1";
const MODEL = "openai/gpt-4o";
const EST = 0.005;
const TOKEN = process.env.REPLICATE_API_TOKEN;

const CLIPS = [
  {
    id: "MK-G-04", type: "episode", start: "day_standing", end: "day_standing",
    action: "The dog shakes his whole body from head to tail like after a bath, ears flapping, for about one second at natural real-time pace, then stands still and looks at the viewer again. His tail stays thin and smooth.",
    frames: ["first_proc", "sample_38", "sample_95", "last_proc"],
    prop: "none", loop: true,
  },
  {
    id: "MK-G-13", type: "episode", start: "day_lying", end: "day_lying",
    action: "The lying dog hears a sound: he lifts his head a little, his long floppy ears lift slightly at the base and swing forward, staying soft and hanging down, he looks toward the door on the right, then relaxes and looks back at the viewer.",
    frames: ["first_proc", "sample_65", "sample_96", "last_proc"],
    prop: "none", loop: true,
  },
  {
    id: "MK-H-02", type: "transition", start: "day_standing", end: "day_lying",
    action: "The dog scratches at the top of the cushion with both front paws for about two seconds, turns around once in place, then lies down on his belly with his head up. The cushion itself does not move or change shape.",
    frames: ["first_proc", "sample_19", "sample_81", "last_proc"],
    prop: "none", loop: false,
  },
  {
    id: "MK-H-05", type: "episode", start: "day_standing", end: "day_standing",
    action: "The dog reaches behind the cushion, pulls out a small red rubber toy with his mouth, shakes it left and right two times, drops it back behind the cushion and looks at the viewer again. No toy is visible at the start or the end.",
    frames: ["first_proc", "sample_65", "sample_96", "last_proc"],
    prop: "red rubber toy", loop: true,
  },
  {
    id: "MK-H-06", type: "episode", start: "day_standing", end: "day_standing",
    action: "The dog picks up a small brown biscuit from behind the cushion, pushes it under the edge of the cushion with his nose, presses it down with one paw, then looks at the viewer proudly. At the end the biscuit is hidden.",
    frames: ["first_proc", "sample_65", "sample_96", "last_proc"],
    prop: "small brown biscuit", loop: true,
  },
  {
    id: "MK-S-33", type: "transition", start: "day_sleep_side", end: "day_sleeping",
    action: "The dog sleeping on his side draws his legs in, rolls onto his belly and curls up into a ball with his nose near his tail. His eyes stay closed.",
    frames: ["first_proc", "sample_61", "sample_95", "last_proc"],
    prop: "none", loop: false,
  },
  {
    id: "MK-S-34", type: "episode", start: "night_sleeping", end: "night_sleeping",
    action: "The sleeping dog shifts in his sleep: he stretches his back legs, sighs, turns his head to the other side, then curls up again exactly as at the start. His eyes stay closed.",
    frames: ["first_proc", "sample_65", "sample_96", "last_proc"],
    prop: "none", loop: true,
  },
  {
    id: "MK-S-35", type: "idle", start: "night_rest", end: "night_rest",
    action: "The dog rests lying on the cushion with his head up and his eyes half-closed, calm and sleepy in the dark room. Subtle natural motion only.",
    frames: ["first_proc", "sample_41", "sample_79", "last_proc"],
    prop: "none", loop: true,
  },
  {
    id: "MK-S-36", type: "transition", start: "night_lying", end: "night_rest",
    action: "The dog lying and looking at the viewer turns his head toward the window; his eyes become half-closed and he settles into a calm rest.",
    frames: ["first_proc", "sample_49", "sample_83", "last_proc"],
    prop: "none", loop: false,
  },
  {
    id: "MK-S-37", type: "transition", start: "night_rest", end: "night_sleeping",
    action: "The resting dog lowers his head, curls his body into a ball on the cushion and falls asleep, eyes closed.",
    frames: ["first_proc", "sample_49", "sample_83", "last_proc"],
    prop: "none", loop: false,
  },
];

async function exists(file) {
  try { await access(file); return true; } catch { return false; }
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) await writeFile(COSTS, header, "utf8");
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS, `${keys.map((key) => csvCell(row[key])).join(",")}\n`, "utf8");
}

async function sheetFor(clip) {
  const outFile = path.join(SHEETS, `${clip.id}.png`);
  if (await exists(outFile)) return outFile;
  const tileW = 360;
  const tileH = 640;
  const gap = 4;
  const composites = [];
  for (let i = 0; i < clip.frames.length; i += 1) {
    const file = path.join(METRICS, `${clip.id}_${clip.frames[i]}.png`);
    const buf = await sharp(file).resize(tileW, tileH, { fit: "fill" }).png().toBuffer();
    const left = (i % 2) * (tileW + gap);
    const top = Math.floor(i / 2) * (tileH + gap);
    composites.push({ input: buf, left, top });
  }
  await sharp({
    create: { width: tileW * 2 + gap, height: tileH * 2 + gap, channels: 3, background: { r: 0, g: 0, b: 0 } },
  }).composite(composites).png().toFile(outFile);
  return outFile;
}

function promptFor(clip) {
  const propLine = clip.prop === "none"
    ? "No toy, biscuit or other extra prop is expected in this clip."
    : `The expected prop is a ${clip.prop}.`;
  const poseLine = clip.loop
    ? "This is a loop/reaction: the last frame should return to the same basic pose as the first frame."
    : `This is a transition from ${clip.start} to ${clip.end}. The last frame should show the expected end pose (${clip.end}).`;
  return `This is a 2x2 contact sheet of four frames from one generated video clip of a brown dachshund on a blue-and-white striped cushion in a room.
Order: top-left = first frame; top-right = about 25%; bottom-left = about 75%; bottom-right = last frame.
Clip id: ${clip.id}. Type: ${clip.type}. Start pose: ${clip.start}. End pose: ${clip.end}.
Action: ${clip.action}
${propLine}
${poseLine}
${clip.start.startsWith("night") || clip.end.startsWith("night") ? "This is a night clip: the room should stay dark." : "This is a day clip: the room should stay daylight."}

Answer only with a JSON object and no markdown:
{
  "ears_erect_any_frame": false,
  "ears_note": "",
  "prop_visible_first": false,
  "prop_visible_last": false,
  "prop_visible_middle": false,
  "prop_note": "",
  "cushion_moved_or_deformed": false,
  "cushion_note": "",
  "all_visible_paws_on_cushion": true,
  "paws_note": "",
  "room_is_night": false,
  "night_note": "",
  "last_frame_matches_expected_end": true,
  "pose_note": ""
}
Ears are erect only if they point upward away from the head; soft floppy ears hanging down are NOT erect. Judge only what is visible.`;
}

async function upload(file) {
  const buf = await readFile(file);
  return fal.storage.upload(new Blob([buf], { type: "image/png" }));
}

async function repCreate(input) {
  for (let waits = 0; ; waits += 1) {
    const res = await fetch(`${REP_API}/models/${MODEL}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 8) {
      await new Promise((resolve) => setTimeout(resolve, 25000));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 500)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function repWait(id) {
  const deadline = Date.now() + 10 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 2500));
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${TOKEN}` },
    });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status || "").toLowerCase();
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${String(data.error || "")}`);
  }
  throw new Error("replicate prediction timed out");
}

function parseJson(text) {
  const match = String(text || "").match(/\{[\s\S]*\}/);
  if (!match) return null;
  try { return JSON.parse(match[0]); } catch { return null; }
}

await mkdir(SHEETS, { recursive: true });

for (const clip of CLIPS) {
  const outFile = path.join(VISION, `${clip.id}.json`);
  if (await exists(outFile)) {
    console.log(`[${clip.id}] skip ${outFile}`);
    continue;
  }
  const sheet = await sheetFor(clip);
  const url = await upload(sheet);
  const prompt = promptFor(clip);
  let entry = null;
  try {
    const id = await repCreate({ prompt, image_input: [url], temperature: 0.1, max_completion_tokens: 2048 });
    const prediction = await repWait(id);
    const output = prediction.output;
    const text = Array.isArray(output) ? output.map(String).join("") : String(output ?? "");
    const parsed = parseJson(text);
    if (!parsed) throw new Error("vision returned no JSON");
    await writeFile(outFile, JSON.stringify({ id: clip.id, raw: text, parsed }, null, 2), "utf8");
    entry = {
      timestamp: new Date().toISOString(),
      label: `GPT-4o ${clip.id}`,
      provider: "replicate",
      model: MODEL,
      estimate_usd: EST,
      actual_usd: "",
      job_id: id,
      status: "ok",
      output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
      note: "run=b5-vision; provider did not report cost; estimate used",
    };
    console.log(`[${clip.id}] ${JSON.stringify(parsed)}`);
  } catch (error) {
    entry = {
      timestamp: new Date().toISOString(),
      label: `GPT-4o ${clip.id}`,
      provider: "replicate",
      model: MODEL,
      estimate_usd: EST,
      actual_usd: "0",
      job_id: "",
      status: "failed",
      output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
      note: `run=b5-vision; ${error instanceof Error ? error.message.slice(0, 300) : String(error)}`,
    };
    console.error(`[${clip.id}] FAILED ${entry.note}`);
  }
  await appendCost(entry);
}
console.log("done");
