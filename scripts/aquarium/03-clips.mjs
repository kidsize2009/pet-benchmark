// Stage 3: Seedance 2.0 (Replicate bytedance/seedance-2.0), 720p, 5 s, no audio,
// first frame = last frame (same image), one clip per character.
// E005 (content filter) -> stop on that character, record it, do NOT retry / bypass.
import path from "node:path";
import {
  MODELS, OUT, exists, ensureDir, log, paidReplicate, readJson, writeJson, toRepoPath, uploadToFal,
} from "./common.mjs";

const BASE_DIR = path.join(OUT, "base");
const CLIPS_DIR = path.join(OUT, "clips");
const META_FILE = path.join(OUT, "meta", "clips.json");
await ensureDir(CLIPS_DIR);

const SUFFIX = " Static camera. The whole character stays fully inside the frame, same size and same position in the frame. The flat uniform chroma background stays exactly the same color. No shadow, no bubbles, no particles, no extra objects, no text.";

const JOBS = [
  {
    key: "fish",
    base: { file: "fish_00B140.png", bg: "#00B140" },
    prompt: "The fish swims in place without moving from its spot: its tail and fins sway and undulate gently while the body stays centered." + SUFFIX,
  },
  {
    key: "turtle",
    base: { file: "turtle_0047FF.png", bg: "#0047FF" },
    prompt: "The turtle slowly paddles its flippers in place without moving from its spot, the head bobs gently, the body stays centered." + SUFFIX,
  },
  {
    key: "axolotl",
    base: { file: "axolotl_00B140.png", bg: "#00B140" },
    prompt: "The axolotl sits still in place, its external gills wriggle gently, its tail sways slightly, and it blinks." + SUFFIX,
  },
];

let meta = await exists(META_FILE) ? await readJson(META_FILE) : { model: MODELS.seedance.slug, clips: {} };

function isE005(text) {
  return /(^|[^0-9a-z])e005([^0-9a-z]|$)/i.test(String(text || ""));
}

for (const job of JOBS) {
  const prev = meta.clips[job.key];
  const outFile = path.join(CLIPS_DIR, `${job.key}.mp4`);
  if (prev && (prev.status === "ok" || prev.status === "blocked_e005") && (prev.status === "blocked_e005" || await exists(outFile))) {
    log(`SKIP ${job.key}: status=${prev.status}`);
    if (prev.status === "blocked_e005") break; // stop the queue at the blocked character
    continue;
  }
  const baseFile = path.join(BASE_DIR, job.base.file);
  if (!(await exists(baseFile))) throw new Error(`missing base frame ${baseFile}`);
  let imageUrl = null;
  for (let up = 1; up <= 4 && !imageUrl; up++) {
    try {
      imageUrl = await uploadToFal(baseFile, "image/png");
    } catch (error) {
      log(`UPLOAD ${job.base.file} attempt ${up} failed: ${error.message}`);
    }
  }
  if (!imageUrl) {
    log(`STOP ${job.key}: fal upload failed after retries; no prediction created`);
    break;
  }
  log(`UPLOAD ${job.base.file} -> ${imageUrl}`);

  const input = {
    image: imageUrl,
    last_frame_image: imageUrl,
    prompt: job.prompt,
    duration: 5,
    resolution: "720p",
    aspect_ratio: "9:16",
    generate_audio: false,
  };
  const rec = {
    key: job.key,
    baseFile: toRepoPath(baseFile),
    background: job.base.bg,
    imageUrl,
    lastFrameUrl: imageUrl,
    prompt: job.prompt,
    input: { duration: 5, resolution: "720p", aspect_ratio: "9:16", generate_audio: false },
    status: "pending",
    attempts: [],
  };
  meta.clips[job.key] = rec;
  await writeJson(META_FILE, meta);

  let result = null;
  for (let attempt = 1; attempt <= 2; attempt++) {
    result = await paidReplicate({
      kind: "model",
      slug: MODELS.seedance.slug,
      estimateUsd: MODELS.seedance.estimateUsd,
      input,
      label: `Seedance ${job.key}`,
      note: `run=aquarium-proto; first=last=same image; attempt=${attempt}`,
      outFile,
      timeoutMs: 20 * 60 * 1000,
      throwOnError: false,
    });
    const error = result.error || "";
    rec.attempts.push({
      attempt,
      predictionId: result.predictionId || "",
      actualUsd: result.actualUsd,
      chargedUsd: result.costUsd,
      status: result.error ? "failed" : "ok",
      error: error || null,
    });
    if (!result.error) {
      rec.status = "ok";
      rec.predictionId = result.predictionId;
      rec.costUsd = result.costUsd;
      rec.actualUsd = result.actualUsd;
      rec.file = toRepoPath(outFile);
      break;
    }
    if (isE005(error)) {
      rec.status = "blocked_e005";
      rec.predictionId = result.predictionId;
      rec.costUsd = result.costUsd;
      rec.actualUsd = result.actualUsd;
      rec.error = error;
      log(`E005 on ${job.key}: stopping this character, no retry, no filter bypass`);
      break;
    }
    rec.error = error;
    if (/not retried to avoid double billing/.test(error)) {
      rec.status = "unknown_create";
      log(`NOT RETRYING ${job.key}: create network error; check Replicate before resubmitting`);
      break;
    }
    if (attempt === 1) log(`RETRY ${job.key} once after: ${error}`);
  }
  if (rec.status === "pending") rec.status = "failed";
  await writeJson(META_FILE, meta);
  if (rec.status === "blocked_e005") {
    log(`STOP at ${job.key}: E005 content filter. Remaining characters left for a later decision.`);
    break;
  }
  if (rec.status === "unknown_create") {
    log(`STOP at ${job.key}: create request outcome unknown; not retrying automatically.`);
    break;
  }
}
log("CLIPS DONE");
