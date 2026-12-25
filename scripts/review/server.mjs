#!/usr/bin/env node
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, readFile, rename, stat, writeFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { stringify } from "csv-stringify/sync";

const REVIEW_VERSION = 2;
const HOST = "127.0.0.1";
const PORT = 5178;
const REVIEWER = "Pavel";
const VERDICTS = ["годен", "брак", "с оговоркой"];
const DEFECTS = [
  "шов/скачок",
  "голова",
  "хвост",
  "лапы",
  "фон плывёт",
  "цвет мигает",
  "предмет пропал/появился из воздуха",
  "мебель изменилась",
  "другой персонаж",
  "надпись на жетоне",
  "свет/ночь",
];

function usage() {
  return "Usage: node scripts/review/server.mjs <run-folder>\n";
}

const runArg = process.argv[2];
if (!runArg || runArg === "--help" || runArg === "-h") {
  process.stdout.write(usage());
  process.exit(runArg ? 0 : 2);
}

const runDir = path.resolve(runArg);
const reviewDir = path.join(runDir, "review");
const indexPath = path.join(reviewDir, "index.json");
const verdictsPath = path.join(reviewDir, "verdicts.json");
const csvPath = path.join(reviewDir, "verdicts.csv");
const uiPath = path.join(import.meta.dirname, "ui.html");

let index;
try {
  index = JSON.parse(await readFile(indexPath, "utf8"));
} catch {
  process.stderr.write(`Cannot read ${indexPath}. Run build_review first.\n`);
  process.exit(1);
}

const clipsById = new Map((index.clips || []).map((clip) => [clip.id, clip]));
const shaCache = new Map();

async function currentSha(clip) {
  const filePath = path.resolve(runDir, clip.file);
  const info = await stat(filePath);
  const cacheKey = `${info.mtimeMs}:${info.size}`;
  const cached = shaCache.get(clip.id);
  if (cached && cached.key === cacheKey) return cached.sha;
  const sha = createHash("sha256").update(await readFile(filePath)).digest("hex");
  shaCache.set(clip.id, { key: cacheKey, sha });
  return sha;
}

async function readRecords() {
  try {
    const parsed = JSON.parse(await readFile(verdictsPath, "utf8"));
    const records = Array.isArray(parsed?.records) ? parsed.records : [];
    return records.filter((record) => record && typeof record.clip === "string" && typeof record.sha === "string");
  } catch {
    return [];
  }
}

function latest(records) {
  return records
    .slice()
    .sort((a, b) => String(b.timestamp || "").localeCompare(String(a.timestamp || "")))[0] || null;
}

async function buildState() {
  const records = await readRecords();
  const clips = [];
  for (const clip of index.clips || []) {
    const sha = await currentSha(clip);
    const forClip = records.filter((record) => record.clip === clip.id);
    const current = latest(forClip.filter((record) => record.sha === sha));
    const staleRecords = forClip.filter((record) => record.sha !== sha);
    clips.push({
      ...clip,
      sha,
      currentVerdict: current,
      staleVerdict: latest(staleRecords),
      staleCount: staleRecords.length,
    });
  }
  return {
    version: REVIEW_VERSION,
    run: index.run,
    runPath: index.runPath,
    generatedAt: index.generatedAt,
    reviewer: REVIEWER,
    verdicts: VERDICTS,
    defects: DEFECTS,
    counts: index.counts,
    failed: index.failed || [],
    clips,
  };
}

function csvRows(clips, records) {
  const byId = new Map(clips.map((clip) => [clip.id, clip]));
  return records.map((record) => {
    const clip = byId.get(record.clip);
    return {
      clip: record.clip,
      clip_file: clip?.file || "",
      verdict: record.verdict || "",
      defects: (record.defects || []).join("; "),
      frame: record.frame ?? "",
      comment: record.comment || "",
      reviewer: record.reviewer || REVIEWER,
      timestamp: record.timestamp || "",
      sha: record.sha || "",
      version: clip && clip.sha === record.sha ? "current" : "previous",
    };
  });
}

const CSV_COLUMNS = [
  "clip", "clip_file", "verdict", "defects", "frame", "comment",
  "reviewer", "timestamp", "sha", "version",
];

async function writeVerdicts(records) {
  await mkdir(reviewDir, { recursive: true });
  const payload = { version: REVIEW_VERSION, records };
  const tempJson = `${verdictsPath}.tmp`;
  await writeFile(tempJson, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  await rename(tempJson, verdictsPath);

  const state = await buildState();
  const csv = stringify(csvRows(state.clips, records), { header: true, columns: CSV_COLUMNS });
  const tempCsv = `${csvPath}.tmp`;
  await writeFile(tempCsv, `\uFEFF${csv}`, "utf8");
  await rename(tempCsv, csvPath);
}

let saveQueue = Promise.resolve();

function enqueueSave(task) {
  const next = saveQueue.then(task, task);
  saveQueue = next.catch(() => {});
  return next;
}

function json(response, status, value) {
  const body = JSON.stringify(value);
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  response.end(body);
}

async function readBody(request) {
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > 1024 * 1024) throw new Error("body too large");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function sanitizeVerdict(value) {
  if (value === null || value === undefined || value === "") return null;
  return VERDICTS.includes(value) ? value : undefined;
}

async function handleVerdict(request, response) {
  let body;
  try {
    body = JSON.parse(await readBody(request));
  } catch (error) {
    json(response, 400, { error: `bad json: ${error.message}` });
    return;
  }
  const clipId = String(body.clip || "");
  const clip = clipsById.get(clipId);
  if (!clip) {
    json(response, 404, { error: "unknown clip" });
    return;
  }
  const verdict = sanitizeVerdict(body.verdict);
  if (verdict === undefined) {
    json(response, 400, { error: "invalid verdict" });
    return;
  }
  const defects = Array.isArray(body.defects)
    ? [...new Set(body.defects.filter((item) => DEFECTS.includes(item)))]
    : [];
  let frame = null;
  if (body.frame !== null && body.frame !== undefined && body.frame !== "") {
    const parsed = Number(body.frame);
    if (!Number.isFinite(parsed) || parsed < 0) {
      json(response, 400, { error: "invalid frame" });
      return;
    }
    frame = Math.floor(parsed);
  }
  const comment = typeof body.comment === "string" ? body.comment.slice(0, 5000) : "";

  try {
    const result = await enqueueSave(async () => {
      const sha = await currentSha(clip);
      const records = await readRecords();
      const timestamp = new Date().toISOString();
      const existing = records.findIndex((record) => record.clip === clipId && record.sha === sha);
      const record = {
        clip: clipId,
        sha,
        verdict,
        defects,
        frame,
        comment,
        reviewer: REVIEWER,
        timestamp,
      };
      if (existing >= 0) records[existing] = record;
      else records.push(record);
      await writeVerdicts(records);
      return { record, sha };
    });
    json(response, 200, {
      ok: true,
      clip: clipId,
      sha: result.sha,
      verdict: result.record.verdict,
      defects: result.record.defects,
      frame: result.record.frame,
      comment: result.record.comment,
      reviewer: result.record.reviewer,
      timestamp: result.record.timestamp,
      savedAt: new Date().toISOString(),
    });
  } catch (error) {
    json(response, 500, { error: error.message });
  }
}

const MIME = {
  ".mp4": "video/mp4",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".json": "application/json; charset=utf-8",
};

async function serveFile(request, response, relative, baseDir, prefixDir) {
  let decoded;
  try {
    decoded = decodeURIComponent(relative);
  } catch {
    response.writeHead(400);
    response.end("bad path");
    return;
  }
  const rootDir = path.resolve(baseDir);
  const filePath = path.resolve(rootDir, decoded);
  if (!filePath.startsWith(`${rootDir}${path.sep}`)) {
    response.writeHead(403);
    response.end("forbidden");
    return;
  }
  let info;
  try {
    info = await stat(filePath);
  } catch {
    response.writeHead(404);
    response.end("not found");
    return;
  }
  if (!info.isFile()) {
    response.writeHead(404);
    response.end("not found");
    return;
  }
  const type = MIME[path.extname(filePath).toLowerCase()] || "application/octet-stream";
  const range = request.headers.range;
  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match) {
      response.writeHead(416, { "Content-Range": `bytes */${info.size}` });
      response.end();
      return;
    }
    let start = match[1] === "" ? null : Number(match[1]);
    let end = match[2] === "" ? null : Number(match[2]);
    if (start === null && end === null) {
      response.writeHead(416, { "Content-Range": `bytes */${info.size}` });
      response.end();
      return;
    }
    if (start === null) {
      start = Math.max(0, info.size - end);
      end = info.size - 1;
    } else if (end === null || end >= info.size) {
      end = info.size - 1;
    }
    if (start > end || start >= info.size) {
      response.writeHead(416, { "Content-Range": `bytes */${info.size}` });
      response.end();
      return;
    }
    response.writeHead(206, {
      "Content-Type": type,
      "Content-Length": end - start + 1,
      "Content-Range": `bytes ${start}-${end}/${info.size}`,
      "Accept-Ranges": "bytes",
      "Cache-Control": "no-cache",
    });
    if (request.method === "HEAD") response.end();
    else {
      const stream = createReadStream(filePath, { start, end });
      stream.on("error", () => response.destroy());
      stream.pipe(response);
    }
    return;
  }
  response.writeHead(200, {
    "Content-Type": type,
    "Content-Length": info.size,
    "Accept-Ranges": "bytes",
    "Cache-Control": "no-cache",
  });
  if (request.method === "HEAD") response.end();
  else {
    const stream = createReadStream(filePath);
    stream.on("error", () => response.destroy());
    stream.pipe(response);
  }
}

const server = http.createServer(async (request, response) => {
  const url = new URL(request.url || "/", `http://${HOST}:${PORT}`);
  try {
    if (url.pathname === "/" && (request.method === "GET" || request.method === "HEAD")) {
      const html = await readFile(uiPath);
      response.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Length": html.length,
        "Cache-Control": "no-store",
      });
      if (request.method === "HEAD") response.end();
      else response.end(html);
      return;
    }
    if (url.pathname === "/api/state" && request.method === "GET") {
      json(response, 200, await buildState());
      return;
    }
    if (url.pathname === "/api/verdict" && request.method === "POST") {
      await handleVerdict(request, response);
      return;
    }
    if (url.pathname.startsWith("/media/") && (request.method === "GET" || request.method === "HEAD")) {
      await serveFile(request, response, url.pathname.replace(/^\/media\/?/, ""), reviewDir, "media");
      return;
    }
    if (url.pathname.startsWith("/checks/") && (request.method === "GET" || request.method === "HEAD")) {
      await serveFile(request, response, url.pathname.replace(/^\/checks\/?/, ""), path.join(runDir, "checks"), "checks");
      return;
    }
    if (url.pathname === "/health") {
      json(response, 200, { ok: true, run: index.run });
      return;
    }
    json(response, 404, { error: "not found" });
  } catch (error) {
    json(response, 500, { error: error.message });
  }
});

server.on("error", (error) => {
  if (error.code === "EADDRINUSE") {
    process.stderr.write(`Port ${PORT} is already in use. Stop the other server first.\n`);
  } else {
    process.stderr.write(`server: ${error.message}\n`);
  }
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  process.stdout.write(`Review server: http://${HOST}:${PORT}\n`);
  process.stdout.write(`Run: ${runDir}\n`);
  process.stdout.write(`Clips: ${index.clips?.length ?? 0}\n`);
});
