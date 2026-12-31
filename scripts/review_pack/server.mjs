#!/usr/bin/env node
// Local page for the clip review: node scripts/review_pack/server.mjs [review folder]
// Everything stays on this computer; verdicts go to verdicts.json in the review folder.
import { createReadStream } from "node:fs";
import { appendFile, readFile, rename, stat, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import http from "node:http";
import path from "node:path";

const HOST = "127.0.0.1", PORT = Number(process.env.PORT || 5180);
const here = import.meta.dirname;
const root = path.resolve(process.argv[2] || path.join(here, "../../out/review_0137"));
const verdictsPath = path.join(root, "verdicts.json"), logPath = path.join(root, "verdicts.log.jsonl");
const TYPES = { ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8", ".mp4": "video/mp4", ".jpg": "image/jpeg", ".png": "image/png" };

let verdicts = {};
try { verdicts = JSON.parse(await readFile(verdictsPath, "utf8")); } catch { /* first start */ }
let saving = Promise.resolve();
function save() {
  saving = saving.catch(() => {}).then(async () => {
    const tmp = `${verdictsPath}.tmp`;
    await writeFile(tmp, JSON.stringify(verdicts, null, 1));
    await rename(tmp, verdictsPath);
  });
  return saving;
}

async function sendFile(req, res, file) {
  const info = await stat(file).catch(() => null);
  if (!info?.isFile()) { res.writeHead(404).end("not found"); return; }
  const head = { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream", "Accept-Ranges": "bytes", "Cache-Control": "no-cache" };
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || "");
  if (range && (range[1] || range[2])) {
    const start = range[1] ? Number(range[1]) : Math.max(0, info.size - Number(range[2]));
    const end = range[1] && range[2] ? Math.min(Number(range[2]), info.size - 1) : info.size - 1;
    if (start > end) { res.writeHead(416, { "Content-Range": `bytes */${info.size}` }).end(); return; }
    res.writeHead(206, { ...head, "Content-Range": `bytes ${start}-${end}/${info.size}`, "Content-Length": end - start + 1 });
    createReadStream(file, { start, end }).on("error", () => res.destroy()).pipe(res);
    return;
  }
  res.writeHead(200, { ...head, "Content-Length": info.size });
  createReadStream(file).on("error", () => res.destroy()).pipe(res);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${HOST}`);
    if (req.headers.host && !/^(127\.0\.0\.1|localhost):\d+$/.test(req.headers.host)) { res.writeHead(403).end(); return; }
    if (url.pathname === "/api/verdicts" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": TYPES[".json"], "Cache-Control": "no-store" }).end(JSON.stringify(verdicts)); return;
    }
    if (url.pathname === "/api/verdicts" && req.method === "POST") {
      let body = "";
      for await (const part of req) { body += part; if (body.length > 1e6) throw new Error("too big"); }
      const { key, record } = JSON.parse(body);
      if (typeof key !== "string" || !/^[\w.-]+$/.test(key)) throw new Error("bad key");
      if (record) verdicts[key] = record; else delete verdicts[key];
      await appendFile(logPath, `${JSON.stringify({ at: new Date().toISOString(), key, record })}\n`);
      await save();
      res.writeHead(200, { "Content-Type": TYPES[".json"] }).end("{\"ok\":true}"); return;
    }
    if (req.method !== "GET" && req.method !== "HEAD") { res.writeHead(405).end(); return; }
    if (url.pathname === "/") { await sendFile(req, res, path.join(here, "ui.html")); return; }
    const file = path.resolve(root, `.${decodeURIComponent(url.pathname)}`);
    if (!file.startsWith(root + path.sep)) { res.writeHead(403).end(); return; }
    await sendFile(req, res, file);
  } catch (error) {
    if (!res.headersSent) res.writeHead(400);
    res.end(String(error?.message || error));
  }
});
server.on("error", (error) => {
  console.error(error.code === "EADDRINUSE" ? `Страница уже запущена: откройте http://${HOST}:${PORT}` : String(error));
  process.exit(1);
});
server.listen(PORT, HOST, () => {
  const address = `http://${HOST}:${PORT}`;
  console.log(`Проверка роликов: ${address}\nОценки: ${verdictsPath}\nОстановить: Ctrl+C`);
  if (process.platform === "win32" && !process.env.NO_OPEN) spawn("cmd", ["/c", "start", "", address], { detached: true, stdio: "ignore" }).unref();
});
