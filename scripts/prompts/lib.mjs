import { access, mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
export const PROMPTS_DIR = path.join(ROOT, "prompts");
export const LIBRARY_DIR = path.join(PROMPTS_DIR, "library", "mikki");
export const SUFFIXES_FILE = path.join(PROMPTS_DIR, "suffixes.json");
export const STATS_FILE = path.join(PROMPTS_DIR, "STATS.md");
export const SEEDANCE_MODEL = "bytedance/seedance-2.0";
// Replicate Seedance 2.0 720p: .90 per 5 s clip (0.18/s) from 2026-12-14.
export const SEEDANCE_RATE_USD_S = 0.18;
export const DEFAULT_SUFFIX = "shared@3";
export const ACCEPTED_VERDICTS = new Set(["годен", "с оговоркой", "accepted", "accepted with caveat"]);

export const TYPE_DEFAULTS = {
  idle: { duration: 5, suffixes: ["idle@1", "shared@3"], loop: true },
  loop: { duration: 5, suffixes: ["green_loop@1"], loop: true },
  episode: { duration: 12, suffixes: ["shared@3"], loop: true },
  story: { duration: 12, suffixes: ["shared@3"], loop: false },
  transition: { duration: 5, suffixes: ["shared@3"], loop: false },
  exit: { duration: 5, suffixes: ["shared@3"], loop: false },
  enter: { duration: 5, suffixes: ["shared@3"], loop: false },
  night: { duration: 5, suffixes: ["shared@3"], loop: true },
  sleep: { duration: 5, suffixes: ["shared@3"], loop: true },
  reaction: { duration: 6, suffixes: ["shared@3"], loop: true },
};

export function today() {
  return new Date().toISOString().slice(0, 10);
}

export async function exists(filePath) {
  try {
    await access(filePath);
    return true;
  } catch {
    return false;
  }
}

export function resolveRepoPath(filePath) {
  return path.isAbsolute(filePath) ? filePath : path.resolve(ROOT, filePath);
}

export function toRepoPath(filePath) {
  return path.relative(ROOT, filePath).replaceAll("\\", "/");
}

export function baseNameNoExt(filePath) {
  return path.basename(filePath, path.extname(filePath));
}

export async function loadSuffixes() {
  return JSON.parse(await readFile(SUFFIXES_FILE, "utf8"));
}

export function suffixText(suffixes, id) {
  const item = suffixes[id];
  if (!item) throw new Error(`Unknown suffix: ${id}`);
  return typeof item === "string" ? item : item.text;
}

export function composePrompt(action, suffixIds, suffixes) {
  return [String(action || "").trim(), ...suffixIds.map((id) => suffixText(suffixes, id))]
    .filter(Boolean)
    .join(" ");
}

export function latestVersion(entry) {
  if (!Array.isArray(entry.versions) || entry.versions.length === 0) return null;
  return entry.versions.slice().sort((a, b) => Number(a.v) - Number(b.v)).at(-1);
}

export async function listLibraryFiles() {
  await mkdir(LIBRARY_DIR, { recursive: true });
  return (await readdir(LIBRARY_DIR))
    .filter((name) => name.toLowerCase().endsWith(".json"))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => path.join(LIBRARY_DIR, name));
}

export async function readEntryFile(file) {
  return JSON.parse(await readFile(file, "utf8"));
}

export async function loadEntries() {
  const files = await listLibraryFiles();
  const entries = [];
  for (const file of files) {
    const entry = await readEntryFile(file);
    entries.push({ file, entry });
  }
  return entries;
}

export async function writeEntryFile(file, entry) {
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, `${JSON.stringify(entry, null, 2)}\n`, "utf8");
}

export function isAccepted(verdict) {
  return ACCEPTED_VERDICTS.has(String(verdict || "").trim());
}

export function entryDuration(entry) {
  const value = Number(entry.duration);
  return Number.isFinite(value) ? value : 0;
}
