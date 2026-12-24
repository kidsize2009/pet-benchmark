import { access, mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
export const PROMPTS_DIR = path.join(ROOT, "prompts");
export const ANIMALS_DIR = path.join(ROOT, "animals");
export const DEFAULT_ANIMAL = process.env.PAWSCREEN_ANIMAL || "mikki";
export const LIBRARY_DIR = path.join(PROMPTS_DIR, "library", "mikki");
export const SUFFIXES_FILE = path.join(PROMPTS_DIR, "suffixes.json");
export const TAIL_TEMPLATES_FILE = path.join(PROMPTS_DIR, "tail_templates.json");
export const MOTIONS_DIR = path.join(PROMPTS_DIR, "motions");
export const STATS_FILE = path.join(PROMPTS_DIR, "STATS.md");
export const SEEDANCE_MODEL = "bytedance/seedance-2.0";
// Replicate Seedance 2.0 720p: .90 per 5 s clip (0.18/s) from 2026-12-14.
export const SEEDANCE_RATE_USD_S = 0.18;
export const DEFAULT_SUFFIX = "shared@3";
export const ACCEPTED_VERDICTS = new Set(["годен", "с оговоркой", "accepted", "accepted with caveat"]);
export const BREATH_SENTENCE = "No visible breath, steam or mist in the air.";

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

export function animalFromArgs(argv = process.argv.slice(2)) {
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--animal") return String(argv[i + 1] || "").trim() || DEFAULT_ANIMAL;
    if (arg.startsWith("--animal=")) return arg.slice("--animal=".length).trim() || DEFAULT_ANIMAL;
  }
  return DEFAULT_ANIMAL;
}

export function libraryDir(animal = DEFAULT_ANIMAL) {
  return path.join(PROMPTS_DIR, "library", animal);
}

export async function loadAnimal(animal = DEFAULT_ANIMAL) {
  const file = path.join(ANIMALS_DIR, animal, "animal.json");
  return JSON.parse(await readFile(file, "utf8"));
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

export async function loadTailTemplates() {
  return JSON.parse(await readFile(TAIL_TEMPLATES_FILE, "utf8"));
}

export function suffixText(suffixes, id) {
  const item = suffixes[id];
  if (!item) throw new Error(`Unknown suffix: ${id}`);
  return typeof item === "string" ? item : item.text;
}

function renderVars(passport, meta = {}) {
  const nouns = passport.roomNouns || {};
  let place = meta.supportPlace || "cushion";
  if (place === "auto") place = meta.place || "window";
  const supportMap = nouns.support;
  const support = typeof supportMap === "string"
    ? supportMap
    : (supportMap?.[place] ?? supportMap?.cushion ?? place);
  const lookMap = nouns.supportLook;
  const supportLook = typeof lookMap === "string"
    ? lookMap
    : (lookMap?.[place] ?? support);
  const stripedMap = nouns.supportStriped;
  const supportStriped = typeof stripedMap === "string"
    ? stripedMap
    : (stripedMap?.[place] ?? support);
  const surfaceMap = nouns.supportSurface;
  const supportSurface = typeof surfaceMap === "string"
    ? surfaceMap
    : (surfaceMap?.[place] ?? support);
  const still = nouns.stillObjects;
  const variant = meta.stillObjectsVariant || "base";
  const stillObjects = typeof still === "string"
    ? still
    : (still?.[variant] ?? still?.base ?? "");
  const sentences = nouns.supportSentences || {};
  const pronoun = passport.pronoun || "its";
  const subjectPronoun = passport.subjectPronoun || (pronoun === "his" ? "He" : "It");
  const vars = {
    Animal: passport.identity?.promptNoun || passport.species || "animal",
    Name: passport.identity?.name || passport.id || "",
    pronoun,
    Pronoun: pronoun.charAt(0).toUpperCase() + pronoun.slice(1),
    reflexive: pronoun === "his" ? "himself" : "itself",
    objectPronoun: pronoun === "his" ? "him" : "it",
    subjectPronoun: pronoun === "his" ? "he" : "it",
    SubjectPronoun: subjectPronoun,
    support,
    supportLook,
    supportStriped,
    supportSurface,
    stillObjects,
    window: nouns.window || "",
    supportSentence: sentences[place] || sentences.cushion || "",
    place,
  };
  for (const [key, value] of Object.entries(passport.speciesRules?.promptClauses || {})) {
    vars[`species_${key}`] = value ?? "";
  }
  for (const [key, value] of Object.entries(nouns.promptClauses || {})) {
    vars[`room_${key}`] = value ?? "";
  }
  return vars;
}

export function renderTemplate(template, passport, meta = {}) {
  let text = String(template || "");
  const vars = renderVars(passport, meta);
  for (let pass = 0; pass < 2; pass += 1) {
    text = text.replace(/\{(\w+)\}/g, (match, key) => {
      if (Object.prototype.hasOwnProperty.call(vars, key)) return String(vars[key]);
      if (key.startsWith("species_") || key.startsWith("room_")) return "";
      const nested = String(vars.supportSentence).replace(/\{(\w+)\}/g, (m2, k2) => (
        Object.prototype.hasOwnProperty.call(vars, k2) ? String(vars[k2]) : m2
      ));
      if (key === "supportSentence") return nested;
      return match;
    });
  }
  text = text.replace(/\s{2,}/g, " ").replace(/\s+([.,;:!?])/g, "$1").trim();
  return text;
}

export function renderTailText(tailId, suffixes, templates, passport, options = {}) {
  const item = suffixes[tailId];
  if (!item) throw new Error(`Unknown suffix: ${tailId}`);
  const tpl = templates[tailId];
  if (tpl && tpl.template) {
    const meta = { ...tpl, place: options.place || tpl.place || null };
    return renderTemplate(tpl.template, passport, meta);
  }
  return suffixText(suffixes, tailId);
}

export function composePrompt(action, suffixIds, suffixes, options = {}) {
  const { templates = null, passport = null, place = null } = options;
  const tails = suffixIds.map((id) => (
    templates && passport ? renderTailText(id, suffixes, templates, passport, { place }) : suffixText(suffixes, id)
  ));
  return [String(action || "").trim(), ...tails]
    .filter(Boolean)
    .join(" ");
}

export function needsBreathRule(action) {
  return /\b(sniff\w*|breath\w*|pant\w*|yawn\w*)\b/i.test(String(action || ""));
}

export function withBreathRule(action) {
  const text = String(action || "").trim();
  if (!needsBreathRule(text)) return text;
  if (/no visible breath, steam or mist in the air/i.test(text)) return text;
  return `${text} ${BREATH_SENTENCE}`;
}

export function latestVersion(entry) {
  if (!Array.isArray(entry.versions) || entry.versions.length === 0) return null;
  return entry.versions.slice().sort((a, b) => Number(a.v) - Number(b.v)).at(-1);
}

export async function listLibraryFiles(animal = DEFAULT_ANIMAL) {
  const dir = libraryDir(animal);
  await mkdir(dir, { recursive: true });
  return (await readdir(dir))
    .filter((name) => name.toLowerCase().endsWith(".json"))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => path.join(dir, name));
}

export async function readEntryFile(file) {
  return JSON.parse(await readFile(file, "utf8"));
}

export async function loadEntries(animal = DEFAULT_ANIMAL) {
  const files = await listLibraryFiles(animal);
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

export async function loadMotion(motionId) {
  const file = path.join(MOTIONS_DIR, `${motionId}.json`);
  return JSON.parse(await readFile(file, "utf8"));
}

/**
 * Paid-run guard for generate.mjs (A6): refuse an animal whose roomNouns are
 * provisional or whose anchors are not approved.
 */
export function assertPaidRunAllowed(passport, animal, entries) {
  const roomStatus = String(passport.roomNouns?.status || "").toLowerCase();
  if (roomStatus.includes("provisional")) {
    throw new Error(`Paid run refused for animal ${animal}: roomNouns.status is provisional. Finalize the room nouns/plates and clear the provisional flag first.`);
  }
  const anchors = passport.anchors || {};
  if (!Object.keys(anchors).length) {
    throw new Error(`Paid run refused for animal ${animal}: no approved anchors in animals/${animal}/animal.json.`);
  }
  const byFile = new Map(Object.values(anchors).map((anchor) => [String(anchor.file || "").replaceAll("\\", "/"), anchor]));
  for (const entry of entries) {
    for (const key of ["start", "end"]) {
      const file = entry[key];
      if (!file) continue;
      const normalized = String(file).replaceAll("\\", "/");
      const rec = byFile.get(normalized);
      if (rec) {
        if (rec.status !== "approved") {
          throw new Error(`Paid run refused for ${entry.id}: anchor ${key} ${file} has status "${rec.status}" (needs "approved").`);
        }
      } else if (normalized.startsWith(`animals/${animal}/anchors/`)) {
        throw new Error(`Paid run refused for ${entry.id}: anchor ${key} ${file} is not registered as approved in animals/${animal}/animal.json.`);
      }
    }
  }
}
