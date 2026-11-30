#!/usr/bin/env node
import path from "node:path";
import {
  LIBRARY_DIR,
  TYPE_DEFAULTS,
  composePrompt,
  loadSuffixes,
  resolveRepoPath,
  today,
  writeEntryFile,
  exists,
} from "./lib.mjs";

const HELP = `Usage: node scripts/prompts/new.mjs --id <ID> --type <type> --anchor <pose> --start <file> --end <file> --family <family> --action "<text>" [options]

Types: idle, episode, transition, exit, enter, night, sleep, reaction.
Options:
  --duration <s>       Default from the type template.
  --suffixes <list>    Comma-separated suffix ids (default: type template).
  --place <name>       Dog spot: cushion, armchair, ... (default: cushion).
  --registry <id>      Registry ID (default: null).
  --status <text>      Default: тест.
  --why <text>         Why this prompt exists.
  --force              Overwrite an existing entry.
`;

function parseArgs(argv) {
  const opts = { status: "тест", registry: null, duration: null, why: "", force: false, place: "cushion", suffixes: null };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--id") opts.id = argv[++i];
    else if (arg === "--type") opts.type = argv[++i];
    else if (arg === "--anchor") opts.anchor = argv[++i];
    else if (arg === "--start") opts.start = argv[++i];
    else if (arg === "--end") opts.end = argv[++i];
    else if (arg === "--family") opts.family = argv[++i];
    else if (arg === "--action") opts.action = argv[++i];
    else if (arg === "--duration") opts.duration = Number(argv[++i]);
    else if (arg === "--suffixes") opts.suffixes = String(argv[++i] || "").split(",").map((value) => value.trim()).filter(Boolean);
    else if (arg === "--place") opts.place = String(argv[++i] || "").trim() || "cushion";
    else if (arg === "--registry") opts.registry = argv[++i];
    else if (arg === "--status") opts.status = argv[++i];
    else if (arg === "--why") opts.why = argv[++i];
    else if (arg === "--force") opts.force = true;
    else throw new Error(`Unknown option: ${arg}`);
  }
  return opts;
}

function norm(file) {
  return String(file || "").replaceAll("\\", "/");
}

const opts = parseArgs(process.argv.slice(2));
if (opts.help) {
  process.stdout.write(HELP);
  process.exit(0);
}
for (const key of ["id", "type", "anchor", "start", "end", "family", "action"]) {
  if (!opts[key]) throw new Error(`--${key} is required`);
}
const template = TYPE_DEFAULTS[opts.type];
if (!template) throw new Error(`Unknown type: ${opts.type}. Use ${Object.keys(TYPE_DEFAULTS).join(", ")}`);

const duration = Number.isFinite(opts.duration) ? opts.duration : template.duration;
if (template.loop && norm(opts.start) !== norm(opts.end)) {
  throw new Error(`${opts.type} needs the same start and end file`);
}
if (!template.loop && norm(opts.start) === norm(opts.end)) {
  throw new Error(`${opts.type} needs different start and end files`);
}
for (const file of [opts.start, opts.end]) {
  if (!(await exists(resolveRepoPath(file)))) throw new Error(`File not found: ${file}`);
}

const suffixes = await loadSuffixes();
const suffixIds = opts.suffixes ? opts.suffixes : [...template.suffixes];
for (const id of suffixIds) {
  if (!suffixes[id]) throw new Error(`Unknown suffix: ${id}`);
}
const file = path.join(LIBRARY_DIR, `${opts.id}.json`);
if (!opts.force && (await exists(file))) throw new Error(`Entry exists: ${file}. Use --force to overwrite.`);

const entry = {
  id: opts.id,
  animal: "mikki",
  type: opts.type,
  anchor: opts.anchor,
  start: norm(opts.start),
  end: norm(opts.end),
  duration,
  family: opts.family,
  status: opts.status,
  registry: opts.registry,
  place: opts.place,
  versions: [
    {
      v: 1,
      date: today(),
      action: opts.action.trim(),
      suffix_ids: suffixIds,
      full_prompt: composePrompt(opts.action, suffixIds, suffixes),
      why: opts.why || `Created from the ${opts.type} template.`,
    },
  ],
  takes: [],
};

await writeEntryFile(file, entry);
console.log(`Wrote ${path.relative(process.cwd(), file)}`);
console.log(`Duration ${duration}s; suffixes ${suffixIds.join(", ")}`);
