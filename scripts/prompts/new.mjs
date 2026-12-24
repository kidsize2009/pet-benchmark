#!/usr/bin/env node
import path from "node:path";
import {
  DEFAULT_ANIMAL,
  TYPE_DEFAULTS,
  animalFromArgs,
  composePrompt,
  exists,
  libraryDir,
  loadAnimal,
  loadMotion,
  loadSuffixes,
  loadTailTemplates,
  renderTemplate,
  resolveRepoPath,
  today,
  withBreathRule,
  writeEntryFile,
} from "./lib.mjs";

const HELP = `Usage: node scripts/prompts/new.mjs --id <ID> --type <type> --anchor <pose> --start <file> --end <file> --family <family> --action "<text>" [options]
       node scripts/prompts/new.mjs --animal <id> --motion <motion> --id <ID> [--anchor <pose> --start <file> --end <file>]

Types: idle, loop, episode, transition, exit, enter, night, sleep, reaction, story.
Options:
  --animal <id>        Animal passport id (default PAWSCREEN_ANIMAL or mikki).
  --motion <motion>    Render the action and tail from prompts/motions/<motion>.json.
  --duration <s>       Default from the type or motion template.
  --suffixes <list>    Comma-separated suffix ids (default: type template or motion tail).
  --place <name>       Support/place: cushion, windowsill, shelf, ... (default: cushion or motion place).
  --registry <id>      Registry ID (default: null).
  --status <text>      Default: тест.
  --why <text>         Why this prompt exists (appended to the motion reason).
  --out-dir <dir>      Write here instead of prompts/library/<animal>/.
  --allow-missing-files  Skip the start/end file existence check (draft/pilot proof only).
  --force              Overwrite an existing entry.
`;

function parseArgs(argv) {
  const opts = {
    status: "тест", registry: null, duration: null, why: "", force: false,
    place: null, suffixes: null, motion: null, outDir: null, allowMissingFiles: false,
    animal: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--id") opts.id = argv[++i];
    else if (arg === "--animal") opts.animal = argv[++i];
    else if (arg === "--motion") opts.motion = argv[++i];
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
    else if (arg === "--out-dir") opts.outDir = argv[++i];
    else if (arg === "--allow-missing-files") opts.allowMissingFiles = true;
    else if (arg === "--force") opts.force = true;
    else throw new Error(`Unknown option: ${arg}`);
  }
  return opts;
}

function norm(file) {
  return String(file || "").replaceAll("\\", "/");
}

const rawArgv = process.argv.slice(2);
const opts = parseArgs(rawArgv);
if (opts.help) {
  process.stdout.write(HELP);
  process.exit(0);
}
const animal = opts.animal || animalFromArgs(rawArgv) || DEFAULT_ANIMAL;
const passport = await loadAnimal(animal);
const suffixes = await loadSuffixes();
const templates = await loadTailTemplates();

let motion = null;
if (opts.motion) {
  motion = await loadMotion(opts.motion);
  if (motion.species === "dog" && passport.species !== "dog") {
    throw new Error(`Motion ${motion.motion} is dog-specific; use a cat-adaptable or any motion for ${animal}`);
  }
  opts.type = opts.type || motion.type;
  opts.place = opts.place || motion.place || "cushion";
  opts.family = opts.family || motion.family || motion.motion;
  if (opts.duration == null && motion.duration != null) opts.duration = Number(motion.duration);
  if (!opts.suffixes && Array.isArray(motion.suffix_ids)) opts.suffixes = [...motion.suffix_ids];
  if (!opts.action) {
    const rendered = renderTemplate(motion.action_template, passport, { supportPlace: motion.place || "cushion" });
    opts.action = withBreathRule(rendered);
  }
  if (!opts.why) {
    const sources = (motion.source_entries || []).join(", ") || "none (new motion)";
    const defects = (motion.known_defects || []).map((item) => `${item.defect} (${item.rule})`).join("; ");
    opts.why = [
      `Motion ${motion.motion}: ${motion.species}${motion.species_note ? ` - ${motion.species_note}` : ""}.`,
      `Source entries: ${sources}.`,
      defects ? `Known defects: ${defects}.` : "No known defects recorded.",
    ].join(" ");
  }
}
if (opts.why && opts.motion && !opts.why.includes(`Motion ${motion.motion}`)) {
  opts.why = `${opts.why} Motion ${motion.motion}.`;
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
if (!opts.allowMissingFiles) {
  for (const file of [opts.start, opts.end]) {
    if (!(await exists(resolveRepoPath(file)))) throw new Error(`File not found: ${file}`);
  }
}

const suffixIds = opts.suffixes ? opts.suffixes : [...template.suffixes];
for (const id of suffixIds) {
  if (!suffixes[id]) throw new Error(`Unknown suffix: ${id}`);
}
const dir = opts.outDir ? path.resolve(opts.outDir) : libraryDir(animal);
const file = path.join(dir, `${opts.id}.json`);
if (!opts.force && (await exists(file))) throw new Error(`Entry exists: ${file}. Use --force to overwrite.`);

const action = withBreathRule(opts.action.trim());
const entry = {
  id: opts.id,
  animal,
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
      action,
      suffix_ids: suffixIds,
      full_prompt: composePrompt(action, suffixIds, suffixes, { templates, passport, place: opts.place }),
      why: opts.why || `Created from the ${opts.type} template.`,
    },
  ],
  takes: [],
};

await writeEntryFile(file, entry);
console.log(`Wrote ${path.relative(process.cwd(), file)}`);
console.log(`Duration ${duration}s; suffixes ${suffixIds.join(", ")}`);
console.log(`Prompt: ${entry.versions[0].full_prompt}`);
