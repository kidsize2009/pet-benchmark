#!/usr/bin/env python3
"""Validate animals/<id>/animal.json passports.

Required fields depend on the stage declared in the passport:
  stage-1  identity, species, idPrefix, pronoun, reference.closeup, packId,
           safeZone, budgetsUsd, speciesRules
  stage-2  + plates (all phases), cushion centre/ellipse/heightFraction,
           places with contact points, roomNouns
  stage-3  + sizeCanon, headWidthCanon, anchors by pose/phase/place with status
A passport with status "complete" must pass the stage-3 requirements.

Also checks ids and idPrefixes are unique across animals/, every non-null file
path exists, and ids follow their prefix.

Usage:
  python scripts/animals/validate_passport.py [animals/mikki/animal.json ...]
  python scripts/animals/validate_passport.py --all
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ANIMALS_DIR = os.path.join(ROOT, "animals")


def stage_number(status):
    m = re.match(r"stage-(\d+)", str(status or ""))
    if m:
        return int(m.group(1))
    if status in ("complete", "done", "ready"):
        return 3
    return 1


def check_path(value, problems, label):
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{label}: must be a non-empty path string or null")
        return
    path = value if os.path.isabs(value) else os.path.join(ROOT, value)
    if not os.path.exists(path):
        problems.append(f"{label}: file not found: {value}")


def validate_passport(data, problems=None, check_files=True):
    problems = [] if problems is None else problems
    if not isinstance(data, dict):
        return ["passport is not a JSON object"]
    animal_id = data.get("id")
    if not isinstance(animal_id, str) or not animal_id:
        problems.append("id is required")
    identity = data.get("identity") or {}
    if not identity.get("name"):
        problems.append("identity.name is required")
    if not identity.get("promptNoun"):
        problems.append("identity.promptNoun is required")
    if not data.get("species"):
        problems.append("species is required")
    prefix = data.get("idPrefix")
    if not isinstance(prefix, str) or not re.match(r"^[A-Z]{2,4}$", prefix or ""):
        problems.append("idPrefix must be 2-4 uppercase letters")
    if not data.get("pronoun"):
        problems.append("pronoun is required")
    if not data.get("packId"):
        problems.append("packId is required")
    stage = stage_number(data.get("status"))
    ref = data.get("reference") or {}
    if stage >= 1 and not ref.get("closeup"):
        problems.append("reference.closeup is required at stage 1+")
    if check_files:
        for key, value in (("identity character", data.get("character")),
                           ("reference.closeup", ref.get("closeup")),
                           ("reference.app", ref.get("app")),
                           ("wikiCard", data.get("wikiCard")),
                           ("sizeCanon.file", (data.get("sizeCanon") or {}).get("file"))):
            check_path(value, problems, key)
    safe = data.get("safeZone") or {}
    for key in ("x0", "x1", "topEmptyFraction"):
        if key not in safe:
            problems.append(f"safeZone.{key} is required")
    if not isinstance(data.get("budgetsUsd"), dict) or not data.get("budgetsUsd"):
        problems.append("budgetsUsd is required")

    plates = data.get("plates") or {}
    cushion = data.get("cushion") or {}
    places = data.get("places") or {}
    nouns = data.get("roomNouns") or {}
    if stage >= 2:
        for phase in ("morning", "day", "evening", "night"):
            if not plates.get(phase):
                problems.append(f"plates.{phase} is required at stage 2+")
            elif check_files:
                check_path(plates.get(phase), problems, f"plates.{phase}")
        for key in ("center", "ellipse", "heightFraction"):
            if cushion.get(key) is None:
                problems.append(f"cushion.{key} is required at stage 2+")
        if cushion.get("heightFraction") is not None:
            try:
                h = float(cushion["heightFraction"])
                if not 0.5 <= h <= 1.0:
                    problems.append("cushion.heightFraction must be between 0.5 and 1.0")
            except (TypeError, ValueError):
                problems.append("cushion.heightFraction must be a number")
        if not places:
            problems.append("places is required at stage 2+")
        for name, place in places.items():
            if not isinstance(place, dict):
                problems.append(f"places.{name} must be an object")
                continue
            if "contactPoint" not in place:
                problems.append(f"places.{name}.contactPoint is required")
            elif place["contactPoint"] is not None:
                cp = place["contactPoint"]
                if not (isinstance(cp, list) and len(cp) == 2 and all(isinstance(v, (int, float)) for v in cp)):
                    problems.append(f"places.{name}.contactPoint must be [x, y] or null")
        clean = data.get("clean") or {}
        if not (isinstance(clean.get("support"), list) and len(clean["support"]) == 4):
            problems.append("clean.support [cx, cy, rx, ry] is required at stage 2+ (reference/room-clean.md)")
        zones = clean.get("shadow") if isinstance(clean.get("shadow"), list) else None
        if zones is None or any(len(z.get("polygon") or []) < 3 for z in zones):
            problems.append("clean.shadow: a list of zones with a polygon of 3+ points is required at stage 2+")
        if not nouns.get("support") or not nouns.get("stillObjects") or not nouns.get("window"):
            problems.append("roomNouns requires support, stillObjects and window")

    if stage >= 2 and check_files:
        for phase, value in plates.items():
            if value:
                check_path(value, problems, f"plates.{phase}")

    if stage >= 3:
        canon = data.get("sizeCanon") or {}
        for key in ("file", "pose", "heightPx", "maskArea"):
            if canon.get(key) is None:
                problems.append(f"sizeCanon.{key} is required at stage 3+")
        heads = data.get("headWidthCanon") or {}
        if not heads:
            problems.append("headWidthCanon is required at stage 3+")
        for name, row in heads.items():
            if not isinstance(row, dict) or "px" not in row or "tolerancePct" not in row:
                problems.append(f"headWidthCanon.{name} needs px and tolerancePct")
        anchors = data.get("anchors") or {}
        if not anchors:
            problems.append("anchors is required at stage 3+")
        for key, anchor in anchors.items():
            if not isinstance(anchor, dict):
                problems.append(f"anchors.{key} must be an object")
                continue
            for field in ("file", "pose", "phase", "place", "status"):
                if not anchor.get(field):
                    problems.append(f"anchors.{key}.{field} is required")
            if anchor.get("status") not in ("approved", "unapproved", "rejected"):
                problems.append(f"anchors.{key}.status must be approved/unapproved/rejected")
            if check_files and anchor.get("file"):
                check_path(anchor["file"], problems, f"anchors.{key}.file")

    rules = data.get("speciesRules")
    if not isinstance(rules, dict):
        problems.append("speciesRules is required")
    else:
        if not isinstance(rules.get("forbiddenWords"), list):
            problems.append("speciesRules.forbiddenWords must be a list")
        if not isinstance(rules.get("featuresSeedanceBreaks"), list):
            problems.append("speciesRules.featuresSeedanceBreaks must be a list")
    return problems


def validate_all(paths=None, check_files=True):
    if not paths:
        paths = sorted(glob.glob(os.path.join(ANIMALS_DIR, "*", "animal.json")))
    problems = []
    ids, prefixes, packs = {}, {}, {}
    for path in paths:
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{rel}: cannot read ({exc})")
            continue
        for item in validate_passport(data, [], check_files=check_files):
            problems.append(f"{rel}: {item}")
        aid = data.get("id")
        if aid:
            if aid in ids:
                problems.append(f"duplicate animal id {aid!r}: {ids[aid]} and {rel}")
            ids[aid] = rel
            folder = os.path.basename(os.path.dirname(path))
            if folder != aid:
                problems.append(f"{rel}: folder name {folder!r} does not match id {aid!r}")
        prefix = data.get("idPrefix")
        if prefix:
            if prefix in prefixes:
                problems.append(f"duplicate idPrefix {prefix!r}: {prefixes[prefix]} and {rel}")
            prefixes[prefix] = rel
        pack = data.get("packId")
        if pack:
            if pack in packs:
                problems.append(f"duplicate packId {pack!r}: {packs[pack]} and {rel}")
            packs[pack] = rel
    return problems


def main(argv):
    if "--all" in argv or not [a for a in argv if not a.startswith("-")]:
        paths = None
    else:
        paths = [os.path.abspath(a) for a in argv if not a.startswith("-")]
    problems = validate_all(paths, check_files="--no-files" not in argv)
    for item in problems:
        print(f"ERROR {item}")
    n = len(paths) if paths else len(glob.glob(os.path.join(ANIMALS_DIR, "*", "animal.json")))
    print(f"Checked {n} passport(s): {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
