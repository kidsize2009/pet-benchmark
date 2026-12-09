#!/usr/bin/env python
"""Inventory every clip file in the shipped Mikki pack and probe its stream tags."""
import json
import os
import re
import subprocess
import concurrent.futures as cf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PACK = os.environ.get("AUDIT_PACK") or r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
CLIPS = os.path.join(PACK, "clips")
OUT = os.environ.get("AUDIT_OUT") or os.path.join(ROOT, "out", "audit", "colour")
FFPROBE = "ffprobe"

PHASE_SUFFIX = {"morning": "morning", "evening": "evening", "night": "night"}


def probe(path):
    cmd = [
        FFPROBE, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,pix_fmt,r_frame_rate,nb_frames,duration,"
        "color_range,color_space,color_transfer,color_primaries,codec_name",
        "-of", "json", path,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": (p.stderr or "").strip()[-800:]}
    streams = json.loads(p.stdout or "{}").get("streams") or []
    if not streams:
        return {"error": "no video stream"}
    s = streams[0]
    num, den = (s.get("r_frame_rate") or "0/1").split("/")
    fps = (float(num) / float(den)) if float(den) else float(num)
    frames = s.get("nb_frames")
    try:
        frames = int(frames)
    except (TypeError, ValueError):
        frames = round(float(s.get("duration") or 0) * fps)
    return {
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
        "pix_fmt": s.get("pix_fmt"),
        "fps": round(fps, 4),
        "frames": frames,
        "duration": round(float(s.get("duration") or 0), 4),
        "codec": s.get("codec_name"),
        "color_range": s.get("color_range"),
        "color_space": s.get("color_space"),
        "color_transfer": s.get("color_transfer"),
        "color_primaries": s.get("color_primaries"),
    }


def phase_for(stem, entries):
    if stem.endswith("__morning"):
        return "morning"
    if stem.endswith("__evening"):
        return "evening"
    if stem.endswith("__night"):
        return "night"
    phases = {e.get("phase") for e in entries}
    if "night" in phases and "day" not in phases:
        return "night"
    return "day"


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = json.load(open(os.path.join(PACK, "manifest.json"), encoding="utf8"))
    by_file = {}
    for e in manifest["clips"]:
        by_file.setdefault(e["file"], []).append(e)

    files = sorted(f for f in os.listdir(CLIPS) if f.lower().endswith(".mp4"))
    clipped = []
    for name in files:
        stem = name[:-4]
        rel = "clips/" + name
        entries = by_file.get(rel, [])
        phase = phase_for(stem, entries)
        chosen = None
        for e in entries:
            if e.get("phase") == phase:
                chosen = e
                break
        if chosen is None and entries:
            chosen = entries[0]
        base = re.sub(r"__(morning|evening|night)$", "", stem)
        base_rel = "clips/" + base + ".mp4"
        base_entries = by_file.get(base_rel, [])
        pose_src = chosen or (base_entries[0] if base_entries else None)
        display = stem
        if not re.search(r"__(morning|evening|night)$", stem):
            night_id = f"{stem}__night"
            if any(e.get("id") == night_id for e in entries):
                display = night_id
        clipped.append({
            "file": rel,
            "path": os.path.join(CLIPS, name),
            "stem": stem,
            "display_id": display,
            "phase": phase,
            "manifest_ids": [e.get("id") for e in entries],
            "manifest_phases": sorted({e.get("phase") for e in entries}),
            "poseStart": (pose_src or {}).get("poseStart"),
            "poseEnd": (pose_src or {}).get("poseEnd"),
            "family": (pose_src or {}).get("family"),
            "caveat": (pose_src or {}).get("caveat"),
            "in_manifest": bool(entries),
        })

    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        probes = dict(zip([c["file"] for c in clipped], ex.map(probe, [c["path"] for c in clipped])))
    for c in clipped:
        info = probes.get(c["file"], {})
        c.update(info)
        tags = [info.get("color_range"), info.get("color_space"), info.get("color_transfer"), info.get("color_primaries")]
        # Both standards are valid when the coefficients match the tag:
        # untouched clips were losslessly re-tagged BT.601 (smpte170m/bt470bg),
        # re-encoded clips are true BT.709.
        c["colour_tags_ok"] = (
            tags[0] == "tv" and tags[1] in ("bt709", "smpte170m", "bt470bg")
            and tags[2] == "bt709" and tags[3] == "bt709"
            and info.get("pix_fmt") == "yuv420p"
        )
        c["colour_tag_flags"] = [
            k for k, v in zip(
                ["color_range", "color_space", "color_transfer", "color_primaries"],
                tags,
            ) if not (
                (k == "color_range" and v == "tv")
                or (k == "color_space" and v in ("bt709", "smpte170m", "bt470bg"))
                or (k in ("color_transfer", "color_primaries") and v == "bt709")
            )
        ]
        if info.get("pix_fmt") != "yuv420p":
            c["colour_tag_flags"].append(f"pix_fmt={info.get('pix_fmt')}")
        if info.get("width") != 720 or info.get("height") != 1280:
            c["colour_tag_flags"].append(f"size={info.get('width')}x{info.get('height')}")

    data = {
        "pack": PACK,
        "clip_count": len(clipped),
        "manifest_clip_count": len(manifest["clips"]),
        "phases": {p: sum(1 for c in clipped if c["phase"] == p) for p in ("day", "morning", "evening", "night")},
        "clips": clipped,
    }
    with open(os.path.join(OUT, "clips_input.json"), "w", encoding="utf8") as fh:
        json.dump(data, fh, indent=2)
    print(json.dumps({
        "clip_count": data["clip_count"],
        "phases": data["phases"],
        "frames_total": sum(c.get("frames") or 0 for c in clipped),
        "tag_flags": sum(1 for c in clipped if c.get("colour_tag_flags")),
        "size_flags": sum(1 for c in clipped if c.get("width") != 720 or c.get("height") != 1280),
    }, indent=2))


if __name__ == "__main__":
    main()
