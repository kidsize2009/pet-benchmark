#!/usr/bin/env python
"""Stage the colourfix1 pack: copy the shipped pack, drop orphans, and
losslessly re-tag every clip to the matrix the encoder actually used.

The shipped clips carry BT.709 tags but were converted from RGB with the
swscale default BT.601 coefficients (proved by the controlled encode test and
by decoding real clips both ways). Re-tagging matrix_coefficients to
smpte170m (BT.601) is lossless: only the SPS VUI and the MP4 colr atom are
rewritten, the H.264 slices are copied bit-for-bit.

Writes only under out/exp/colourfix1. Never touches the shipped pack or
out/packs/mikki_room_v2.
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = r"C:\MyProjects\petanimation-android\mikkicontent\src\main\assets\packs\mikki_room_v2"
EXP = os.path.join(ROOT, "out", "exp", "colourfix1", "mikki_room_v2")
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
FFPROBE = "ffprobe"

RETAG_BSF = (
    "h264_metadata=matrix_coefficients=6:transfer_characteristics=1:"
    "colour_primaries=1:video_full_range_flag=0"
)


def probe(path):
    cmd = [
        FFPROBE, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=color_range,color_space,color_transfer,color_primaries,pix_fmt",
        "-of", "json", path,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {}
    streams = json.loads(p.stdout or "{}").get("streams") or []
    return streams[0] if streams else {}


def retag(path):
    tmp = path + ".retag.mp4"
    cmd = [
        FFMPEG, "-y", "-v", "error", "-i", path,
        "-map", "0", "-c", "copy", "-bsf:v", RETAG_BSF,
        "-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", tmp,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        return {"file": os.path.basename(path), "ok": False, "error": (p.stderr or "")[-500:]}
    os.replace(tmp, path)
    tags = probe(path)
    ok = (
        tags.get("color_range") == "tv"
        and tags.get("color_space") in ("smpte170m", "bt470bg")
        and tags.get("color_transfer") == "bt709"
        and tags.get("color_primaries") == "bt709"
    )
    return {"file": os.path.basename(path), "ok": ok, "tags": tags}


def main():
    os.makedirs(EXP, exist_ok=True)
    # Copy the shipped pack (manifest, PNG plates, clips) into the experiment.
    for entry in os.listdir(SRC):
        s = os.path.join(SRC, entry)
        d = os.path.join(EXP, entry)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

    manifest = json.load(open(os.path.join(EXP, "manifest.json"), encoding="utf8"))
    referenced = {e["file"] for e in manifest["clips"]}
    clips_dir = os.path.join(EXP, "clips")
    on_disk = sorted(f for f in os.listdir(clips_dir) if f.lower().endswith(".mp4"))
    orphans = [f for f in on_disk if ("clips/" + f) not in referenced]

    orphan_bytes = 0
    for name in orphans:
        p = os.path.join(clips_dir, name)
        orphan_bytes += os.path.getsize(p)
        os.remove(p)

    remaining = sorted(f for f in os.listdir(clips_dir) if f.lower().endswith(".mp4"))
    print(f"clips shipped {len(on_disk)}, orphans removed {len(orphans)}, remaining {len(remaining)}", flush=True)
    print(f"orphan bytes {orphan_bytes} ({orphan_bytes / 1024 / 1024:.1f} MiB)", flush=True)

    results = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(retag, [os.path.join(clips_dir, n) for n in remaining]):
            results.append(r)
            if not r["ok"]:
                print("FAILED retag", r, flush=True)
    ok = sum(1 for r in results if r["ok"])
    print(f"retagged {ok}/{len(results)} clips to tv/smpte170m/bt709/bt709", flush=True)

    before = {}
    for name in ("MK-R-06", "MK-R-09", "MK-R-10"):
        before[name] = probe(os.path.join(clips_dir, name + ".mp4"))

    summary = {
        "source": SRC,
        "pack": EXP,
        "clips_shipped": len(on_disk),
        "orphans_removed": orphans,
        "orphans_removed_count": len(orphans),
        "orphan_bytes": orphan_bytes,
        "orphan_mib": round(orphan_bytes / 1024 / 1024, 2),
        "clips_remaining": len(remaining),
        "retagged_ok": ok,
        "retag_total": len(results),
        "retag_bsf": RETAG_BSF,
        "formerly_untagged": before,
        "failures": [r for r in results if not r["ok"]],
    }
    out = os.path.join(ROOT, "out", "exp", "colourfix1", "stage.json")
    with open(out, "w", encoding="utf8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
