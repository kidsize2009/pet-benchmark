#!/usr/bin/env python
"""Build the colourfix2 -> colourfix3 loop and surprise-transition review page."""
import json
import os
import subprocess

import colourfix3_common as C3

REVIEW = os.path.join(C3.ROOT, "out", "audit", "colourfix3", "review3")
HTML = os.path.join(C3.ROOT, "out", "audit", "colourfix3", "review.html")
K = 12
SURPRISE = [
    ("day", "in", "MK-S-17"),
    ("day", "out", "MK-S-16"),
    ("morning", "in", "MK-S-17__morning"),
    ("morning", "out", "MK-S-16__morning"),
    ("evening", "in", "MK-S-17__evening"),
    ("evening", "out", "MK-S-16__evening"),
]


def run(cmd):
    subprocess.run(cmd, check=True)


def seam_video(src, n, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    size = 2 * K
    fc = (
        f"[0:v]trim=start_frame={n-K}:end_frame={n},setpts=PTS-STARTPTS[a];"
        f"[0:v]trim=end_frame={K},setpts=PTS-STARTPTS[b];"
        f"[a][b]concat=n=2:v=1:a=0,loop=loop=4:size={size}:start=0,"
        f"setpts=N/{C3.FPS}/TB,"
        f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
    )
    run([C3.C2.FFMPEG, "-y", "-v", "error", "-i", src, "-filter_complex", fc,
         "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-g", "9999", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-color_range", "tv", "-movflags", "+faststart", "-an", out])


def surprise_video(clip, n, phase, kind, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plate = os.path.join(C3.EXP3, "bg_" + phase + ".png")
    image = ["-loop", "1", "-framerate", str(C3.FPS), "-t", "1"]
    if kind == "in":
        fc = (
            f"[0:v]trim=end_frame=24,setpts=PTS-STARTPTS[a];"
            f"[1:v]trim=end_frame=24,setpts=PTS-STARTPTS[b];"
            f"[a][b]concat=n=2:v=1:a=0,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
        )
        inputs = image + ["-i", plate, "-i", clip]
    else:
        fc = (
            f"[0:v]trim=start_frame={n-24}:end_frame={n},setpts=PTS-STARTPTS[a];"
            f"[1:v]trim=end_frame=24,setpts=PTS-STARTPTS[b];"
            f"[a][b]concat=n=2:v=1:a=0,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
        )
        inputs = ["-i", clip] + image + ["-i", plate]
    cmd = [C3.C2.FFMPEG, "-y", "-v", "error"] + inputs + [
           "-filter_complex", fc, "-map", "[v]", "-c:v", "libx264",
           "-preset", "medium", "-crf", "18", "-g", "9999", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-movflags", "+faststart", "-an", out]
    run(cmd)


def rel(path):
    return os.path.relpath(path, os.path.dirname(HTML)).replace("\\", "/")


def main():
    with open(os.path.join(C3.ROOT, "out", "exp", "colourfix3", "build.json"), encoding="utf8") as fh:
        build = json.load(fh)["clips"]
    with open(os.path.join(C3.ROOT, "out", "audit", "colourfix2", "review2", "selection.json"), encoding="utf8") as fh:
        loops = [x["stem"] for x in json.load(fh)]
    clips = {c["stem"]: c for c in C3.clip_list()}

    loop_cards = []
    for s in loops:
        n = int(build[s]["frames"])
        paths = {}
        for side, pack in (("before", C3.EXP2), ("after", C3.EXP3)):
            out = os.path.join(REVIEW, f"{s}__{side}.mp4")
            seam_video(os.path.join(pack, "clips", s + ".mp4"), n, out)
            paths[side] = rel(out)
        loop_cards.append({"stem": s, "phase": build[s]["phase"], "frames": n, "path": paths})
        print("loop", s, flush=True)

    surprise_cards = []
    for phase, kind, s in SURPRISE:
        n = int(build[s]["frames"])
        out = os.path.join(REVIEW, f"surprise_{phase}_{kind}_{s}.mp4")
        surprise_video(os.path.join(C3.EXP3, "clips", s + ".mp4"), n, phase, kind, out)
        surprise_cards.append({"phase": phase, "kind": kind, "stem": s,
                               "path": rel(out)})
        print("surprise", phase, kind, s, flush=True)

    html = """<!doctype html><html><head><meta charset="utf-8">
<title>colourfix3 review</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;background:#111;color:#eee;margin:24px}
h1,h2{font-weight:600}.note{color:#aaa;max-width:1100px;line-height:1.4}
.card{background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:12px 16px;margin:18px 0}
.head{display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}.head b{font-size:17px}
.tag{color:#aaa}.row{display:flex;gap:12px;margin-top:8px;align-items:center;flex-wrap:wrap}
.label{width:96px;color:#bbb}video{width:300px;background:#000;border-radius:4px}
.filter{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0}
</style></head><body>
<h1>colourfix2 &rarr; colourfix3</h1>
<p class="note">Top: the same ten loop clips as the colourfix2 review, seam window = last 0.5 s + first 0.5 s
repeated five times around the wrap. Bottom: six surprise transitions, plate&rarr;clip for empty&rarr;pose and
clip&rarr;plate for pose&rarr;empty. Every card is shown at 1&times; and 0.25&times;.</p>
<div class="filter">
<button onclick="setAll(1)">All 1&times;</button>
<button onclick="setAll(0.25)">All 0.25&times;</button>
<button onclick="pauseAll()">Pause</button>
</div>
<h2>Loop seams</h2>
"""
    for cd in loop_cards:
        html += f"""<div class="card"><div class="head"><b>{cd['stem']}</b>
<span class="tag">{cd['phase']} &middot; {cd['frames']}f</span></div>
"""
        for side, title in (("before", "colourfix2"), ("after", "colourfix3")):
            p = cd["path"][side]
            html += f"""<div class="row"><span class="label">{title}</span>
<video class="fast" src="{p}" muted autoplay loop playsinline></video>
<video class="slow" src="{p}" muted autoplay loop playsinline></video></div>
"""
        html += "</div>"

    html += "<h2>Surprise transitions (plate &harr; clip)</h2>\n"
    for cd in surprise_cards:
        arrow = "plate &rarr; clip" if cd["kind"] == "in" else "clip &rarr; plate"
        html += f"""<div class="card"><div class="head"><b>{cd['stem']}</b>
<span class="tag">{cd['phase']} &middot; {arrow}</span></div>
<div class="row"><span class="label">1&times; / 0.25&times;</span>
<video class="fast" src="{cd['path']}" muted autoplay loop playsinline></video>
<video class="slow" src="{cd['path']}" muted autoplay loop playsinline></video></div></div>
"""
    html += """<script>
function setAll(r){document.querySelectorAll('video').forEach(v=>{v.playbackRate=r;v.play();});}
function pauseAll(){document.querySelectorAll('video').forEach(v=>v.pause());}
document.querySelectorAll('video.slow').forEach(v=>v.playbackRate=0.25);
</script></body></html>"""
    with open(HTML, "w", encoding="utf8") as fh:
        fh.write(html)
    C3.save_json(os.path.join(C3.ROOT, "out", "audit", "colourfix3", "review_selection.json"),
                 {"loops": loop_cards, "surprise": surprise_cards})
    print("wrote", HTML)


if __name__ == "__main__":
    main()
