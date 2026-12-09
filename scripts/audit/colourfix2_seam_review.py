#!/usr/bin/env python
"""Build the colourfix1 -> colourfix2 loop-seam review page.

Ten loop clips (poseStart == poseEnd), including the three named in the task.
For each side the last 12 and first 12 frames (0.5 s each) are concatenated and
repeated five times around the wrap, then shown at 1x and 0.25x (playbackRate).
"""
import json
import os
import subprocess

import colourfix2_common as C

REVIEW = os.path.join(C.ROOT, "out", "audit", "colourfix2", "review2")
K = 12


def seam_video(src, n, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    size = 2 * K
    fc = (
        f"[0:v]trim=start_frame={n-K}:end_frame={n},setpts=PTS-STARTPTS[a];"
        f"[0:v]trim=end_frame={K},setpts=PTS-STARTPTS[b];"
        f"[a][b]concat=n=2:v=1:a=0,loop=loop=4:size={size}:start=0,"
        f"setpts=N/{C.FPS}/TB,"
        f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
    )
    cmd = [
        C.FFMPEG, "-y", "-v", "error", "-i", src, "-filter_complex", fc,
        "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-g", "9999", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", "-an", out,
    ]
    subprocess.run(cmd, check=True)


def main():
    with open(os.path.join(C.ROOT, "out", "exp", "colourfix2", "build.json"), encoding="utf8") as fh:
        build = json.load(fh)["clips"]
    with open(C.CLIPS_INPUT, encoding="utf8") as fh:
        clips = {c["stem"]: c for c in json.load(fh)["clips"] if c.get("in_manifest")}

    loops = [s for s, r in build.items()
             if clips[s].get("poseStart") == clips[s].get("poseEnd")]
    named = ["MK-S-01", "MK-S-01__evening", "MK-S-03__evening"]
    named = [s for s in named if s in loops]
    ranked = sorted((s for s in loops if s not in named), key=lambda s: -build[s]["worst_before"])
    selected = named + ranked[: max(0, 10 - len(named))]
    selected = selected[:10]

    cards = []
    for s in selected:
        c = clips[s]
        n = int(c["frames"])
        rec = build[s]
        paths = {}
        for side, pack in (("before", C.EXP1), ("after", C.EXP2)):
            src = os.path.join(pack, "clips", s + ".mp4")
            out = os.path.join(REVIEW, f"{s}__{side}.mp4")
            seam_video(src, n, out)
            paths[side] = os.path.relpath(out, os.path.dirname(os.path.join(C.ROOT, "out", "audit", "colourfix2", "review.html"))).replace("\\", "/")
        cards.append({
            "stem": s,
            "pose": c.get("poseStart"),
            "phase": c.get("phase"),
            "frames": n,
            "before": rec["worst_before"],
            "after": rec["worst_after"],
            "worst_zone": rec.get("worst_zone"),
            "path": paths,
        })
        print(s, rec["worst_before"], "->", rec["worst_after"], flush=True)

    html = """<!doctype html><html><head><meta charset="utf-8">
<title>colourfix2 loop seams</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;background:#111;color:#eee;margin:24px}
h1{font-weight:600}.note{color:#aaa;max-width:1100px;line-height:1.4}
.card{background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:12px 16px;margin:18px 0}
.head{display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
.head b{font-size:17px}.tag{color:#aaa}.good{color:#7fd67f}.bad{color:#ff8f6b}
.row{display:flex;gap:12px;margin-top:8px;align-items:center;flex-wrap:wrap}
.label{width:64px;color:#bbb}
video{width:300px;background:#000;border-radius:4px}
.filter{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0}
</style></head><body>
<h1>colourfix1 &rarr; colourfix2: loop seams</h1>
<p class="note">Ten loop clips (poseStart = poseEnd). Seam window = last 0.5 s + first 0.5 s of the clip,
repeated 5 times around the wrap. The same file is played at 1&times; and 0.25&times;. Scores are the
delivered hump gate (worst static-zone/channel |end frame &minus; body median|, decoded).</p>
<div class="filter">
<button onclick="setAll(1)">All 1&times;</button>
<button onclick="setAll(0.25)">All 0.25&times;</button>
<button onclick="pauseAll()">Pause</button>
</div>
"""
    for cd in cards:
        html += f"""<div class="card"><div class="head"><b>{cd['stem']}</b>
<span class="tag">{cd['phase']} &middot; {cd['pose']}</span>
<span class="tag">before <span class="bad">{cd['before']:.2f}</span> &rarr; after
<span class="{'good' if cd['after']<=0.75 else 'bad'}">{cd['after']:.2f}</span></span></div>
"""
        for side, title in (("before", "colourfix1"), ("after", "colourfix2")):
            p = cd["path"][side]
            html += f"""<div class="row"><span class="label">{title}</span>
<video class="fast" src="{p}" muted autoplay loop playsinline></video>
<video class="slow" src="{p}" muted autoplay loop playsinline></video></div>
"""
        html += "</div>"
    html += """<script>
function setAll(r){document.querySelectorAll('video').forEach(v=>{v.playbackRate=r;});document.querySelectorAll('video').forEach(v=>v.play());}
function pauseAll(){document.querySelectorAll('video').forEach(v=>v.pause());}
document.querySelectorAll('video.slow').forEach(v=>v.playbackRate=0.25);
</script></body></html>"""
    os.makedirs(os.path.dirname(os.path.join(C.ROOT, "out", "audit", "colourfix2", "review.html")), exist_ok=True)
    with open(os.path.join(C.ROOT, "out", "audit", "colourfix2", "review.html"), "w", encoding="utf8") as fh:
        fh.write(html)
    with open(os.path.join(REVIEW, "selection.json"), "w", encoding="utf8") as fh:
        json.dump(cards, fh, indent=2)
    print("review written")


if __name__ == "__main__":
    main()
