"""Stage 4 QA: edges and mask flicker of the sprited/birefnet-video WebM mattes.
Reads every frame (RGBA, 720x1280, 24 fps), reports border transparency, object
bbox/edge touches, interior opacity, consecutive-frame alpha flicker, and
first-vs-last loop difference. Writes out/aquarium-proto/meta/matte.json plus
alpha preview PNGs.
"""
import json
import os
import subprocess
import numpy as np
from PIL import Image

ROOT = r"C:\MyProjects\petmotion\tools\pet-benchmark"
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
OUT = os.path.join(ROOT, "out", "aquarium-proto")
MATTE = os.path.join(OUT, "matte")
W, H = 720, 1280
BORDER = 20
KEYS = ["fish", "turtle", "axolotl"]

def decode(webm):
    cmd = [FFMPEG, "-v", "error", "-c:v", "libvpx-vp9", "-i", webm,
           "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace")[-800:])
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    n = buf.size // (W * H * 4)
    if n == 0:
        raise RuntimeError("no frames decoded: " + p.stderr.decode("utf-8", "replace")[-400:])
    return buf[: n * W * H * 4].reshape(n, H, W, 4)

def border_mask():
    m = np.zeros((H, W), dtype=bool)
    m[:BORDER, :] = True
    m[-BORDER:, :] = True
    m[:, :BORDER] = True
    m[:, -BORDER:] = True
    return m

BMASK = border_mask()

def erode(mask, r):
    import cv2
    kernel = np.ones((2 * r + 1, 2 * r + 1), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

report = {"frame": {"w": W, "h": H, "fps": 24, "borderPx": BORDER}, "clips": {}}

for key in KEYS:
    webm = os.path.join(MATTE, key + ".webm")
    frames = decode(webm)
    n = frames.shape[0]
    al = frames[..., 3].astype(np.float32)
    rgb = frames[..., :3].astype(np.float32)
    has_alpha = bool((al.min() < 250) and (al.max() > 250))

    border_pct = []
    interior_pct = []
    bboxes = []
    opaque_counts = []
    flicker_mean = []
    flicker_mask_pct = []
    edge_flip_pct = []
    for i in range(n):
        a = al[i]
        border_pct.append(float((a[BMASK] < 10).mean() * 100))
        m = a > 16
        ys, xs = np.where(m)
        bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        opaque_counts.append(int((a > 245).sum()))
        core = erode(m, 15)
        interior_pct.append(float((a[core] > 245).mean() * 100) if core.any() else 0.0)
        if i > 0:
            d = np.abs(a - al[i - 1])
            flicker_mean.append(float(d.mean()))
            flicker_mask_pct.append(float((np.abs((a > 128).astype(np.int8) - (al[i - 1] > 128).astype(np.int8)) > 0).mean() * 100))
            # edge band flicker: pixels within 3 px of the alpha boundary in either frame
            e0 = (al[i - 1] > 16) & (al[i - 1] < 240)
            e1 = (a > 16) & (a < 240)
            edge = e0 | e1
            edge_flip_pct.append(float((d[edge] > 64).mean() * 100) if edge.any() else 0.0)

    bx = np.array(bboxes)
    union = [int(bx[:, 0].min()), int(bx[:, 1].min()), int(bx[:, 2].max()), int(bx[:, 3].max())]
    margins = {
        "left": union[0], "right": W - 1 - union[2],
        "top": union[1], "bottom": H - 1 - union[3],
    }
    touches = {
        "left": bool(margins["left"] <= 2), "right": bool(margins["right"] <= 2),
        "top": bool(margins["top"] <= 2), "bottom": bool(margins["bottom"] <= 2),
    }
    # loop: first vs last alpha
    loop_alpha_diff = float(np.abs(al[0] - al[-1]).mean())
    loop_mask_pct = float((((al[0] > 128) != (al[-1] > 128))).mean() * 100)
    # silhouette stability: bbox per-frame jitter around median
    jitter = {k: float(np.max(np.abs(bx[:, j] - np.median(bx[:, j])))) for j, k in enumerate(["left", "top", "right", "bottom"])}

    def stats(v):
        v = np.array(v, dtype=float)
        return {"worst": round(float(v.min()), 3), "mean": round(float(v.mean()), 3), "max": round(float(v.max()), 3)}

    rec = {
        "webm": os.path.relpath(webm, ROOT).replace("\\", "/"),
        "frames": int(n),
        "has_alpha": has_alpha,
        "alpha_min": int(al.min()), "alpha_max": int(al.max()),
        "border_alpha_lt10_pct": stats(border_pct),
        "interior_alpha_gt245_pct": stats(interior_pct),
        "union_bbox": union,
        "margins_px": margins,
        "touches_edge": touches,
        "bbox_jitter_px_vs_median": jitter,
        "alpha_flicker_mean_abs_0_255": stats(flicker_mean),
        "alpha_mask_flip_pct_per_frame": stats(flicker_mask_pct),
        "alpha_edge_flip_gt64_pct": stats(edge_flip_pct),
        "loop_first_last_alpha_mean_abs": round(loop_alpha_diff, 3),
        "loop_first_last_mask_diff_pct": round(loop_mask_pct, 3),
    }
    report["clips"][key] = rec
    print("===", key, json.dumps(rec, ensure_ascii=False))

    # alpha preview at mid frame over checkerboard (for review)
    mid = n // 2
    a = al[mid] / 255.0
    yy, xx = np.mgrid[0:H, 0:W]
    chk = (((yy // 24) + (xx // 24)) % 2 * 60 + 175).astype(np.float32)
    bg = np.stack([chk, chk, chk], axis=-1)
    comp = rgb[mid] * a[..., None] + bg * (1 - a[..., None])
    os.makedirs(os.path.join(MATTE, "preview"), exist_ok=True)
    Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8)).save(
        os.path.join(MATTE, "preview", key + "_mid_alpha.png"))

os.makedirs(os.path.join(OUT, "meta"), exist_ok=True)
with open(os.path.join(OUT, "meta", "matte.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print("saved meta/matte.json")
