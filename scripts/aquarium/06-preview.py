"""Stage 6: layered aquarium preview, 20 s, 1080x2400, 30 fps.

Layers: tank background plate -> water light shafts + sparkles + bubbles ->
animated fish and turtle sprites (smooth closed curves, different speeds,
mirrored at horizontal turnaround, occluded by foreground) -> tank foreground
layer (plants, ship, castle, chest) -> axolotl on right ledge (~57% height).
v2 adds a clock widget and an app icon grid.

Sprites come from out/aquarium-proto/matte/<key>.webm (121 frames, 24 fps,
5.0 s seamless loop). Paths and effects are periodic over 20 s so the preview
loops cleanly.
"""
import argparse
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = r"C:\MyProjects\petmotion\tools\pet-benchmark"
FFMPEG = os.path.join(ROOT, "node_modules", "ffmpeg-static", "ffmpeg.exe")
OUT = os.path.join(ROOT, "out", "aquarium-proto")
SPLIT = os.path.join(OUT, "split")
MATTE = os.path.join(OUT, "matte")
PREVIEW = os.path.join(OUT, "preview")
os.makedirs(PREVIEW, exist_ok=True)

W, H = 1080, 2400
FPS = 30
DURATION = 20.0
NFRAMES = int(FPS * DURATION)
CLIP_FPS = 24.0
CLIP_PERIOD = 5.0  # frames 0..120 at 24 fps; frame 120 ~= frame 0

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"

# ------------------------------------------------------------------ sprites
def decode_rgba(webm):
    cmd = [FFMPEG, "-v", "error", "-c:v", "libvpx-vp9", "-i", webm,
           "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace")[-800:])
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    n = buf.size // (720 * 1280 * 4)
    return buf[: n * 720 * 1280 * 4].reshape(n, 1280, 720, 4)


def load_sprite(key, target_w):
    frames = decode_rgba(os.path.join(MATTE, key + ".webm"))
    n = frames.shape[0]
    # union bbox of alpha>16 (sample every 4th frame + ends)
    ys0, ys1, xs0, xs1 = 1280, 0, 720, 0
    for i in list(range(0, n, 4)) + [n - 1]:
        a = frames[i, ..., 3]
        ys, xs = np.where(a > 16)
        ys0, ys1 = min(ys0, int(ys.min())), max(ys1, int(ys.max()))
        xs0, xs1 = min(xs0, int(xs.min())), max(xs1, int(xs.max()))
    bw, bh = xs1 - xs0 + 1, ys1 - ys0 + 1
    sw = int(target_w)
    sh = int(round(bh * (target_w / bw)))
    premul = np.zeros((n, sh, sw, 3), dtype=np.uint8)
    alpha = np.zeros((n, sh, sw), dtype=np.uint8)
    for i in range(n):
        crop = frames[i, ys0:ys1 + 1, xs0:xs1 + 1]
        af = crop[..., 3:4].astype(np.float32) / 255.0
        pm = np.clip(crop[..., :3].astype(np.float32) * af + 0.5, 0, 255).astype(np.uint8)
        pm_r = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA)
        a_r = cv2.resize(crop[..., 3], (sw, sh), interpolation=cv2.INTER_AREA)
        # keep premultiplied RGB consistent with resized alpha
        premul[i] = np.clip(pm_r.astype(np.float32) * (a_r[..., None].astype(np.float32) / 255.0) /
                            np.maximum(cv2.resize(crop[..., 3], (sw, sh), interpolation=cv2.INTER_AREA)[..., None].astype(np.float32) / 255.0, 1e-3), 0, 255).astype(np.uint8) if False else pm_r
        alpha[i] = a_r
    del frames
    return {"premul": premul, "alpha": alpha, "w": sw, "h": sh, "src_bbox": [xs0, ys0, bw, bh]}


def sprite_frame(sprite, seconds, flip=False):
    t = int((seconds % CLIP_PERIOD) * CLIP_FPS) % 120
    pm = sprite["premul"][t]
    al = sprite["alpha"][t]
    if flip:
        pm = pm[:, ::-1]
        al = al[:, ::-1]
    return pm, al


def blend_premul(dst, premul, alpha, x, y):
    x, y = int(round(x)), int(round(y))
    sh, sw = alpha.shape
    h, w = dst.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + sw), min(h, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    src_pm = premul[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    src_a = alpha[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32) * (1.0 / 255.0)
    region = dst[y0:y1, x0:x1].astype(np.float32)
    region = region * (1.0 - src_a[..., None]) + src_pm.astype(np.float32)
    dst[y0:y1, x0:x1] = np.clip(region + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ layers
def load_layers():
    tank_bg = np.asarray(Image.open(os.path.join(SPLIT, "tank_background.png")).convert("RGB"))
    tank_fg = np.asarray(Image.open(os.path.join(SPLIT, "tank_foreground.png")).convert("RGBA"))
    # cover 1080x2400: scale by height, crop sides
    scale = H / tank_bg.shape[0]
    nw = int(round(tank_bg.shape[1] * scale))
    bg_r = cv2.resize(tank_bg, (nw, H), interpolation=cv2.INTER_AREA)
    off = (nw - W) // 2
    bg = np.ascontiguousarray(bg_r[:, off:off + W])
    fg_r = cv2.resize(tank_fg, (nw, H), interpolation=cv2.INTER_AREA)
    fg_c = np.ascontiguousarray(fg_r[:, off:off + W])
    fa = fg_c[..., 3].astype(np.float32) / 255.0
    fg_pm = (fg_c[..., :3].astype(np.float32) * fa[..., None]).astype(np.float32)
    rows = np.where(fa.max(axis=1) > 0.002)[0]
    fg_roi = (int(rows.min()), int(rows.max()) + 1)
    return bg, {"pm": fg_pm[fg_roi[0]:fg_roi[1]], "a": fa[fg_roi[0]:fg_roi[1]], "roi": fg_roi}


# ------------------------------------------------------------------ water glints
class WaterFX:
    def __init__(self):
        self.LW, self.LH = 72, 160
        xs = np.linspace(0, 1, self.LW, dtype=np.float32)[None, :]
        ys = np.linspace(0, 1, self.LH, dtype=np.float32)[:, None]
        self.X = np.broadcast_to(xs, (self.LH, self.LW))
        self.Y = np.broadcast_to(ys, (self.LH, self.LW))
        rng = np.random.default_rng(17)
        # sparkles: fixed points in upper 52% of frame, twinkle rates integer -> 20 s loop
        self.sparkles = []
        for _ in range(34):
            sx = float(rng.uniform(30, W - 30))
            sy = float(rng.uniform(40, H * 0.54))
            k = int(rng.integers(3, 11))  # cycles per 20 s
            ph = float(rng.uniform(0, 2 * math.pi))
            rad = float(rng.uniform(7, 15))
            self.sparkles.append((sx, sy, k, ph, rad))
        # additive star sprites keyed by radius
        self.glow = {}
        for r in range(5, 20):
            self.glow[r] = self._make_glow(r)
        # bubble sprites
        self.bubbles = []
        for i in range(30):
            r = int(rng.choice([5, 6, 8, 9, 12, 14, 17]))
            x0 = float(rng.uniform(50, W - 50))
            amp = float(rng.uniform(8, 30))
            sway_k = int(rng.integers(2, 7))  # cycles per 20 s
            ph_x = float(rng.uniform(0, 2 * math.pi))
            rise_k = int(rng.integers(2, 6))  # whole-frame travels per 20 s
            ph_y = float(rng.uniform(0, 1))
            alpha = float(rng.uniform(110, 215))
            self.bubbles.append((x0, amp, sway_k, ph_x, r, rise_k, ph_y, alpha))
        self.bubble_sprite = {r: self._make_bubble(r) for r in [5, 6, 8, 9, 12, 14, 17]}

    @staticmethod
    def _make_glow(r):
        s = int(r * 4 + 1)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        cx = cy = (s - 1) / 2.0
        dx, dy = xx - cx, yy - cy
        dist = np.sqrt(dx * dx + dy * dy) / r
        core = np.exp(-(dist ** 2) * 7.0)
        rays = np.exp(-np.abs(dx) / (r * 0.16)) * np.exp(-np.abs(dy) / (r * 0.9)) + \
               np.exp(-np.abs(dy) / (r * 0.16)) * np.exp(-np.abs(dx) / (r * 0.9))
        intensity = np.clip(core * 0.85 + rays * 0.55 * np.exp(-(dist ** 2) * 1.4), 0, 1.0)
        rgb = np.zeros((s, s, 3), dtype=np.float32)
        rgb[..., 0] = intensity * 205
        rgb[..., 1] = intensity * 240
        rgb[..., 2] = intensity * 255
        return np.clip(rgb, 0, 255).astype(np.uint8)

    @staticmethod
    def _make_bubble(r):
        ss = 4
        size = (r * 2 + 8) * ss
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        cx = cy = (size - 1) / 2.0
        dx, dy = xx - cx, yy - cy
        dist = np.sqrt(dx * dx + dy * dy) / ss
        ring = np.exp(-((dist - r) ** 2) / (2 * (0.55 * ss) ** 2))
        fill = (dist < r - 0.4).astype(np.float32) * 0.16
        a = np.clip(np.maximum(ring * 0.95, fill), 0, 1)
        # highlight upper-left
        hx, hy = cx - r * ss * 0.35, cy - r * ss * 0.35
        hd = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2) / ss
        hl = np.exp(-(hd ** 2) / (2 * (max(1.0, r * 0.18)) ** 2)) * 0.95
        a = np.clip(np.maximum(a, hl), 0, 1)
        col = np.zeros((size, size, 3), dtype=np.float32)
        col[..., 0] = 225
        col[..., 1] = 248
        col[..., 2] = 255
        # downsample alpha & premultiplied color
        pm = col * a[..., None]
        pm_s = cv2.resize(pm, (size // ss, size // ss), interpolation=cv2.INTER_AREA)
        a_s = cv2.resize(a, (size // ss, size // ss), interpolation=cv2.INTER_AREA)
        return {"pm": pm_s.astype(np.float32), "a": a_s.astype(np.float32)}

    def shafts(self, t):
        phase = 2 * math.pi * t / DURATION
        X, Y = self.X, self.Y
        u = X + 0.42 * Y
        inten = np.zeros_like(X)
        for k in range(3):
            center = 0.20 + 0.24 * k + 0.035 * math.sin(phase + k * 1.9)
            width = 0.042 + 0.010 * k
            inten += np.exp(-((u - center) ** 2) / (2 * width ** 2)) * (0.85 - 0.12 * k)
        # shimmering caustic modulation
        caust = (0.5 + 0.5 * np.sin(X * 34 + Y * 16 + phase * 3 + 1.3 * np.sin(Y * 12 - phase * 2))) ** 3
        fade = np.clip(1.0 - Y / 0.78, 0, 1) ** 1.5
        amp = (inten * (0.72 + 0.28 * caust) + 0.10 * caust) * fade * 46.0
        lr = np.stack([amp * 0.72, amp * 0.93, amp * 1.0], axis=-1)
        full = cv2.resize(np.clip(lr, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        return full

    def add_glints(self, frame, t):
        phase = 2 * math.pi * t / DURATION
        for (sx, sy, k, ph, rad) in self.sparkles:
            pulse = math.sin(k * phase + ph)
            if pulse <= 0.05:
                continue
            p = pulse ** 4
            g = self.glow[int(rad)]
            gh, gw = g.shape[:2]
            x0, y0 = int(sx - gw / 2), int(sy - gh / 2)
            if x0 < 0 or y0 < 0 or x0 + gw > W or y0 + gh > H:
                continue
            patch = (g.astype(np.float32) * p).astype(np.uint16)
            region = frame[y0:y0 + gh, x0:x0 + gw].astype(np.uint16)
            frame[y0:y0 + gh, x0:x0 + gw] = np.clip(region + patch, 0, 255).astype(np.uint8)

    def draw_bubbles(self, frame, t):
        phase = 2 * math.pi * t / DURATION
        for (x0, amp, sway_k, ph_x, r, rise_k, ph_y, alpha) in self.bubbles:
            D = H + 2 * r + 160.0
            y = ((ph_y * D - (D * rise_k) * (t / DURATION)) % D) - (r + 80)
            x = x0 + amp * math.sin(sway_k * phase + ph_x)
            sp = self.bubble_sprite[r]
            pm = sp["pm"] * (alpha / 255.0)
            a = sp["a"] * (alpha / 255.0)
            blend_premul(frame, np.clip(pm, 0, 255).astype(np.uint8), np.clip(a * 255, 0, 255).astype(np.uint8), x - sp["a"].shape[1] / 2, y - sp["a"].shape[0] / 2)


# ------------------------------------------------------------------ UI v2
def build_ui_overlay():
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # clock
    f_big = ImageFont.truetype(FONT_BOLD, 224)
    f_date = ImageFont.truetype(FONT_REG, 48)
    cx, cy = W // 2, 220
    for off, col in [(6, (0, 0, 0, 110)), (0, (255, 255, 255, 245))]:
        d.text((cx, cy + off), "10:09", font=f_big, anchor="mm", fill=col)
    for off, col in [(3, (0, 0, 0, 120)), (0, (255, 255, 255, 225))]:
        d.text((cx, 358 + off), "Fri, 26 Dec", font=f_date, anchor="mm", fill=col)

    # app icon grid 4x3
    cols = [150, 410, 670, 930]
    rows = [1752, 1958, 2164]
    tile = 132
    palette = [
        (255, 138, 91), (76, 175, 80), (33, 150, 243), (156, 39, 176),
        (255, 193, 7), (233, 30, 99), (0, 188, 212), (121, 85, 72),
        (63, 81, 181), (139, 195, 74), (255, 87, 34), (96, 125, 139),
    ]
    labels = ["Phone", "Messages", "Camera", "Gallery", "Clock", "Settings",
              "Music", "Browser", "Notes", "Weather", "Calendar", "Pets"]
    f_lab = ImageFont.truetype(FONT_REG, 27)
    white = (255, 255, 255, 255)

    def draw_glyph(dr, kind, cx, cy):
        if kind == "phone":
            dr.rounded_rectangle([cx - 20, cy - 32, cx + 20, cy + 32], radius=9, outline=white, width=6)
            dr.line([cx - 8, cy + 22, cx + 8, cy + 22], fill=white, width=5)
        elif kind == "messages":
            dr.rounded_rectangle([cx - 30, cy - 24, cx + 30, cy + 16], radius=14, fill=white)
            dr.polygon([(cx - 16, cy + 14), (cx - 4, cy + 32), (cx + 4, cy + 14)], fill=white)
            for ox in (-14, 0, 14):
                dr.ellipse([cx + ox - 4, cy - 8, cx + ox + 4, cy], fill=(233, 30, 99))
        elif kind == "camera":
            dr.rounded_rectangle([cx - 32, cy - 20, cx + 32, cy + 24], radius=9, fill=white)
            dr.rectangle([cx - 12, cy - 30, cx + 10, cy - 18], fill=white)
            dr.ellipse([cx - 15, cy - 11, cx + 15, cy + 19], fill=(255, 193, 7))
            dr.ellipse([cx - 10, cy - 6, cx + 10, cy + 14], fill=(60, 60, 70))
        elif kind == "gallery":
            dr.rounded_rectangle([cx - 31, cy - 26, cx + 31, cy + 26], radius=8, outline=white, width=6)
            dr.polygon([(cx - 22, cy + 18), (cx - 2, cy - 8), (cx + 12, cy + 18)], fill=white)
            dr.polygon([(cx + 2, cy + 18), (cx + 14, cy + 2), (cx + 24, cy + 18)], fill=white)
            dr.ellipse([cx + 10, cy - 18, cx + 22, cy - 6], fill=white)
        elif kind == "clock":
            dr.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], outline=white, width=6)
            dr.line([cx, cy, cx, cy - 18], fill=white, width=5)
            dr.line([cx, cy, cx + 14, cy + 8], fill=white, width=5)
        elif kind == "settings":
            for ang in range(0, 360, 45):
                ra = math.radians(ang)
                dr.line([cx + math.cos(ra) * 20, cy + math.sin(ra) * 20,
                         cx + math.cos(ra) * 34, cy + math.sin(ra) * 34], fill=white, width=9)
            dr.ellipse([cx - 21, cy - 21, cx + 21, cy + 21], fill=white)
            dr.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(76, 175, 80))
        elif kind == "music":
            dr.ellipse([cx - 28, cy + 4, cx - 6, cy + 26], fill=white)
            dr.ellipse([cx + 4, cy - 6, cx + 26, cy + 16], fill=white)
            dr.line([cx - 8, cy + 14, cx - 8, cy - 24], fill=white, width=6)
            dr.line([cx + 24, cy + 4, cx + 24, cy - 32], fill=white, width=6)
            dr.line([cx - 8, cy - 24, cx + 24, cy - 32], fill=white, width=8)
        elif kind == "browser":
            dr.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], outline=white, width=6)
            dr.ellipse([cx - 14, cy - 30, cx + 14, cy + 30], outline=white, width=4)
            dr.line([cx - 30, cy, cx + 30, cy], fill=white, width=5)
        elif kind == "notes":
            dr.rounded_rectangle([cx - 24, cy - 30, cx + 24, cy + 30], radius=8, outline=white, width=6)
            for oy in (-14, 0, 14):
                dr.line([cx - 12, cy + oy, cx + 12, cy + oy], fill=white, width=5)
        elif kind == "weather":
            dr.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=white)
            for ang in range(0, 360, 45):
                ra = math.radians(ang)
                dr.line([cx + math.cos(ra) * 22, cy + math.sin(ra) * 22,
                         cx + math.cos(ra) * 32, cy + math.sin(ra) * 32], fill=white, width=6)
        elif kind == "calendar":
            dr.rounded_rectangle([cx - 28, cy - 26, cx + 28, cy + 28], radius=8, outline=white, width=6)
            dr.rectangle([cx - 28, cy - 26, cx + 28, cy - 10], fill=white)
            for ox in (-12, 0, 12):
                for oy in (2, 14):
                    dr.ellipse([cx + ox - 3, cy + oy - 3, cx + ox + 3, cy + oy + 3], fill=white)
        elif kind == "pets":
            dr.ellipse([cx - 16, cy - 4, cx + 16, cy + 28], fill=white)
            for ox, oy in [(-22, -6), (-8, -20), (8, -20), (22, -6)]:
                dr.ellipse([cx + ox - 8, cy + oy - 9, cx + ox + 8, cy + oy + 9], fill=white)

    kinds = ["phone", "messages", "camera", "gallery", "clock", "settings",
             "music", "browser", "notes", "weather", "calendar", "pets"]
    for i, (label, kind, color) in enumerate(zip(labels, kinds, palette)):
        cx = cols[i % 4]
        cy = rows[i // 4]
        # soft drop shadow
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ds = ImageDraw.Draw(sh)
        ds.rounded_rectangle([cx - tile // 2, cy - tile // 2 + 6, cx + tile // 2, cy + tile // 2 + 6],
                             radius=32, fill=(0, 0, 0, 110))
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        layer = Image.alpha_composite(layer, sh)
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([cx - tile // 2, cy - tile // 2, cx + tile // 2, cy + tile // 2],
                            radius=32, fill=color + (255,))
        # subtle gloss
        d.rounded_rectangle([cx - tile // 2 + 6, cy - tile // 2 + 6, cx + tile // 2 - 6, cy - tile // 2 + 54],
                            radius=24, fill=(255, 255, 255, 34))
        draw_glyph(d, kind, cx, cy)
        d.text((cx, cy + tile // 2 + 30), label, font=f_lab, anchor="mm", fill=(0, 0, 0, 130))
        d.text((cx, cy + tile // 2 + 27), label, font=f_lab, anchor="mm", fill=(255, 255, 255, 240))

    arr = np.asarray(layer).astype(np.float32)
    a = arr[..., 3] / 255.0
    pm = arr[..., :3] * a[..., None]
    # two ROIs: clock and grid
    rois = []
    for y0, y1 in [(60, 420), (1650, 2350)]:
        sub_a = a[y0:y1]
        rows = np.where(sub_a.max(axis=1) > 0.002)[0]
        if rows.size == 0:
            continue
        ry0, ry1 = y0 + int(rows.min()), y0 + int(rows.max()) + 1
        rois.append({"pm": pm[ry0:ry1], "a": a[ry0:ry1], "roi": (ry0, ry1)})
    return rois


def apply_rois(frame, rois):
    for r in rois:
        y0, y1 = r["roi"]
        region = frame[y0:y1].astype(np.float32)
        region = region * (1.0 - r["a"][..., None]) + r["pm"]
        frame[y0:y1] = np.clip(region + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ motion
def fish_pos(t):
    th = 2 * math.pi * t / 10.0  # 2 loops in 20 s (faster)
    x = 540 + 400 * math.sin(th)
    y = 1150 + 370 * math.sin(2 * th - 0.3)
    vx = 400 * math.cos(th)
    return x, y, vx


def turtle_pos(t):
    th = 2 * math.pi * t / 20.0  # 1 loop in 20 s (clearly slower than the fish)
    x = 540 + 300 * math.sin(th + 0.4)
    y = 1260 + 240 * math.sin(2 * th + math.pi / 2)
    vx = 300 * math.cos(th + 0.4)
    return x, y, vx


def render(version, save_posters=True):
    t0 = time.time()
    bg, fg = load_layers()
    print(f"[{version}] layers loaded {time.time()-t0:.1f}s", flush=True)
    fish = load_sprite("fish", 250)
    turtle = load_sprite("turtle", 260)
    axo = load_sprite("axolotl", 265)
    print(f"[{version}] sprites fish={fish['w']}x{fish['h']} turtle={turtle['w']}x{turtle['h']} axo={axo['w']}x{axo['h']} {time.time()-t0:.1f}s", flush=True)
    fx = WaterFX()
    ui_rois = build_ui_overlay() if version == "v2" else []
    name = f"aquarium_layered_{version}"
    out_mp4 = os.path.join(PREVIEW, name + ".mp4")
    cmd = [FFMPEG, "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    poster_frames = {3.0: None, 9.0: None, 15.0: None}

    axo_x = 864.0
    axo_bottom = 0.575 * H  # right ledge ~57% height
    fg_roi = fg["roi"]

    for i in range(NFRAMES):
        t = i / FPS
        frame = bg.copy()
        shafts = fx.shafts(t)
        frame = cv2.add(frame, shafts)
        fx.draw_bubbles(frame, t)

        # turtle (slower) then fish
        for sp, (x, y, vx) in [(turtle, turtle_pos(t)), (fish, fish_pos(t))]:
            pm, al = sprite_frame(sp, t, flip=(vx > 0))  # base sprites face left
            blend_premul(frame, pm, al, x - sp["w"] / 2, y - sp["h"] / 2)

        # foreground layer occludes characters/bubbles
        y0, y1 = fg_roi
        region = frame[y0:y1].astype(np.float32)
        region = region * (1.0 - fg["a"][..., None]) + fg["pm"]
        frame[y0:y1] = np.clip(region + 0.5, 0, 255).astype(np.uint8)

        # axolotl on right ledge, above foreground
        pm, al = sprite_frame(axo, t, flip=False)
        blend_premul(frame, pm, al, axo_x - axo["w"] / 2, axo_bottom - axo["h"])

        fx.add_glints(frame, t)
        if ui_rois:
            apply_rois(frame, ui_rois)

        proc.stdin.write(frame.tobytes())
        for pt in poster_frames:
            if poster_frames[pt] is None and i == int(pt * FPS):
                Image.fromarray(frame).save(os.path.join(PREVIEW, f"{name}_t{int(pt)}s.png"))
                poster_frames[pt] = True
        if i % 100 == 0:
            print(f"[{version}] frame {i}/{NFRAMES} {time.time()-t0:.1f}s", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exit {ret}")
    print(f"[{version}] DONE {out_mp4} in {time.time()-t0:.1f}s", flush=True)

    # quick verification: probe frames + sizes
    info = {"version": version, "file": os.path.relpath(out_mp4, ROOT).replace("\\", "/"), "w": W, "h": H, "fps": FPS, "duration_s": DURATION, "frames": NFRAMES}
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2", "both"], default="both")
    args = ap.parse_args()
    import json
    meta_path = os.path.join(OUT, "meta", "preview.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
        except Exception:
            meta = {}
    meta["frame"] = {"w": W, "h": H, "fps": FPS, "duration_s": DURATION}
    versions = ["v1", "v2"] if args.version == "both" else [args.version]
    for v in versions:
        meta[v] = render(v)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
