"""Stage 5b: split tank.jpeg into background plate + foreground RGBA layer.

Foreground = union of grounded_sam masks: ship, castle, treasure chest, plants.
Mask cleanup: keep components >=2000 px, remove tiny holes, dilate 2 px,
soft 1 px alpha edge. Background = foreground area inpainted (Telea).
Outputs under out/aquarium-proto/split/:
  tank_foreground.png (RGBA, 1530x2720), tank_background.png (RGB),
  tank_fg_mask.png (L mask), plus meta/split.json.
"""
import json, os
import cv2
import numpy as np
from PIL import Image

ROOT = r"C:\MyProjects\petmotion\tools\pet-benchmark"
OUT = os.path.join(ROOT, "out", "aquarium-proto")
SPLIT = os.path.join(OUT, "split")
GSAM = os.path.join(SPLIT, "gsam")
os.makedirs(SPLIT, exist_ok=True)

tank = np.asarray(Image.open(os.path.join(ROOT, "inputs", "aquarium", "tank.jpeg")).convert("RGB"))
H, W = tank.shape[:2]

def load_mask(name):
    m = np.asarray(Image.open(os.path.join(GSAM, name + "_2.png")).convert("L"))
    return m > 127

parts = {k: load_mask(k) for k in ["ship", "castle", "chest", "plants"]}
raw = parts["ship"] | parts["castle"] | parts["chest"] | parts["plants"]

# keep substantial connected components only
num, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), 8)
mask = np.zeros_like(raw)
kept = []
for i in range(1, num):
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area >= 2000:
        mask |= labels == i
        kept.append({
            "area": area,
            "bbox": [int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                     int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])],
        })
kept.sort(key=lambda c: -c["area"])

# fill only tiny enclosed holes (< 60 px), keep real gaps between plants/branches
inv = (~mask).astype(np.uint8)
num_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(inv, 4)
filled_holes = 0
# background component is the one touching the border
border_labels = set(lab_h[0, :]) | set(lab_h[-1, :]) | set(lab_h[:, 0]) | set(lab_h[:, -1])
for i in range(1, num_h):
    if i in border_labels:
        continue
    area = int(st_h[i, cv2.CC_STAT_AREA])
    if area < 60:
        mask |= lab_h == i
        filled_holes += 1

cover_pct = float(mask.mean() * 100)
# dilate 2 px to cover object outlines, then feather 1 px for the RGBA alpha
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask_d = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0
alpha = cv2.GaussianBlur(mask_d.astype(np.float32) * 255.0, (0, 0), 0.8)
alpha_u8 = np.clip(alpha, 0, 255).astype(np.uint8)

fg = np.dstack([tank, alpha_u8])
Image.fromarray(fg, "RGBA").save(os.path.join(SPLIT, "tank_foreground.png"))
Image.fromarray(alpha_u8, "L").save(os.path.join(SPLIT, "tank_fg_mask.png"))

# background plate: inpaint the (dilated) foreground area
margin = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2) * 255
margin = cv2.GaussianBlur(margin, (0, 0), 1.5)
inpaint_mask = (margin > 8).astype(np.uint8) * 255
bgr = cv2.cvtColor(tank, cv2.COLOR_RGB2BGR)
bg_bgr = cv2.inpaint(bgr, inpaint_mask, 7, cv2.INPAINT_TELEA)
bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
Image.fromarray(bg, "RGB").save(os.path.join(SPLIT, "tank_background.png"))

ys, xs = np.where(mask_d)
meta = {
    "source": "inputs/aquarium/tank.jpeg",
    "size": [W, H],
    "mask_source": "out/aquarium-proto/split/gsam/{ship,castle,chest,plants}_2.png (schananas/grounded_sam)",
    "coverage_pct_before_dilate": round(cover_pct, 2),
    "mask_pixels": int(mask_d.sum()),
    "filled_tiny_holes": filled_holes,
    "components_kept": kept,
    "union_bbox_xywh": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
    "union_bbox_y_pct": [round(float(ys.min() / H * 100), 1), round(float(ys.max() / H * 100), 1)],
    "files": {
        "foreground": "out/aquarium-proto/split/tank_foreground.png",
        "background": "out/aquarium-proto/split/tank_background.png",
        "mask": "out/aquarium-proto/split/tank_fg_mask.png",
    },
}
with open(os.path.join(OUT, "meta", "split.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
