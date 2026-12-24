"""Matte clean-up helpers (promoted from build/rematte.py, stage 0).

Animal-aware: plates come from animals/<id>/animal.json, never a hard-coded path.
Used by scripts/anchors/anchor3d.py and anchor_tools.py (clean/composite/check).
"""
import json, numpy as np, os
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W, H = 720, 1280
PLATE = {}

def load_plates(animal="mikki"):
    with open(os.path.join(ROOT, "animals", animal, "animal.json"), encoding="utf-8") as fh:
        passport = json.load(fh)
    PLATE.clear()
    for phase, rel in (passport.get("plates") or {}).items():
        if rel and phase in ("day", "night", "morning", "evening"):
            PLATE[phase] = np.asarray(Image.open(os.path.join(ROOT, rel)).convert("RGB"), dtype=np.float32)
    return passport

def rgb(p):
    return np.asarray(Image.open(os.path.join(ROOT, p)).convert("RGB"), dtype=np.float32)

def mask(p):
    a = np.asarray(Image.open(os.path.join(ROOT, p)))
    if a.ndim == 3:
        a = a[..., 0]
    return a > 0

def erode(m, n=1):
    r = m.copy()
    for _ in range(n):
        p = np.pad(r, 1, constant_values=False)
        r = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return r

def dilate(m, n=1):
    r = m.copy()
    for _ in range(n):
        p = np.pad(r, 1, constant_values=False)
        r = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return r

def bbox(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return dict(minx=int(xs.min()), miny=int(ys.min()), maxx=int(xs.max()), maxy=int(ys.max()),
                w=int(xs.max() - xs.min() + 1), h=int(ys.max() - ys.min() + 1), area=int(m.sum()))

def shift_arr(a, dx, dy):
    out = np.zeros_like(a)
    ys = slice(max(0, dy), H + min(0, dy))
    xs = slice(max(0, dx), W + min(0, dx))
    ys2 = slice(max(0, -dy), H + min(0, -dy))
    xs2 = slice(max(0, -dx), W + min(0, -dx))
    out[ys, xs] = a[ys2, xs2]
    return out

def fill_nearest(F, known, region, iters):
    F = F.copy()
    K = known.copy()
    for _ in range(iters):
        acc = np.zeros_like(F)
        cnt = np.zeros((H, W), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                Ks = shift_arr(K.astype(np.float32), dx, dy)
                acc += shift_arr(F, dx, dy) * Ks[..., None]
                cnt += Ks
        newpix = (~K) & region & (cnt > 0)
        F[newpix] = (acc[newpix] / cnt[newpix][..., None])
        K = K | newpix
    return F, K

def sample_bilinear(img, xs, ys):
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1); y0 = np.clip(y0, 0, H - 1)
    fx = (xs - x0)[..., None]; fy = (ys - y0)[..., None]
    a = img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
    b = img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy
    return a + b

def red_toy(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 150) & (g < 80) & (b < 90) & (r - g > 80)

def toy_mask_from_gen(gen):
    m = red_toy(gen)
    m[:700, :] = False
    m[860:, :] = False
    m[:, :100] = False
    m[:, 320:] = False
    return erode(dilate(m, 2), 1)

configs = {
    "MK-S-50a": dict(sub="anchors3", phase="day"),
    "MK-S-50b": dict(sub="anchors3", phase="day"),
    "MK-S-59b": dict(sub="anchors3", phase="night"),
    "MK-S-60": dict(sub="anchors3", phase="day"),
    "MK-S-57": dict(sub="anchors3b", phase="day"),
    "MK-S-58": dict(sub="anchors3b", phase="night"),
    "MK-S-61": dict(sub="anchors3b", phase="day", dx=9),
    "MK-S-62": dict(sub="anchors3b", phase="day", dy=10, toy=True),
    "MK-S-63b": dict(sub="anchors3b", phase="day", dy=10),
}

def matte(img, plate, dog, soft, dx=0, dy=0, toyM=None, toyF=None, force_edge=False):
    interior = erode(dog, 3)
    F = img.copy()
    excl = toyM if toyM is not None else np.zeros((H, W), bool)
    F, _ = fill_nearest(F, interior, dog & ~excl, 4)
    if toyM is not None:
        F[toyM] = toyF[toyM]
        tInt = erode(toyM, 2)
        F2, _ = fill_nearest(F, tInt, toyM, 3)
        F[toyM] = F2[toyM]
    e1 = erode(dog, 1); e2 = erode(dog, 2)
    alpha = np.zeros((H, W), np.float32)
    alpha[dog & ~e1] = 0.60
    alpha[e1 & ~e2] = 0.82
    alpha[e2] = 1.0
    if toyM is not None:
        alpha[toyM] = 1.0
    shReg = soft & ~dilate(dog, 3)
    ratio = np.clip(1.0 - img / np.maximum(plate, 1), 0, 1)
    shA = ratio.max(axis=2) * shReg
    shA, _ = fill_nearest(shA[..., None], shReg, dilate(dog, 3), 3)
    shA = shA[..., 0]
    shA[dog] = 0.0
    dogM = dog
    if dx or dy:
        F = shift_arr(F, dx, dy)
        alpha = shift_arr(alpha, dx, dy)
        shA = shift_arr(shA, dx, dy)
        dogM = shift_arr(dog, dx, dy)
    out = plate * (1 - shA)[..., None]
    out = out * (1 - alpha)[..., None] + F * alpha[..., None]
    if force_edge:
        edge = dogM[:, -1:]
        out[:, -1:, :] = np.where(edge[..., None], F[:, -1:, :], plate[:, -1:, :])
        alpha[:, -1:] = np.where(edge, 1.0, alpha[:, -1:])
    outsideM = (alpha <= 0) & (shA <= 0)
    out[outsideM] = plate[outsideM]
    return out, alpha, shA, dogM

def process(aid, cfg, save_dir=None, tag=None):
    if not PLATE:
        load_plates(cfg.get("animal", "mikki"))
    if cfg.get("plate"):
        plate = rgb(cfg["plate"])
    else:
        plate = PLATE[cfg["phase"]]
    sub, phase = cfg["sub"], cfg["phase"]
    tag = tag or aid
    base = os.path.join("out", "loops-20", sub, aid + "_anchor")
    img = rgb(base + ".png")
    sm = mask(base + "_soft_mask.png")
    am = mask(base + "_area_mask.png")
    dog = am.copy()
    toyF = None
    toyM = None
    if cfg.get("toy"):
        gen = rgb("out/loops-20/anchors_work/generated/day_guard_toy_v2.png")
        tm = toy_mask_from_gen(gen)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        s = (359 / 517) * 0.78
        sy = (168 / 244) * 0.78
        xg = (xs - 75) / 0.78 + 34 - 40
        xg = xg / (359 / 517) + 131
        yg = (ys - 966) / 0.78 + 926 - 932
        yg = yg / (168 / 244) + 559
        toyM = sample_bilinear(tm.astype(np.float32)[..., None], xg, yg)[..., 0] > 0.5
        toyF = sample_bilinear(gen, xg, yg)
        toyM = toyM & (xs > 60) & (xs < 380) & (ys > 1000) & (ys < 1130)
        dog = dog | toyM
    # colour: interior stable, bands filled from interior
    dx = cfg.get("dx", 0); dy = cfg.get("dy", 0)
    out, alpha, shA, dogM = matte(img, plate, dog, sm, dx=dx, dy=dy, toyM=toyM, toyF=toyF, force_edge=(aid == "MK-S-61"))
    res = dict(id=tag, src=base + ".png", phase=phase,
               area_before=int(am.sum()), area_after=int((alpha > 0.5).sum()),
               dog_before=int(am.sum()), dog_after=int((alpha > 0.5).sum()),
               soft_before=int(sm.sum()), soft_after=int(((alpha > 0) | (shA > 0)).sum()),
               bbox_before=bbox(am), bbox_after=bbox(alpha > 0.5),
               dx=dx, dy=dy, toy=bool(cfg.get("toy")))
    # halo metrics: outside ring 1px luma vs plate, band luma
    ring = dilate(dogM, 1) & ~dogM
    lum = lambda x: 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    plateL = lum(plate); outL = lum(out)
    res["ring_luma_after"] = float(outL[ring].mean()) if ring.any() else None
    res["ring_plate_luma"] = float(plateL[ring].mean()) if ring.any() else None
    res["band_luma_after"] = float(outL[dogM & ~erode(dogM, 2)].mean())
    res["interior_luma_after"] = float(outL[erode(dogM, 4)].mean())
    res["ring_max_after"] = float(outL[ring].max()) if ring.any() else None
    outsideM = (alpha <= 0) & (shA <= 0)
    res["plate_exact_outside"] = float(np.abs(out[outsideM] - plate[outsideM]).max()) if outsideM.any() else 0
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)).save(os.path.join(save_dir, tag + "_anchor.png"))
        Image.fromarray(((alpha > 0) | (shA > 0)).astype(np.uint8) * 255).save(os.path.join(save_dir, tag + "_anchor_soft_mask.png"))
        Image.fromarray((alpha > 0.5).astype(np.uint8) * 255).save(os.path.join(save_dir, tag + "_anchor_area_mask.png"))
        Image.fromarray((alpha * 255).round().astype(np.uint8)).save(os.path.join(save_dir, tag + "_anchor_alpha.png"))
        Image.fromarray((shA * 255).round().astype(np.uint8)).save(os.path.join(save_dir, tag + "_anchor_shadow_alpha.png"))
        with open(os.path.join(save_dir, tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    return res

if __name__ == "__main__":
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for aid, cfg in configs.items():
        if only and aid != only:
            continue
        r = process(aid, cfg, save_dir=os.path.join("build", "test3c"))
        print(json.dumps(r, ensure_ascii=True))
