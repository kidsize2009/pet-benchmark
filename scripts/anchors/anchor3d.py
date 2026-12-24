"""Animal-aware anchor compositor: matte + clean + Lanczos resample + seat + composite.

Promoted from build/anchor3d.py (stage 0, 24 Dec 2026). Plates and contact points
come from animals/<id>/animal.json; no absolute paths, no hard-coded plate.
Jobs come from a JSON file (--jobs); the original build/anchor3d.py is untouched.

Usage:
  python scripts/anchors/anchor3d.py --animal mikki --jobs <jobs.json> --out <dir> [--only A,B]
"""
import argparse, json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(__file__))
import rematte as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W, H = 720, 1280
OUT = None
PLATE = {}
CONTACTS = {}

def rgb(p):
    return np.asarray(Image.open(os.path.join(ROOT, p)).convert("RGB"), dtype=np.float32)

def alpha(p):
    a = np.asarray(Image.open(os.path.join(ROOT, p)))
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 else a[..., 0]
    a = a.astype(np.float32)
    mx = float(a.max()) if a.size else 0.0
    return a / 255.0 if mx > 1.5 else a

def mask(p):
    a = alpha(p)
    return a > 0.5

def bbox(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return dict(minx=int(xs.min()), miny=int(ys.min()), maxx=int(xs.max()), maxy=int(ys.max()),
                w=int(xs.max() - xs.min() + 1), h=int(ys.max() - ys.min() + 1), area=int(m.sum()))

def dilate(m, n=1):
    r = m.copy()
    for _ in range(n):
        p = np.pad(r, 1, constant_values=False)
        r = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return r

def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]

def lanczos3(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    nz = x != 0
    out[nz] = (np.sin(np.pi * x[nz]) / (np.pi * x[nz])) * (np.sin(np.pi * x[nz] / 3) / (np.pi * x[nz] / 3))
    out[~nz] = 1.0
    out[np.abs(x) >= 3] = 0.0
    return out

def build_weights(coords, scale, src_len):
    fs = max(1.0, 1.0 / scale)
    radius = 3.0 * fs
    k = int(math.ceil(radius))
    taps = 2 * k + 1
    base = np.floor(coords).astype(np.int64) - k
    idx = base[:, None] + np.arange(taps)[None, :]
    valid = (idx >= 0) & (idx < src_len)
    w = lanczos3((coords[:, None] - idx) / fs)
    w[~valid] = 0.0
    s = w.sum(axis=1, keepdims=True)
    w = w / np.maximum(s, 1e-12)
    return idx, w

def resample_affine(src, alpha_src, Ax, Ay, Bx, By, x0, x1, y0, y1):
    """Resample premultiplied colour and alpha for output box [x0,x1)x[y0,y1).
    Returns premul (h,w,3), a (h,w), and the box. Ax/Ay are output px per source px."""
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    u = (xs - Bx) / Ax
    v = (ys - By) / Ay
    idx_x, wx = build_weights(u, Ax, W)
    idx_y, wy = build_weights(v, Ay, H)
    # source region actually used
    i_lo = max(0, int(idx_x.min())); i_hi = min(W, int(idx_x.max()) + 1)
    j_lo = max(0, int(idx_y.min())); j_hi = min(H, int(idx_y.max()) + 1)
    ix = np.clip(idx_x - i_lo, 0, max(0, i_hi - i_lo - 1))
    iy = np.clip(idx_y - j_lo, 0, max(0, j_hi - j_lo - 1))
    S = src[j_lo:j_hi, i_lo:i_hi, :]
    A = alpha_src[j_lo:j_hi, i_lo:i_hi]
    P = S * A[..., None]
    Hr = S.shape[0]; Wr = S.shape[1]
    # horizontal
    Px = np.zeros((Hr, len(xs), 3), np.float32)
    Ax_ = np.zeros((Hr, len(xs)), np.float32)
    for t in range(ix.shape[1]):
        cols = ix[:, t]
        w = wx[:, t].astype(np.float32)
        Px += P[:, cols, :] * w[None, :, None]
        Ax_ += A[:, cols] * w[None, :]
    # vertical
    Py = np.zeros((len(ys), len(xs), 3), np.float32)
    Ay_ = np.zeros((len(ys), len(xs)), np.float32)
    for t in range(iy.shape[1]):
        rows = iy[:, t]
        w = wy[:, t].astype(np.float32)
        Py += Px[rows, :, :] * w[:, None, None]
        Ay_ += Ax_[rows, :] * w[:, None]
    Ay_ = np.clip(Ay_, 0.0, 1.0)
    Py = np.clip(Py, 0.0, Ay_[..., None] * 255.0)
    return Py, Ay_, (x0, y0, x1, y1)

def shadow_stage1(nw1, place):
    if place not in CONTACTS or CONTACTS[place] is None:
        raise RuntimeError(f"place {place!r} has no contact point in the animal passport")
    cx, bottom = CONTACTS[place]
    pl = dict(cx=int(round(cx)), bottom=int(round(bottom)))
    rx = max(28, int(round(nw1 * 0.36))); ry = 12
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    d.ellipse([pl["cx"] - rx, pl["bottom"] - 3 - ry, pl["cx"] + rx, pl["bottom"] - 3 + ry], fill=255)
    im = im.filter(ImageFilter.GaussianBlur(14))
    return np.asarray(im, dtype=np.float32) / 255.0 * 0.38, pl

def affine_for(job, aid):
    d1 = json.load(open(os.path.join(ROOT, job["s1json"]), encoding="utf-8"))
    c = [x for x in d1["candidates"] if x.get("cand") == job["cand"]][0]
    box = c["rawBox"]; pl = c["placed"]
    left1 = max(0, box["minx"] - 2); top1 = max(0, box["miny"] - 2)
    right1 = min(W, box["maxx"] + 3); bottom1 = min(H, box["maxy"] + 3)
    cw1 = right1 - left1; chh1 = bottom1 - top1
    nw1, nh1, px1, py1 = pl["nw"], pl["nh"], pl["px"], pl["py"]
    sx1, sy1 = nw1 / cw1, nh1 / chh1
    sm = mask(job["s1soft"])
    bB = bbox(sm)
    leftB = max(0, bB["minx"] - 6); topB = max(0, bB["miny"] - 6)
    rightB = min(W, bB["maxx"] + 7); bottomB = min(H, bB["maxy"] + 7)
    cwB = rightB - leftB; chhB = bottomB - topB
    d3 = json.load(open(os.path.join(ROOT, job["s3b"]), encoding="utf-8")); p = d3["placed"]
    nwB, nhB, pxB, pyB = p["nw"], p["nh"], p["px"], p["py"]
    sBx, sBy = nwB / cwB, nhB / chhB
    dx, dy = job.get("dx", 0), job.get("dy", 0)
    Ax, Ay = sx1 * sBx, sy1 * sBy
    Bx = pxB + (px1 - leftB) * sBx + dx - left1 * Ax
    By = pyB + (py1 - topB) * sBy + dy - top1 * Ay
    return dict(Ax=Ax, Ay=Ay, Bx=Bx, By=By, sx1=sx1, sy1=sy1,
                sBx=sBx, sBy=sBy, pxB=pxB, pyB=pyB, leftB=leftB, topB=topB,
                dx=dx, dy=dy, nw1=nw1, nh1=nh1, cw1=cw1, chh1=chh1,
                left1=left1, top1=top1, rawBox=box)

def toy_alpha(job, gen):
    a = np.zeros((H, W), np.float32)
    cfg = job.get("toy")
    if not cfg:
        return a
    if isinstance(cfg, str):
        # legacy job names from the original Mikki regression jobs
        cfg = {
            "guard": dict(r=[150, 0], g=[0, 80], b=[0, 90], rg=[80, None], bounds=[700, 860, 100, 320], erode=1),
            "chew": dict(r=[170, None], g=[0, 75], b=[0, 80], rg=[100, None], bounds=[758, 881, 207, 541], erode=0),
        }.get(cfg)
        if not cfg:
            raise RuntimeError(f"unknown toy preset {job.get('toy')!r}")
    r, g, b = gen[..., 0].astype(np.int32), gen[..., 1].astype(np.int32), gen[..., 2].astype(np.int32)
    m = np.ones((H, W), bool)
    m &= (r > cfg["r"][0]) & (g < cfg["g"][1]) & (b < cfg["b"][1]) & (r - g > cfg["rg"][0])
    y0, y1, x0, x1 = cfg["bounds"]
    m[:y0, :] = False; m[y1:, :] = False; m[:, :x0] = False; m[:, x1:] = False
    for _ in range(int(cfg.get("erode", 0))):
        p = np.pad(m, 1, constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    a[m] = 1.0
    return a

def process_anchor(aid, job):
    gen = rgb(job["gen"])
    a0 = alpha(job["matte"])
    toy = toy_alpha(job, gen)
    a0 = np.maximum(a0, toy)
    # decontaminate edge colours: fill from the solid interior so no light/dark rim survives
    interior = a0 > 0.85
    known = interior | (toy > 0.5)
    region = a0 > 0.02
    gen_filled, _ = R.fill_nearest(gen.copy(), known, region, 5)
    gen_clean = gen.copy()
    edge = region & ~interior
    gen_clean[edge] = gen_filled[edge]
    aff = affine_for(job, aid)
    b3c = bbox(mask(job["a3c"]))
    x0 = max(0, b3c["minx"] - 14); x1 = min(W, b3c["maxx"] + 15)
    y0 = max(0, b3c["miny"] - 14); y1 = min(H, b3c["maxy"] + 20)
    premul, a_out, (ox0, oy0, ox1, oy1) = resample_affine(gen_clean, a0, aff["Ax"], aff["Ay"], aff["Bx"], aff["By"], x0, x1, y0, y1)
    plate = PLATE[job["phase"]]

    # stage-1 contact shadow, mapped with the 3b transform
    sh1, pl = shadow_stage1(aff["nw1"], job["place"])
    Asx, Asy = aff["sBx"], aff["sBy"]
    Bsx = aff["pxB"] - aff["leftB"] * Asx + aff["dx"]
    Bsy = aff["pyB"] - aff["topB"] * Asy + aff["dy"]
    shcx = Asx * pl["cx"] + Bsx; shcy = Asy * (pl["bottom"] - 3) + Bsy
    rx = max(28, int(round(aff["nw1"] * 0.36))) * Asx; ry = 12 * Asy
    sx0 = max(0, int(shcx - rx - 48)); sx1 = min(W, int(shcx + rx + 49))
    sy0 = max(0, int(shcy - ry - 48)); sy1 = min(H, int(shcy + ry + 49))
    sh_src = sh1[..., None].repeat(3, axis=2)
    _sh_unused, shA, (hx0, hy0, hx1, hy1) = resample_affine(sh_src, sh1, Asx, Asy, Bsx, Bsy, sx0, sx1, sy0, sy1)
    a_full = np.zeros((H, W), np.float32); a_full[oy0:oy1, ox0:ox1] = a_out
    sh_full = np.zeros((H, W), np.float32); sh_full[hy0:hy1, hx0:hx1] = shA
    a3c = mask(job["a3c"])

    # dog+shadow silhouette: the dog matte plus the part of the 3c silhouette the matte does not cover
    shadow_solid = a3c & ~(a_full > 0.02)
    im = Image.fromarray((shadow_solid.astype(np.uint8)) * 255).filter(ImageFilter.GaussianBlur(1.0))
    shadow_solid = np.asarray(im, dtype=np.float32) / 255.0
    a_sil = np.maximum(a_full, shadow_solid)

    # foreground colours: decontaminated dog colour, or plate*(1-shA/a) in the shadow-only area
    fg_dog = np.zeros_like(premul)
    nz = a_out > 1e-6
    fg_dog[nz] = premul[nz] / a_out[nz][:, None]
    fg_dog = np.clip(fg_dog, 0, 255.0)
    ratio = np.clip(sh_full / np.maximum(a_sil, 1e-6), 0, 1)
    fg_shadow = plate * (1 - ratio)[..., None]
    fg_full = plate.copy()
    fg_full[oy0:oy1, ox0:ox1] = fg_dog
    use_shadow = (a_full <= 0.02) & (a_sil > shadow_solid - 1e-6) & (a_sil > 0)
    fg_full[use_shadow] = fg_shadow[use_shadow]
    out = plate * (1 - a_sil)[..., None] + fg_full * a_sil[..., None]
    outside = (a_sil <= 0) & (sh_full <= 0)
    out[outside] = plate[outside]

    area = int((a_sil > 0.5).sum())
    dog_area = int((a_full > 0.5).sum())
    soft = int(((a_sil > 0) | (sh_full > 0)).sum())
    inter = int((a_sil > 0.5)[a3c].sum())
    union = int(((a_sil > 0.5) | a3c).sum())
    # 1px ring outside the silhouette
    ring = dilate(a_sil > 0.5, 1) & ~(a_sil > 0.5)
    ring_mean = float(lum(out)[ring].mean()) if ring.any() else None
    ring_plate = float(lum(plate)[ring].mean()) if ring.any() else None
    light = int((lum(out)[ring] > np.maximum(lum(plate)[ring] + 10, 0)).sum()) if ring.any() else 0
    shadow_only = (a_full <= 0.02) & (a_sil > 0.5)
    comp3c = rgb(job["anchor3c"])
    if shadow_only.any():
        sh_3d = float((lum(plate)[shadow_only] - lum(out)[shadow_only]).mean())
        sh_3c = float((lum(plate)[shadow_only] - lum(comp3c)[shadow_only]).mean())
    else:
        sh_3d = sh_3c = 0.0
    # save
    tag = aid
    Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)).save(os.path.join(OUT, tag + "_anchor.png"))
    Image.fromarray((a_sil * 255).round().astype(np.uint8)).save(os.path.join(OUT, tag + "_anchor_alpha.png"))
    Image.fromarray(((a_sil > 0.5).astype(np.uint8)) * 255).save(os.path.join(OUT, tag + "_anchor_area_mask.png"))
    Image.fromarray((sh_full * 255).round().astype(np.uint8)).save(os.path.join(OUT, tag + "_anchor_shadow_alpha.png"))
    Image.fromarray((((a_sil > 0) | (sh_full > 0)).astype(np.uint8)) * 255).save(os.path.join(OUT, tag + "_anchor_soft_mask.png"))
    meta = {
        "id": aid, "phase": job["phase"], "place": job["place"],
        "source_gen": job["gen"], "matte_source": job["matte"],
        "transform": {k: (round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v) for k, v in aff.items() if k in ("Ax","Ay","Bx","By","sBx","sBy","dx","dy","nw1","nh1","cw1","chh1")},
        "area_3d": area, "dog_area_3d": dog_area, "area_3c": int(a3c.sum()),
        "area_delta_pct": round((area - int(a3c.sum())) / int(a3c.sum()) * 100, 2),
        "soft_area": soft, "bbox": bbox(a_sil > 0.5), "dog_bbox": bbox(a_full > 0.5), "bbox_3c": b3c,
        "iou_3c": round(inter / union, 4),
        "ring_mean": None if ring_mean is None else round(ring_mean, 2),
        "ring_plate": None if ring_plate is None else round(ring_plate, 2),
        "light_fringe_px": light,
        "shadow_only_px": int(shadow_only.sum()),
        "shadow_darkening_3d": round(sh_3d, 2), "shadow_darkening_3c": round(sh_3c, 2),
        "outside_max": float(np.abs(out[outside] - plate[outside]).max()) if outside.any() else 0.0,
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(aid, "area", area, "3c", int(a3c.sum()), "dog", dog_area, "bbox", meta["bbox"], "outside", meta["outside_max"], "light", light, "shadow", sh_3d, sh_3c)
    return meta

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "animals", args.animal, "animal.json"), encoding="utf-8") as fh:
        passport = json.load(fh)
    for phase, rel in (passport.get("plates") or {}).items():
        if phase in ("morning", "day", "evening", "night", "emptyDay", "emptyNight") and rel:
            PLATE[phase] = np.asarray(Image.open(os.path.join(ROOT, rel)).convert("RGB"), dtype=np.float32)
    for name, place in (passport.get("places") or {}).items():
        CONTACTS[name] = place.get("contactPoint")
    for alias, real in (("sun", "sun"), ("cushion", "cushion"), ("window", "window"), ("windowSill", "windowSill")):
        if alias not in CONTACTS and real in CONTACTS:
            CONTACTS[alias] = CONTACTS[real]
    if "sun" not in CONTACTS:
        CONTACTS["sun"] = CONTACTS.get("sun") or (passport.get("places") or {}).get("sun", {}).get("contactPoint")
    jobs_path = os.path.join(ROOT, args.jobs) if not os.path.isabs(args.jobs) else args.jobs
    with open(jobs_path, encoding="utf-8") as fh:
        jobs = json.load(fh)
    OUT = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(OUT, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    rows = []
    for aid, job in jobs.items():
        if only and aid not in only:
            continue
        rows.append(process_anchor(aid, job))
    with open(os.path.join(OUT, "summary_anchors.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z"), "animal": args.animal, "method": "BiRefNet v2 Matting alpha from the original generation, Lanczos-resampled premultiplied colour+alpha, exact same 3b/3c transform, stage-1 contact shadow kept, outside dog+shadow = exact plate", "anchors": rows}, f, ensure_ascii=False, indent=1)

