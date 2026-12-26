"""Day room without direct sunlight, computed from bg_day.png (no generator).

The image model kept the sun patch in both takes.  The rug has only two yarns,
so every lit rug pixel can be told from its colour and given the shade colour of
the same yarn; the pile texture is kept.  Small floor spots are inpainted.
room_light.py stores the result as textures/sunmap.png = nosun / day, 1.0 = 255.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import common as C

# crop used while drawing: x = 120 + u/3, y = 980 + v/3
_P = lambda pts: np.array([(120 + u / 3, 980 + v / 3) for u, v in pts])
RUG = _P([(590, 205), (700, 165), (840, 134), (1000, 117), (1190, 114), (1300, 112), (1500, 111), (1650, 117), (1812, 131), (1812, 850),
          (1300, 790), (900, 690), (735, 560), (752, 440), (751, 380), (738, 330), (706, 285), (650, 245)])
FLOOR = [_P([(30, 200), (130, 165), (300, 185), (420, 206), (150, 222)]), _P([(200, 158), (270, 130), (268, 170)]),
         _P([(355, 100), (420, 78), (425, 98)]), _P([(630, 62), (730, 68), (720, 84), (630, 80)])]

CUSHION = _P([(-60, 260), (0, 232), (60, 219), (150, 212), (230, 207), (330, 205), (430, 205), (520, 211), (600, 232), (600, 300), (-60, 300)])
ARM = np.array([(362, 868), (380, 865), (398, 869), (414, 876), (417, 890), (408, 900), (403, 915), (400, 936), (386, 925), (372, 912), (362, 890)])
ARM_SHADE = np.array([188.0, 113.0, 72.0], np.float32)

# Ring borders of the rug in its sunlit part, traced on a 10x contrast view.
# Each line closes down to the rug centre; painted outside in: cream, brown, ...
CREAM1 = [(345, 1066), (360, 1060), (380, 1052), (400, 1047.5), (440, 1039.5), (480, 1033.5), (520, 1030), (560, 1029), (600, 1029.5),
          (640, 1030), (700, 1035), (724, 1037.5)]
SLIVER = [(475, 1043), (500, 1038.5), (520, 1036), (550, 1033.5), (570, 1032), (600, 1031.5), (640, 1032.5), (700, 1037), (724, 1039),
          (724, 1041.5), (700, 1040), (640, 1037), (600, 1037.5), (560, 1038.5), (525, 1040.5), (500, 1042)]
BROWN3 = [(362, 1086), (368, 1078), (378, 1070), (388, 1063), (400, 1058), (420, 1053), (440, 1049.5), (470, 1046), (490, 1045), (510, 1043),
          (540, 1041.5), (580, 1040), (600, 1040), (640, 1041), (680, 1043.5), (724, 1048)]
CREAM3 = [(410, 1130), (400, 1120), (397, 1114), (400, 1107), (405, 1099), (412, 1092), (420, 1087), (430, 1080), (440, 1073), (450, 1069),
          (460, 1065), (480, 1060), (500, 1057), (520, 1054.5), (560, 1051), (600, 1050), (640, 1050), (680, 1052.5), (724, 1057.5)]
BROWN4 = [(450, 1132), (437, 1122), (432, 1113), (433, 1104), (438, 1096), (445, 1090), (455, 1083), (465, 1079), (480, 1075), (495, 1073),
          (510, 1071), (525, 1067.5), (540, 1063.5), (560, 1061), (600, 1058.5), (620, 1057.5), (660, 1058), (700, 1061), (724, 1063.5)]
CREAM4 = [(495, 1130), (486, 1118), (484, 1110), (485, 1102), (490, 1095), (497, 1090), (505, 1086), (515, 1082), (525, 1078.5), (540, 1075),
          (555, 1071.5), (570, 1069.5), (590, 1067), (620, 1065.5), (640, 1065.5), (680, 1067.5), (724, 1072.5)]


def smooth_line(pts, closed: bool = False) -> np.ndarray:
    """Catmull-Rom through the traced points."""
    p = np.array(pts, np.float64)
    q = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(q) - 2):
        for s in np.linspace(0, 1, 8, endpoint=False):
            a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
            out.append(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s * s + (3 * b - a - 3 * c + d) * s ** 3))
    return np.array(out if closed else out + [p[-1]])


def ring_classes() -> np.ndarray:
    """Antialiased brown share 0..1 in the traced part of the rug."""
    k = 4
    x0, y0, x1, y1 = 340, 1010, 720, 1140
    m = np.full(((y1 - y0) * k, (x1 - x0) * k), 255, np.uint8)
    end = [(730, 1200), (500, 1200)]
    for pts, v, closed in ((CREAM1, 0, 0), (SLIVER, 255, 1), (BROWN3, 255, 0), (CREAM3, 0, 0), (BROWN4, 255, 0), (CREAM4, 0, 0)):
        line = smooth_line(pts, bool(closed))
        if not closed:
            line = np.vstack([line, end])
        cv2.fillPoly(m, [np.rint((line - (x0, y0)) * k).astype(np.int32)], v)
    out = np.ones((C.H, C.W), np.float32)
    out[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return out


def poly(pts) -> np.ndarray:
    m = np.zeros((C.H, C.W), np.uint8)
    cv2.fillPoly(m, [np.rint(pts).astype(np.int32)], 1)
    return m > 0


def field(img: np.ndarray, m: np.ndarray, s: float) -> np.ndarray:
    """Mean colour of the pixels in m around every pixel (falls back to wide)."""
    out = None
    for sig in (s * 6, s):
        w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sig)[..., None]
        v = cv2.GaussianBlur(img * m[..., None].astype(np.float32), (0, 0), sig) / np.maximum(w, 1e-6)
        k = np.clip(w / 0.02, 0, 1)
        out = v if out is None else out * (1 - k) + v * k
    return out


def build(day: np.ndarray) -> np.ndarray:
    f = day.astype(np.float32)
    g = cv2.GaussianBlur(f, (0, 0), 0.8)
    lum = g @ np.array([0.299, 0.587, 0.114], np.float32)
    rb = g[..., 0] / (g[..., 2] + 1)
    rug = poly(RUG)
    lit = rug & (lum > 158)
    k3 = np.ones((3, 3), np.uint8)
    lit = cv2.morphologyEx(cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, k3) > 0
    lit &= rug
    shade = rug & ~(cv2.dilate(lit.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    brown = np.where(lit, rb > 1.31, rb > 1.95)
    sure = (cv2.erode(lit.astype(np.uint8), k3, iterations=2) > 0) | shade
    # class of the uncertain band = class of the nearest sure pixel
    _, lab = cv2.distanceTransformWithLabels((~sure).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(sure)
    tab = np.zeros(lab.max() + 1, np.float32)
    tab[lab[ys, xs]] = brown[ys, xs]
    cls = cv2.medianBlur((tab[lab] * 255).astype(np.uint8), 5).astype(np.float32) / 255
    # the bleached rings cannot be told by colour: take them from the tracing;
    # the round centre is clean in colour
    traced = ring_classes()
    yy, xx = np.mgrid[:C.H, :C.W]
    traced = np.where((xx > 572) & (yy > 1084), np.maximum(traced, cls), traced)
    near = (cv2.dilate(lit.astype(np.uint8), k3, iterations=2) > 0) | (rug & (yy < 1070) & (cv2.dilate(lit.astype(np.uint8), k3, iterations=16) > 0))
    cls = np.where(near & (yy < 1140), traced, cls)
    w = cv2.GaussianBlur(cls, (0, 0), 0.7)[..., None]
    inner = lambda m: cv2.erode(m.astype(np.uint8), k3, iterations=2) > 0
    b_field, c_field = field(f, inner(shade & (cls > .5)), 25), field(f, inner(shade & (cls < .5)), 25)
    flat = b_field * w + c_field * (1 - w)
    # pile texture of the lit side, relative to its own surroundings
    detail = np.ones((C.H, C.W), np.float32)
    ly = f @ np.array([0.299, 0.587, 0.114], np.float32)
    for m in (sure & lit & (cls > .9), sure & lit & (cls < .1)):
        loc = field(ly[..., None].repeat(3, 2), m, 2.0)[..., 0]
        detail = np.where(m, np.clip(ly / np.maximum(loc, 1), 0.93, 1.07), detail)
    # thin leftovers of sun beside the patch: clearly brighter than their yarn in shade
    wl = np.array([0.299, 0.587, 0.114], np.float32)
    far = cv2.dilate(lit.astype(np.uint8), k3, iterations=12) > 0
    rest = rug & far & (yy < 1070) & (lum > 1.13 * np.maximum(flat @ wl, 1))
    area = (cv2.dilate((lit | rest).astype(np.uint8), k3, iterations=3) > 0) & rug
    a = cv2.GaussianBlur(area.astype(np.float32), (0, 0), 1.0) * rug
    out = f * (1 - a[..., None]) + flat * detail[..., None] * a[..., None]
    spots = np.zeros((C.H, C.W), np.uint8)
    for p in FLOOR:
        q = poly(p)
        spots |= (q & (lum > 165)).astype(np.uint8)
    spots = cv2.dilate(spots, k3, iterations=2) * (~poly(CUSHION)).astype(np.uint8)
    u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = 110, 990, 380, 1070
    hole = spots | poly(CUSHION).astype(np.uint8)  # do not smear the cushion into the floor
    fill = cv2.inpaint(u8[y0:y1, x0:x1], hole[y0:y1, x0:x1] * 255, 5, cv2.INPAINT_TELEA)
    a = cv2.GaussianBlur(spots[y0:y1, x0:x1].astype(np.float32), (0, 0), 0.8)[..., None]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + fill.astype(np.float32) * a
    # the lit spot on the arm of the armchair: one fabric, one factor
    arm = poly(ARM)
    lit_c = f[arm & (lum > 175)].mean(0)
    ys_, yl_ = float(ARM_SHADE @ wl), float(lit_c @ wl)
    k = np.clip((np.log(ly + 1) - np.log(ys_)) / (np.log(yl_) - np.log(ys_)), 0, 1.15) * arm
    # keep some of the modelling, or the arm turns into a flat patch
    k = k - 0.22 * cv2.GaussianBlur(k, (0, 0), 5) * arm
    out = out * np.power(ARM_SHADE / lit_c, k[..., None])
    return out, area, spots, cls


def main() -> None:
    day = C.load_rgb(C.PACK / "bg_day.png")
    out, area, spots, cls = build(day)
    C.save_rgb(C.BUILD / "nosun_plate.png", np.clip(np.rint(out), 0, 255).astype(np.uint8))
    C.save_gray(C.BUILD / "nosun_class.png", (cls * 255 * (area * .5 + .5)).astype(np.uint8))


if __name__ == "__main__":
    main()
