"""Float box blur used by the global colour field fit (from colourfix2_common)."""
import numpy as np


def blur_f32(img, sigma=6.0):
    """Separable float blur (3 box passes) for offset fields; PIL F is unsupported."""
    if sigma <= 0:
        return np.asarray(img, np.float32)
    r = max(1, int(round(sigma / 2.0)))

    def box_axis(a, radius, axis):
        x = np.moveaxis(np.asarray(a, np.float32), axis, 0)
        pad = np.concatenate([x[:1]] * radius + [x] + [x[-1:]] * radius, axis=0)
        c = np.cumsum(pad, axis=0, dtype=np.float32)
        c = np.concatenate([np.zeros((1,) + c.shape[1:], np.float32), c], axis=0)
        out = (c[2 * radius + 1:] - c[: -(2 * radius + 1)]) / float(2 * radius + 1)
        return np.moveaxis(out, 0, axis)

    out = np.asarray(img, np.float32)
    for _ in range(3):
        out = box_axis(out, r, 0)
        out = box_axis(out, r, 1)
    return out
