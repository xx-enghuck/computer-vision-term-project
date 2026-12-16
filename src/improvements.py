"""Optional methods outside the lecture descriptor. All image math uses NumPy.

See README.md for sources, differences from Lowe (2004) and the E1b controls.
The DoG refinement and blending functions are independent of the descriptor.
"""

import numpy as np


STEPS = ("gaussian", "trilinear", "clip")
VERSIONS = {f"v{i}": frozenset(STEPS[:i]) for i in range(len(STEPS) + 1)}
FINAL_VERSION = f"v{len(STEPS)}"
ABLATIONS = {f"no_{name}": VERSIONS[FINAL_VERSION] - {name} for name in STEPS}
VARIANTS = {**VERSIONS, **ABLATIONS}


def gaussian_weights(x, y, sigma):
    return np.exp(-(x * x + y * y) / (2 * sigma ** 2))


def interpolated_histograms(groups, angles, weights, count, bins):
    """Share each vote across the two nearest circular bin centers."""
    pos = angles * (bins / (2 * np.pi))
    lower = np.floor(pos).astype(int)
    fraction = pos - lower
    left = groups * bins + lower % bins
    right = groups * bins + (lower + 1) % bins
    hist = np.bincount(left.ravel(), (weights * (1 - fraction)).ravel(), minlength=count * bins)
    hist += np.bincount(right.ravel(), (weights * fraction).ravel(), minlength=count * bins)
    return hist.reshape(count, bins)


def trilinear_descriptor(u, v, angles, weights):
    """Distribute each sample to 2 x 2 spatial cells and 2 orientation bins."""
    count = len(angles)
    cx, cy = u / 4 + 1.5, v / 4 + 1.5
    hist = np.zeros((count * 16, 8))
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = np.floor(cx).astype(int) + dx, np.floor(cy).astype(int) + dy
            valid = (0 <= ix) & (ix < 4) & (0 <= iy) & (iy < 4)
            spatial = (1 - np.abs(cx - ix)) * (1 - np.abs(cy - iy))
            cells = np.arange(count)[:, None] * 16 + (4 * iy + ix)[valid]
            hist += interpolated_histograms(cells, angles[:, valid],
                                            weights[:, valid] * spatial[valid], count * 16, 8)
    return hist.reshape(count, 128)


def clip_and_renormalize(unit_vectors):
    clipped = np.minimum(unit_vectors, 0.2)
    return clipped / np.maximum(np.linalg.norm(clipped, axis=1, keepdims=True), 1e-12)


def refine_extrema(d, x, y, edge_ratio=10.0):
    """Reject edge-like extrema and fit a 2D quadratic at the detected scale."""
    v = d[y, x]
    dxx = d[y, x + 1] + d[y, x - 1] - 2 * v
    dyy = d[y + 1, x] + d[y - 1, x] - 2 * v
    dxy = (d[y + 1, x + 1] - d[y + 1, x - 1]
           - d[y - 1, x + 1] + d[y - 1, x - 1]) * 0.25
    det = dxx * dyy - dxy ** 2
    keep = (det > 0) & ((dxx + dyy) ** 2 < (edge_ratio + 1) ** 2 / edge_ratio * det)
    x, y = x[keep], y[keep]
    dx = (d[y, x + 1] - d[y, x - 1]) * 0.5
    dy = (d[y + 1, x] - d[y - 1, x]) * 0.5
    offset_x = (dxy[keep] * dy - dyy[keep] * dx) / det[keep]
    offset_y = (dxy[keep] * dx - dxx[keep] * dy) / det[keep]
    offset = np.column_stack((offset_x, offset_y))
    return np.column_stack((x, y)) + np.clip(offset, -0.5, 0.5), np.abs(v[keep])


def center_weight(x, y, w, h):
    """Optional earlier blend. Never used for the linear-band comparison in E6."""
    edge = 1 + np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    return edge * gaussian_weights(x - (w - 1) / 2, y - (h - 1) / 2, max(w, h) / 8)
