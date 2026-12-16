"""Section 2.2: a NumPy panorama pipeline. Pillow is used for I/O and color conversion.

    python3 src/pipeline.py --save-alpha
    python3 src/pipeline.py data/frames/set1_frames --detector sift --reference 1
    python3 src/pipeline.py data/frames/set2_frames --detector harris

Points are (x, y) at integer pixel centres. H maps column vectors from source
to destination. In particular, pairwise[i] maps frame i to frame i + 1.
The lecture descriptor (v0) and full-overlap linear blend are the defaults.
Optional alpha_NNN.png is the previous panorama's weight at blend step NNN.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import improvements as extra
from layout import ROOT, FRAMES


def gray_float(gray):
    """Accept a grayscale uint8 image or floating point intensities in [0, 1]."""
    gray = np.asarray(gray)
    if gray.ndim != 2:
        raise ValueError("Expected a grayscale image")
    image = gray.astype(np.float32, copy=False)
    return image / 255.0 if gray.dtype == np.uint8 or image.max() > 1 else image


def gaussian_blur(image, sigma):
    """Convolve with the two separable 1-D Gaussian kernels, reflecting at edges."""
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    result = np.asarray(image, dtype=np.float32)
    for axis in (0, 1):
        rows = result if axis == 0 else result.T
        padded = np.pad(rows, ((radius, radius), (0, 0)), mode="reflect")
        filtered = np.zeros_like(rows)
        for offset, weight in enumerate(kernel):
            filtered += weight * padded[offset:offset + len(rows)]
        result = filtered if axis == 0 else filtered.T
    return result


def gradients(image):
    gx, gy = np.zeros_like(image), np.zeros_like(image)
    gx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) * 0.5
    gy[1:-1] = (image[2:] - image[:-2]) * 0.5
    return gx, gy


@dataclass
class Level:
    """Coordinates and sigma are in this Gaussian level's pixels."""
    image: np.ndarray
    xy: np.ndarray
    scores: np.ndarray
    sigma: float
    pixel_size: int  # one octave pixel in units of original pixels


def harris_detector(gray, k=0.04, threshold=0.002, radius=3):
    """R = det(M) - k trace(M)^2, followed by spatial non-maximum suppression."""
    image = gaussian_blur(gray_float(gray), 1.0)
    gx, gy = gradients(image)
    xx, xy, yy = (gaussian_blur(t, 1.5) for t in (gx * gx, gx * gy, gy * gy))
    response = xx * yy - xy * xy - k * (xx + yy) ** 2
    h, w = image.shape
    y, x = np.nonzero(response > threshold * max(0.0, response.max()))
    inside = (x >= radius) & (x < w - radius) & (y >= radius) & (y < h - radius)
    x, y = x[inside], y[inside]
    scores = response[y, x]
    keep = np.ones(len(x), dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy or dx:
                keep &= scores > response[y + dy, x + dx]
    return [Level(image, np.column_stack((x[keep], y[keep])), scores[keep], 1.6, 1)]


def gaussian_octaves(gray, octaves=4, intervals=3, sigma0=1.6):
    """Build S+3 Gaussian images in each octave. Level S doubles the base sigma."""
    if octaves < 2 or intervals < 1:
        raise ValueError("Use at least two octaves and one interval")
    base = gaussian_blur(gray_float(gray), np.sqrt(sigma0 ** 2 - 0.5 ** 2))
    sigmas = sigma0 * 2.0 ** (np.arange(intervals + 3) / intervals)
    for octave in range(octaves):
        levels = [base]
        for previous, current in zip(sigmas, sigmas[1:]):
            # Variances, not standard deviations, add under Gaussian convolution.
            levels.append(gaussian_blur(levels[-1], np.sqrt(current ** 2 - previous ** 2)))
        yield 2 ** octave, levels, sigmas
        base = levels[intervals][::2, ::2].copy()
        if min(base.shape) < 16 and octave >= 1:
            break


def dog_extrema(dogs, s, contrast, refine=False):
    """Compare each candidate with all 26 other voxels of its 3x3x3 cube."""
    d = dogs[s]
    y, x = np.nonzero(np.abs(d[1:-1, 1:-1]) > contrast)
    x, y = x + 1, y + 1
    v = d[y, x]
    maxima = np.ones(len(v), dtype=bool)
    minima = np.ones(len(v), dtype=bool)
    for ds in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (ds, dy, dx) == (0, 0, 0):
                    continue
                neighbor = dogs[s + ds][y + dy, x + dx]
                maxima &= v > neighbor
                minima &= v < neighbor
    keep = maxima | minima
    x, y, v = x[keep], y[keep], v[keep]

    if refine:
        return extra.refine_extrema(d, x, y)
    return np.column_stack((x, y)), np.abs(v)


def sift_detector(gray, octaves=4, intervals=3, contrast=0.01, refine=False):
    levels = []
    for pixel_size, gaussians, sigmas in gaussian_octaves(gray, octaves, intervals):
        dogs = [b - a for a, b in zip(gaussians, gaussians[1:])]
        for s in range(1, intervals + 1):
            xy, scores = dog_extrema(dogs, s, contrast, refine)
            if len(xy):
                levels.append(Level(gaussians[s], xy, scores, float(sigmas[s]), pixel_size))
    return levels


def bilinear(image, x, y):
    """Sample inside a grayscale or multi-channel image, including its last row/column."""
    h, w = image.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = (1 - fx) * image[y0, x0] + fx * image[y0, x1]
    bottom = (1 - fx) * image[y1, x0] + fx * image[y1, x1]
    return (1 - fy) * top + fy * bottom


def angle_histograms(groups, angles, weights, count, bins):
    """Hard assignment to the nearest circular bin, with magnitude as the vote."""
    index = np.floor(angles * (bins / (2 * np.pi)) + 0.5).astype(int) % bins
    ids = groups * bins + index
    return np.bincount(ids.ravel(), weights.ravel(), minlength=count * bins).reshape(count, bins)


# Lecture 6, slides 86-91. A fixed 16 x 16 grid in the selected Gaussian level.
V, U = np.mgrid[:16, :16].reshape(2, -1).astype(np.float32) - 7.5
CELL = ((V + 7.5) // 4 * 4 + (U + 7.5) // 4).astype(int)


def dominant_orientation(grad, xy, sigma, options=frozenset()):
    """The peak of the 36-bin histogram gives one angle per keypoint."""
    x, y = xy[:, 0, None] + U, xy[:, 1, None] + V
    gx, gy = bilinear(grad, x, y).transpose(2, 0, 1)
    votes = np.hypot(gx, gy)
    if "gaussian" in options:
        votes *= extra.gaussian_weights(U, V, 1.5 * sigma)
    rows = np.arange(len(xy))[:, None]
    hist = angle_histograms(rows, np.arctan2(gy, gx), votes, len(xy), 36)
    return (hist.argmax(axis=1) * (2 * np.pi / 36)).astype(np.float32)


def sift_descriptor(grad, xy, sigma, variant="v0"):
    """Rotate the sampling grid and express each gradient in that local frame."""
    options = extra.VARIANTS[variant]
    theta = dominant_orientation(grad, xy, sigma, options)[:, None]
    cos, sin = np.cos(theta), np.sin(theta)
    x = xy[:, 0, None] + cos * U - sin * V
    y = xy[:, 1, None] + sin * U + cos * V
    gx, gy = bilinear(grad, x, y).transpose(2, 0, 1)
    angles = np.arctan2(gy, gx) - theta
    votes = np.hypot(gx, gy)
    if "gaussian" in options:
        votes *= extra.gaussian_weights(U, V, 8.0)
    if "trilinear" in options:
        desc = extra.trilinear_descriptor(U, V, angles, votes)
    else:
        groups = np.arange(len(xy))[:, None] * 16 + CELL
        hist = angle_histograms(groups, angles, votes, len(xy) * 16, 8)
        desc = hist.reshape(len(xy), 128)
    desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if "clip" in options:
        desc = extra.clip_and_renormalize(desc)
    return desc.astype(np.float32)


def describe(levels, max_features=2500, variant="v0"):
    """Keep strong points whose full rotated window fits inside their level."""
    candidates = []
    for i, level in enumerate(levels):
        h, w = level.image.shape
        margin = int(np.ceil(7.5 * np.sqrt(2))) + 1
        x, y = level.xy.T
        valid = (x >= margin) & (x < w - margin) & (y >= margin) & (y < h - margin)
        candidates.extend((level.scores[j], i, j) for j in np.flatnonzero(valid))
    selected = [[] for _ in levels]
    for _, i, j in sorted(candidates, reverse=True)[:max_features]:
        selected[i].append(j)

    points, descriptors = [], []
    for level, ids in zip(levels, selected):
        if not ids:
            continue
        grad = np.stack(gradients(level.image), axis=-1)
        for start in range(0, len(ids), 256):
            xy = level.xy[ids[start:start + 256]]
            desc = sift_descriptor(grad, xy, level.sigma, variant)
            valid = np.any(desc, axis=1)
            points.append(xy[valid] * level.pixel_size)
            descriptors.append(desc[valid])
    if not points:
        return np.empty((0, 2)), np.empty((0, 128), dtype=np.float32)
    return np.vstack(points).astype(np.float64), np.vstack(descriptors)


def my_sift(gray, max_features=2500, octaves=4, intervals=3, contrast=0.01,
            variant="v0", refine=False):
    """Return (xy, descriptors) in the format used by test_pairs.py."""
    return describe(sift_detector(gray, octaves, intervals, contrast, refine), max_features, variant)


def my_harris(gray, max_features=2500, variant="v0"):
    return describe(harris_detector(gray), max_features, variant)


def my_ratio_test(desc_a, desc_b, ratio=0.8):
    """One-way nearest neighbours. Compare squared Euclidean distances in blocks."""
    if ratio is not None and not 0 < ratio < 1:
        raise ValueError("The ratio must be strictly between 0 and 1")
    if len(desc_a) == 0 or len(desc_b) < (1 if ratio is None else 2):
        return np.empty((0, 2), dtype=int)
    b = np.asarray(desc_b, dtype=np.float64)
    b2 = np.sum(b * b, axis=1)
    result = []
    for start in range(0, len(desc_a), 256):
        a = np.asarray(desc_a[start:start + 256], dtype=np.float64)
        d2 = np.sum(a * a, axis=1)[:, None] + b2 - 2 * (a @ b.T)
        np.maximum(d2, 0, out=d2)
        if ratio is None:
            result.append(np.column_stack((np.arange(len(a)) + start, d2.argmin(axis=1))))
            continue
        best, second = np.argpartition(d2, 1, axis=1)[:, :2].T
        i = np.arange(len(a))
        keep = d2[i, best] < ratio ** 2 * d2[i, second]
        result.append(np.column_stack((i[keep] + start, best[keep])))
    return np.vstack(result)


def project(H, xy):
    """Map an (N, 2) array by a homography, with invalid points at infinity."""
    p = xy @ H[:, :2].T + H[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2, None]


def normalize_points(xy):
    center = xy.mean(axis=0)
    mean_distance = np.linalg.norm(xy - center, axis=1).mean()
    if mean_distance < 1e-12:
        raise ValueError("Coincident points")
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]],
                  [0, 0, 1]])
    return (xy - center) * scale, T


def dlt(src, dst, normalize=True):
    """Lecture 7, slides 39–41. E3 switches coordinate normalization on/off."""
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if len(src) < 4 or src.shape != dst.shape or src.shape[1:] != (2,):
        raise ValueError("DLT needs at least four corresponding 2D points")
    a, Ta = normalize_points(src) if normalize else (src, np.eye(3))
    b, Tb = normalize_points(dst) if normalize else (dst, np.eye(3))
    p = np.column_stack((a, np.ones(len(a))))
    A = np.zeros((2 * len(a), 9))
    A[0::2, :3], A[1::2, 3:6] = p, p
    A[0::2, 6:] = -b[:, 0, None] * p
    A[1::2, 6:] = -b[:, 1, None] * p
    # The minimal 8x9 system needs V's ninth vector, absent from an economy SVD.
    _, singular, vt = np.linalg.svd(A, full_matrices=len(a) == 4)
    Hn = vt[-1].reshape(3, 3)
    tol = np.finfo(float).eps * max(A.shape) * singular[0]
    if singular[7] <= tol or np.linalg.matrix_rank(Hn) < 3:
        raise ValueError("Degenerate homography sample")
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def normalized_dlt(src, dst):
    return dlt(src, dst, normalize=True)


def reprojection_errors(H, src, dst):
    return np.linalg.norm(project(H, src) - dst, axis=1)


@dataclass
class RansacResult:
    H: np.ndarray
    mask: np.ndarray
    sample_H: np.ndarray
    sample_mask: np.ndarray
    trials: int
    winning_trial: int


def fit_ransac(src, dst, threshold=3.0, seed=0, max_trials=5000, *,
               normalize=True, refit=True, adaptive=True):
    """Save both the four-point model and its optional all-inlier DLT refit."""
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if len(src) < 4 or src.shape != dst.shape or src.shape[1:] != (2,):
        raise ValueError("RANSAC needs at least four matches")
    if max_trials < 1 or not 0 < threshold < np.inf:
        raise ValueError("RANSAC needs a positive trial count and distance threshold")
    rng = np.random.default_rng(seed)
    best, best_score = None, (0, -np.inf)
    trials, limit = 0, max_trials
    while trials < limit:
        trials += 1
        ids = rng.choice(len(src), size=4, replace=False)
        try:
            H = dlt(src[ids], dst[ids], normalize)
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = reprojection_errors(H, src, dst)
        mask = errors <= threshold
        n = int(mask.sum())
        score = (n, -errors[mask].sum())
        if n >= 4 and score > best_score:
            best, best_score = mask, score
            best_H, winning_trial = H, trials
            if not adaptive:
                continue
            # Adaptive trial count for a 99.9% chance of one all-inlier sample.
            success = np.prod((n - np.arange(4)) / (len(src) - np.arange(4)))
            needed = 1 if n == len(src) else np.log(0.001) / np.log1p(-success)
            limit = min(limit, max(32, int(np.ceil(needed))))
    if best is None:
        raise ValueError("RANSAC found no non-degenerate homography")

    H = dlt(src[best], dst[best], normalize) if refit else best_H
    mask = reprojection_errors(H, src, dst) <= threshold
    if mask.sum() < 4:
        raise ValueError("Fewer than four inliers after homography refinement")
    return RansacResult(H, mask, best_H, best, trials, winning_trial)


def ransac_homography(src, dst, threshold=3.0, seed=0, max_trials=5000, **options):
    result = fit_ransac(src, dst, threshold, seed, max_trials, **options)
    return result.H, result.mask


def chain_homographies(pairwise, reference):
    """Compose maps i -> i+1 on the left of the reference, inverses on the right."""
    if not 0 <= reference <= len(pairwise):
        raise ValueError("Reference must be a zero-based frame index")
    transforms = [None] * (len(pairwise) + 1)
    transforms[reference] = np.eye(3)
    for i in range(reference - 1, -1, -1):
        transforms[i] = transforms[i + 1] @ pairwise[i]
    for i in range(reference + 1, len(transforms)):
        transforms[i] = transforms[i - 1] @ np.linalg.inv(pairwise[i - 1])
    return transforms


def image_corners(image):
    h, w = image.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)


def panorama_canvas(images, transforms):
    """Translate the union of the projected rectangles to nonnegative coordinates."""
    corners = []
    for image, H in zip(images, transforms):
        xy = image_corners(image)
        z = xy @ H[2, :2] + H[2, 2]
        if z.min() <= 0 <= z.max():
            raise ValueError("A frame crosses the projective horizon. Check the matches or reference.")
        corners.append(project(H, xy))
    points = np.vstack(corners)
    lo = np.floor(points.min(axis=0) + 1e-8)
    hi = np.ceil(points.max(axis=0) - 1e-8)
    width, height = map(int, hi - lo + 1)
    if width * height > 40_000_000:
        raise ValueError(f"Excessive canvas ({width} x {height}). Check homographies or reference.")
    shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    return (height, width), [shift @ H for H in transforms]


def inverse_warp(image, H, shape, interpolation="bilinear", *, center=False):
    """Visit every destination pixel, then sample the source with H inverse."""
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("Expected nearest or bilinear interpolation")
    h, w = image.shape[:2]
    warped = np.zeros((*shape, 3), np.float32)
    weight = np.zeros(shape, np.float32)
    inverse = np.linalg.inv(H)
    bounds = project(H, image_corners(image))
    left, top = np.maximum(0, np.floor(bounds.min(axis=0)).astype(int))
    right, bottom = np.minimum(shape[::-1], np.ceil(bounds.max(axis=0)).astype(int) + 1)
    for start in range(top, bottom, 96):
        # Row batches bound the working memory even on a large panorama.
        v, u = np.mgrid[start:min(start + 96, bottom), left:right].reshape(2, -1)
        x, y = project(inverse, np.column_stack((u, v))).T
        valid = (x >= -1e-8) & (y >= -1e-8) & (x <= w - 1 + 1e-8) & (y <= h - 1 + 1e-8)
        x, y = np.clip(x[valid], 0, w - 1), np.clip(y[valid], 0, h - 1)
        dest = (v[valid], u[valid])
        if interpolation == "nearest":
            warped[dest] = image[np.rint(y).astype(int), np.rint(x).astype(int)]
        else:
            warped[dest] = bilinear(image, x, y)
        weight[dest] = extra.center_weight(x, y, w, h) if center else 1.0
    return warped, weight


def forward_warp(image, H, shape, interpolation="nearest", *, center=False):
    """Forward scatter. Normalize by deposited mass even when source pixels collide."""
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("Expected nearest or bilinear interpolation")
    h, w = image.shape[:2]
    warped = np.zeros((*shape, 3), np.float32)
    mass = np.zeros(shape, np.float32)
    weight = np.zeros(shape, np.float32)
    offsets = [(0, 0)] if interpolation == "nearest" else [(0, 0), (1, 0), (0, 1), (1, 1)]
    for start in range(0, h, 96):
        y, x = np.mgrid[start:min(start + 96, h), :w].reshape(2, -1)
        uv = project(H, np.column_stack((x, y)))
        base = (np.rint(uv) if interpolation == "nearest" else np.floor(uv)).astype(int)
        for dx, dy in offsets:
            u, v = base[:, 0] + dx, base[:, 1] + dy
            valid = (u >= 0) & (v >= 0) & (u < shape[1]) & (v < shape[0])
            if interpolation == "bilinear":
                # Splat to four neighbors with weights proportional to opposite areas.
                coeff = (1 - abs(uv[:, 0] - u)) * (1 - abs(uv[:, 1] - v))
                valid &= coeff > 0
                amount = coeff[valid]
            else:
                amount = np.ones(valid.sum(), np.float32)
            dest = (v[valid], u[valid])
            sx, sy = x[valid], y[valid]
            np.add.at(warped, dest, amount[:, None] * image[sy, sx])
            np.add.at(mass, dest, amount)
            if center:
                np.add.at(weight, dest, amount * extra.center_weight(sx, sy, w, h))
    covered = mass > 0
    mass[~covered] = 1
    warped /= mass[..., None]
    weight = weight / mass if center else covered.astype(np.float32)
    return warped, weight


def linear_alpha(old, new, band=None, from_right=True):
    """Weight of the old image. The transition is centered on each overlap row."""
    if band is not None and band < 0:
        raise ValueError("Band width must be nonnegative or None (full overlap)")
    overlap = old & new
    alpha = old.astype(np.float32)
    width = old.shape[1]
    left = overlap.argmax(axis=1)
    right = width - 1 - overlap[:, ::-1].argmax(axis=1)
    y, x = np.nonzero(overlap)
    middle = (left[y] + right[y]) / 2.0
    distance = (x - middle) * (1 if from_right else -1)
    if band == 0:
        alpha[y, x] = distance < 0
    else:
        span = right[y] - left[y]
        if band is not None:
            span = np.minimum(span, band)
        alpha[y, x] = np.clip(0.5 - distance / np.maximum(span, 1), 0, 1)
    return alpha


def alpha_blend(panorama, total, layer, weight, *, band=None, from_right=True, center=False):
    """Merge in place. Coverage is independent of RGB, including true black pixels."""
    if center:
        alpha = np.divide(total, total + weight, out=np.zeros_like(total), where=(total + weight) > 0)
    else:
        alpha = linear_alpha(total > 0, weight > 0, band, from_right)
    panorama += (1 - alpha[..., None]) * (layer - panorama)
    total += weight
    return alpha


def to_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def warped_layers(images, transforms, shape, warp, interpolation=None, center=False):
    """Yield each projected layer, its valid weights and its horizontal direction."""
    if interpolation is None:
        interpolation = "nearest" if warp is forward_warp else "bilinear"
    previous_x = None
    for image, H in zip(images, transforms):
        layer, weight = warp(image, H, shape, interpolation, center=center)
        current_x = project(H, image_corners(image).mean(axis=0, keepdims=True))[0, 0]
        yield layer, weight, previous_x is None or current_x >= previous_x
        previous_x = current_x


def render_panorama(images, transforms, shape, warp, alpha_dir=None, *,
                    interpolation=None, band=None, center=False):
    panorama = np.zeros((*shape, 3), np.float32)
    total = np.zeros(shape, np.float32)
    layers = warped_layers(images, transforms, shape, warp, interpolation, center)
    for i, (layer, weight, from_right) in enumerate(layers):
        alpha = alpha_blend(panorama, total, layer, weight, band=band, center=center,
                            from_right=from_right)
        if alpha_dir is not None and i > 0:
            Image.fromarray(to_uint8(255 * alpha)).save(alpha_dir / f"alpha_{i:03d}.png")
    return to_uint8(panorama), total > 0


def matched_points(a, b, ratio):
    xy_a, da = a
    xy_b, db = b
    matches = my_ratio_test(da, db, ratio)
    return xy_a[matches[:, 0]], xy_b[matches[:, 1]]


def estimate_pairs(features, ratio, threshold, seed, **options):
    pairwise, report = [], []
    for i, (a, b) in enumerate(zip(features, features[1:])):
        src, dst = matched_points(a, b, ratio)
        try:
            fit = fit_ransac(src, dst, threshold, seed + i, **options)
        except ValueError as exc:
            raise ValueError(f"Pair {i} -> {i + 1} ({len(src)} matches): {exc}") from exc
        H, mask = fit.H, fit.mask
        errors = reprojection_errors(H, src[mask], dst[mask])
        n = int(mask.sum())
        median = float(np.median(errors))
        print(f"  {i} -> {i + 1}: {n}/{len(src)} inliers, median error {median:.2f} px")
        pairwise.append(H)
        report.append({
            "from": i, "to": i + 1, "matches": len(src), "inliers": n,
            "trials": fit.trials, "winning_trial": fit.winning_trial,
            "inlier_fraction": n / len(src), "median_inlier_error_px": median,
            "inlier_rmse_px": float(np.sqrt(np.mean(errors ** 2))), "H": H.tolist(),
        })
    return pairwise, report


def frame_paths(folder):
    folder = Path(folder)
    paths = [p for p in folder.glob("frame_*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
             and p.stem[6:].isdigit()]
    if len(paths) < 2:
        raise ValueError(f"{folder}: need at least two numbered frame images")
    if len({int(p.stem[6:]) for p in paths}) != len(paths):
        raise ValueError(f"{folder}: duplicate frame numbers, check for mixed image formats")
    return sorted(paths, key=lambda p: int(p.stem[6:]))


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def to_gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"))


def run_pipeline(folder, detector, args):
    paths = frame_paths(folder)
    reference = (len(paths) - 1) // 2 if args.reference is None else args.reference
    if not 0 <= reference < len(paths):
        raise ValueError(f"{folder}: reference must be in [0, {len(paths) - 1}]")
    print(f"{folder.name} / {detector}: reference = {paths[reference].name}", flush=True)
    images, features = [], []
    for path in paths:
        images.append(read_rgb(path))
        gray = to_gray(images[-1])
        if detector == "sift":
            features.append(my_sift(gray, args.max_features, variant=args.variant,
                                    refine=args.refine_detector))
        else:
            features.append(my_harris(gray, args.max_features, variant=args.variant))

    geometry = dict(normalize=not args.no_normalize, refit=not args.no_refit,
                    adaptive=args.trials is None, max_trials=args.trials or 5000)
    pairwise, pairs = estimate_pairs(features, args.ratio, args.threshold, args.seed, **geometry)
    to_reference = chain_homographies(pairwise, reference)
    shape, to_canvas = panorama_canvas(images, to_reference)
    out = args.out / folder.name.removesuffix("_frames") / detector / args.variant
    out.mkdir(parents=True, exist_ok=True)
    blend = dict(band=args.band, center=args.center_weight)
    inverse, covered = render_panorama(images, to_canvas, shape, inverse_warp,
                                       out if args.save_alpha else None, **blend)
    forward, hit = render_panorama(images, to_canvas, shape, forward_warp, **blend)
    Image.fromarray(inverse).save(out / "panorama_inverse.png")
    Image.fromarray(forward).save(out / "panorama_forward.png")
    holes = int(np.count_nonzero(covered & ~hit))
    report = {
        "frames": [p.name for p in paths], "reference": reference, "detector": detector,
        "descriptor": "SIFT", "features": [len(xy) for xy, _ in features],
        "variant": args.variant, "refine_detector": detector == "sift" and args.refine_detector,
        "ransac": geometry, "blend": blend,
        "max_features": args.max_features, "ratio": args.ratio,
        "ransac_threshold_px": args.threshold, "seed": args.seed, "pairs": pairs,
        "to_reference": [H.tolist() for H in to_reference],
        "to_canvas": [H.tolist() for H in to_canvas],
        "canvas_wh": list(shape[::-1]), "inverse_pixels": int(covered.sum()),
        "forward_pixels": int(hit.sum()), "forward_holes_inside_inverse": holes,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    print(f"  {shape[1]} x {shape[0]}, forward holes: {holes:,} -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Stitch adjacent frames with NumPy.")
    parser.add_argument("folders", nargs="*", type=Path, default=[ROOT / FRAMES / "set1_frames", ROOT / FRAMES / "set2_frames"],
                        help="folders containing frame_NNN.jpg or .png (default: both sets)")
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/pipeline", help="output root")
    parser.add_argument("--detector", choices=["sift", "harris", "both"], default="both")
    parser.add_argument("--variant", type=str.lower, choices=extra.VARIANTS, default="v0",
                        help="lecture descriptor v0, cumulative improvements or ablations")
    parser.add_argument("--refine-detector", action="store_true", help="edge filtering and subpixel DoG")
    parser.add_argument("--reference", type=int, help="zero-based index (default: left middle)")
    parser.add_argument("--max-features", type=int, default=2500)
    parser.add_argument("--ratio", type=lambda s: None if s.lower() == "off" else float(s),
                        default=0.8, help="nearest-neighbour ratio or off")
    parser.add_argument("--threshold", type=float, default=3.0, help="RANSAC inlier distance in pixels")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, help="fixed RANSAC draws (otherwise adaptive)")
    parser.add_argument("--no-normalize", action="store_true", help="raw DLT coordinates")
    parser.add_argument("--no-refit", action="store_true", help="keep the best four-point model")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--band", type=int, help="linear blend width in px (0 = hard seam; default: full)")
    modes.add_argument("--center-weight", action="store_true", help="optional Gaussian center weighting")
    parser.add_argument("--save-alpha", action="store_true", help="save each inverse blend's alpha map")
    args = parser.parse_args()
    if (args.ratio is not None and not 0 < args.ratio < 1) or not 0 < args.threshold < np.inf:
        parser.error("Use 0 < ratio < 1 and a finite positive threshold")
    if args.trials is not None and args.trials < 1:
        parser.error("Trials must be positive")
    if args.band is not None and args.band < 0:
        parser.error("Band must be nonnegative")
    if args.max_features < 4 or args.seed < 0:
        parser.error("Use at least 4 features and a nonnegative seed")
    detectors = ("sift", "harris") if args.detector == "both" else (args.detector,)
    for folder in args.folders:
        for detector in detectors:
            try:
                run_pipeline(folder.resolve(), detector, args)
            except (OSError, ValueError, np.linalg.LinAlgError) as exc:
                parser.exit(1, f"{folder.name}/{detector}: {exc}\n")


if __name__ == "__main__":
    main()
