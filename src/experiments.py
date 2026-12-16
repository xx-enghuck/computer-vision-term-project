"""Section 2.3 experiments. Select exactly one flag, e.g. ./run.sh --e1b.

Record a prediction before starting a formal run. Tests on transformed copies
use only the input generators and scoring function provided in test_pairs.py.
"""
import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import improvements as extra
import pipeline as p
import visualization as viz
from layout import CHECKPOINTS, FRAMES, INPUTS, SRC, VIDEOS


RATIO = 0.8
THRESHOLD = 3.0


def write_table(path, rows):
    if not rows:
        raise ValueError(f"No measurements for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def pair_name(index):
    return f"{index}-{index + 1}"


def frame_index(args, images):
    index = (len(images) - 1) // 2 if args.frame is None else args.frame
    if not 0 <= index < len(images):
        raise ValueError(f"--frame must be between 0 and {len(images) - 1}")
    return index


def features_for(args, images):
    return [p.my_sift(p.to_gray(im), args.max_features, variant=args.variant) for im in images]


def correspondences(args, images):
    features = features_for(args, images)
    for i, (a, b) in enumerate(zip(features, features[1:])):
        src, dst = p.matched_points(a, b, RATIO)
        yield i, src, dst


def known_score(a, b, transform):
    from test_pairs import correct_matches
    matches = p.my_ratio_test(a[1], b[1], RATIO)
    ok = correct_matches(a[0], b[0], matches, transform)
    return len(ok), int(ok.sum()), float(ok.mean()) if len(ok) else None


def apply_review(labels, matches, rows):
    """Only a complete human review can turn a real pair into a labelled pair."""
    with labels.open(encoding="utf-8-sig", newline="") as f:
        reviewed = list(csv.DictReader(f))
    if len(reviewed) != len(matches):
        raise ValueError("Review file and current matches differ in length")
    counts = {}
    for m, r in zip(matches, reviewed):
        if any(r.get(k) != str(m[k]) for k in ("detector", "pair", "match")):
            raise ValueError("Keep detector, pair and match ID in their original order")
        if not all(abs(float(r.get(k, "nan")) - m[k]) <= 1e-4
                   for k in ("x", "y", "x_prime", "y_prime")):
            raise ValueError("The reviewed coordinates do not match this run")
        if r.get("manual_correct") not in ("0", "1"):
            raise ValueError("Fill every manual_correct entry with 0 or 1")
        m["manual_correct"] = int(r["manual_correct"])
        key = m["detector"], m["pair"]
        counts[key] = counts.get(key, 0) + m["manual_correct"]
    for row in rows:
        key = row["detector"], row["pair"]
        if key in counts:
            row.update(correct_matches=counts[key], precision=counts[key] / row["matches"],
                       scoring="manual")


def e1a(args, images, out):
    """Hold the descriptor, ratio and feature budget fixed across both detectors."""
    from test_pairs import FACTORS, downscaled_copy
    index = frame_index(args, images)
    gray = [p.to_gray(im) for im in images]
    copies = [downscaled_copy(gray[index], f) for f in FACTORS]
    rows, audit = [], []
    for detector, detect in (("Harris", p.my_harris), ("SIFT", p.my_sift)):
        feats = [detect(im, args.max_features) for im in gray]
        for i, (a, b) in enumerate(zip(feats, feats[1:])):
            src, dst = p.matched_points(a, b, RATIO)
            try:
                mask = p.fit_ransac(src, dst, THRESHOLD, args.seed + i).mask
            except ValueError:
                mask = None
            n = int(mask.sum()) if mask is not None else None
            rows.append(dict(detector=detector, pair=pair_name(i), features_a=len(a[0]),
                             features_b=len(b[0]), matches=len(src), correct_matches=None,
                             precision=None, inliers_3px=n, inlier_ratio=n / len(src) if n else None,
                             scoring="unlabelled"))
            for j, ((x, y), (u, v)) in enumerate(zip(src, dst)):
                audit.append(dict(detector=detector, pair=pair_name(i), match=j, x=x, y=y,
                                  x_prime=u, y_prime=v, manual_correct=None))
        for factor, (small, transform) in zip(FACTORS, copies):
            a, b = feats[index], detect(small, args.max_features)
            total, correct, precision = known_score(a, b, transform)
            rows.append(dict(detector=detector, pair=f"scale / {factor:g}", features_a=len(a[0]),
                             features_b=len(b[0]), matches=total, correct_matches=correct,
                             precision=precision, inliers_3px=None, inlier_ratio=None,
                             scoring="known_transform"))
    if args.labels:
        apply_review(args.labels, audit, rows)
    if audit:
        write_table(out / "adjacent_matches.csv", audit)
    viz.chart(out / "figure.png", f"E1a    Detector comparison    /    V0    /    frame {index}",
              rows, [r["detector"] + "   " + r["pair"] for r in rows],
              [("matches", "Matches", "d"), ("correct_matches", "Verified correct", "d"),
               ("inliers_3px", "Adjacent inliers  (3 px)", "d")])
    return rows


def e1b(args, images, out):
    """Reuse each detected scale space for the whole add-one/remove-one sweep."""
    from test_pairs import ANGLES, FACTORS, downscaled_copy, rotated_copy
    index = frame_index(args, images)
    gray = p.to_gray(images[index])
    original = p.sift_detector(gray)
    baseline = {v: p.describe(original, args.max_features, v) for v in extra.VARIANTS}
    tests = [(f"scale / {f:g}", downscaled_copy, f) for f in FACTORS]
    tests += [(f"rotate {a} deg", rotated_copy, a) for a in ANGLES]
    rows = []
    for name, generate, param in tests:
        print(f"  {name}", flush=True)
        copy, transform = generate(gray, param)
        levels = p.sift_detector(copy)
        scores = {}
        for version, methods in extra.VARIANTS.items():
            b = p.describe(levels, args.max_features, version)
            n, correct, precision = known_score(baseline[version], b, transform)
            scores[version] = (correct, precision)
            if version in extra.ABLATIONS:
                reference = extra.FINAL_VERSION
            elif version == "v0":
                reference = "v0"
            else:
                reference = f"v{int(version[1:]) - 1}"
            before_n, before_p = scores[reference]
            change = None if before_p is None or precision is None else precision - before_p
            rows.append(dict(pair=name, variant=version, methods="+".join(sorted(methods)),
                             matches=n, correct_matches=correct, precision=precision,
                             compared_to=reference, delta_correct=correct - before_n,
                             delta_precision=change))
    totals = []
    for version in extra.VARIANTS:
        group = [r for r in rows if r["variant"] == version]
        n = sum(r["matches"] for r in group)
        correct = sum(r["correct_matches"] for r in group)
        totals.append(dict(variant=version, matches=n, correct_matches=correct,
                           precision=correct / n if n else None))
    write_table(out / "totals.csv", totals)
    viz.chart(out / "figure.png", f"E1b    SIFT descriptor    /    6 transforms of frame {index}",
              totals, list(extra.VARIANTS), [("correct_matches", "Correct matches", "d"),
                                             ("precision", "Pooled precision", ".2%")])
    return rows


def e2(args, images, out):
    features = features_for(args, images)
    rows = []
    for i, (a, b) in enumerate(zip(features, features[1:])):
        for ratio in (None, 0.6, 0.75, 0.9):
            src, dst = p.matched_points(a, b, ratio)
            row = dict(pair=pair_name(i), ratio="off" if ratio is None else ratio,
                       matches=len(src), inliers=None, inlier_ratio=None, trials=None,
                       winning_trial=None, status="ok")
            try:
                fit = p.fit_ransac(src, dst, THRESHOLD, args.seed + i)
                row.update(inliers=int(fit.mask.sum()), inlier_ratio=float(fit.mask.mean()),
                           trials=fit.trials, winning_trial=fit.winning_trial,
                           status="cap" if fit.trials == 5000 else "ok")
            except ValueError as exc:
                row["status"] = str(exc)
            rows.append(row)
    viz.chart(out / "figure.png", "E2    Nearest-neighbour ratio test", rows,
              [f'{r["pair"]}     {r["ratio"]}' for r in rows],
              [("matches", "Matches", "d"), ("inlier_ratio", "Inlier ratio", ".2%"),
               ("trials", "RANSAC draws", "d")])
    return rows


def e3(args, images, out):
    """Five manual check points are only touched after model fitting."""
    points = viz.load_points(args.points, images, complete=True)
    rows, details, models = [], [], {}
    for i, src, dst in correspondences(args, images):
        key = pair_name(i)
        check = np.asarray(points[key], dtype=float)
        for normalize in (False, True):
            # Use the same random four-tuples for both coordinate conventions.
            fit = p.fit_ransac(src, dst, THRESHOLD, args.seed + i, max_trials=500,
                               normalize=normalize, adaptive=False)
            for kind, H in (("four", fit.sample_H), ("refit", fit.H)):
                errors = p.reprojection_errors(H, check[:, :2], check[:, 2:])
                if not np.isfinite(errors).all():
                    raise ValueError(f"Check point projected to infinity for pair {key}")
                rows.append(dict(pair=key, normalized=normalize, model=kind,
                                 inliers_used=int(fit.sample_mask.sum()) if kind == "refit" else 4,
                                 checks=len(errors), mean_error_px=float(errors.mean())))
                models[f"{key}/{normalize}/{kind}"] = H.tolist()
                for j, (coord, error) in enumerate(zip(check, errors)):
                    details.append(dict(pair=key, normalized=normalize, model=kind, point=j,
                                        x=coord[0], y=coord[1], x_prime=coord[2], y_prime=coord[3],
                                        error_px=float(error)))
    write_table(out / "errors.csv", details)
    write_json(out / "models.json", models)
    viz.chart(out / "figure.png", "E3    Reprojection on five manual points per pair", rows,
              [f'{r["pair"]}    {"norm" if r["normalized"] else "raw"}    {r["model"]}' for r in rows],
              [("mean_error_px", "Mean distance (px)", ".4f")])
    return rows


def e4(args, images, out):
    rows, runs = [], []
    for i, src, dst in correspondences(args, images):
        for trials in (20, 100, 500):
            for threshold in (1, 3, 10):
                counts = []
                for repeat in range(10):
                    seed = args.seed + 10 * i + repeat
                    # Disable adaptive stopping so every run spends its exact budget.
                    fit = p.fit_ransac(src, dst, threshold, seed, trials, adaptive=False, refit=False)
                    n = int(fit.sample_mask.sum())
                    counts.append(n)
                    runs.append(dict(pair=pair_name(i), trials=fit.trials, threshold_px=threshold,
                                     repeat=repeat, seed=seed, inliers=n))
                rows.append(dict(pair=pair_name(i), trials=trials, threshold_px=threshold,
                                 runs=len(counts), mean_inliers=float(np.mean(counts)),
                                 variance=float(np.var(counts, ddof=1))))
    write_table(out / "runs.csv", runs)
    viz.chart(out / "figure.png", "E4    RANSAC    /    10 seeds per setting", rows,
              [f'{r["pair"]}    {r["trials"]} draws    {r["threshold_px"]} px' for r in rows],
              [("mean_inliers", "Mean inliers", ".1f"), ("variance", "Sample variance", ".2f")])
    return rows


def estimate_geometry(args, images, out):
    features = features_for(args, images)
    pairwise, pairs = p.estimate_pairs(features, RATIO, THRESHOLD, args.seed)
    write_json(out / "pairs.json", pairs)
    return pairwise, pairs, features


def middle_canvas(images, pairwise):
    return p.panorama_canvas(images, p.chain_homographies(pairwise, (len(images) - 1) // 2))


def projected_support(images, transforms, shape):
    """Rasterize the union of projected quadrilaterals independently of both warps."""
    support = np.zeros(shape, dtype=bool)
    for image, H in zip(images, transforms):
        quad = p.project(H, p.image_corners(image))
        left, top = np.maximum([0, 0], np.floor(quad.min(axis=0)).astype(int))
        right, bottom = np.minimum(shape[::-1], np.ceil(quad.max(axis=0)).astype(int) + 1)
        y, x = np.ogrid[top:bottom, left:right]
        inside = np.ones((bottom - top, right - left), dtype=bool)
        center = quad.mean(axis=0)
        for (u, v), (du, dv) in zip(quad, np.roll(quad, -1, axis=0) - quad):
            sign = np.sign(du * (center[1] - v) - dv * (center[0] - u))
            inside &= sign * (du * (y - v) - dv * (x - u)) >= -1e-7
        support[top:bottom, left:right] |= inside
    return support


def e5(args, images, out):
    pairwise, _, _ = estimate_geometry(args, images, out)
    shape, transforms = middle_canvas(images, pairwise)
    target = projected_support(images, transforms, shape)
    rows = []
    for method, warp in (("forward", p.forward_warp), ("inverse", p.inverse_warp)):
        for interp in ("nearest", "bilinear"):
            rgb, hit = p.render_panorama(images, transforms, shape, warp, interpolation=interp)
            holes = target & ~hit
            name = method + "_" + interp
            Image.fromarray(rgb).save(out / f"{name}.png")
            Image.fromarray(holes).save(out / f"{name}_holes.png")
            rows.append(dict(warp=method, interpolation=interp, expected_pixels=int(target.sum()),
                             holes=int(holes.sum()), hole_fraction=float(holes.sum() / target.sum())))
    viz.chart(out / "figure.png", "E5    Unfilled pixels inside the projected frames", rows,
              [f'{r["warp"]}    {r["interpolation"]}' for r in rows],
              [("holes", "Holes", ",d"), ("hole_fraction", "Fraction of support", ".3%")])
    return rows


def seam_crop(overlap):
    """Fix one window on the centre of the first overlap for all E6 renderings."""
    rows = np.flatnonzero(overlap.any(axis=1))
    if not len(rows):
        raise ValueError("No overlap at the first seam")
    y = rows[len(rows) // 2]
    xs = np.flatnonzero(overlap[y])
    x = (xs[0] + xs[-1]) // 2
    return np.s_[max(0, y - 110):y + 110, max(0, x - 180):x + 180]


def e6(args, images, out):
    pairwise, _, _ = estimate_geometry(args, images, out)
    shape, transforms = middle_canvas(images, pairwise)
    layers = list(p.warped_layers(images, transforms, shape, p.inverse_warp))
    crop = seam_crop((layers[0][1] > 0) & (layers[1][1] > 0))
    rows, panels, details = [], [], []
    for band in (0, 10, 50, 200, None):
        label = "full" if band is None else str(band)
        panorama, total = layers[0][0].copy(), layers[0][1].copy()
        jumps, ghost, count = [], 0.0, 0
        for i, (layer, weight, from_right) in enumerate(layers[1:], 1):
            overlap = (total > 0) & (weight > 0)
            diff = np.abs(layer[overlap] - panorama[overlap]).mean(axis=1)
            alpha = p.alpha_blend(panorama, total, layer, weight, band=band, from_right=from_right)
            # Horizontal RGB jump at the central seam. Both neighbours must overlap.
            switch = (alpha[:, 1:] > 0.5) != (alpha[:, :-1] > 0.5)
            y, x = np.nonzero(switch & overlap[:, :-1] & overlap[:, 1:])
            jump = np.abs(panorama[y, x + 1] - panorama[y, x]).mean(axis=1)
            a = alpha[overlap]
            disagreement = 4 * a * (1 - a) * diff
            jumps.append(jump)
            ghost += float(disagreement.sum(dtype=np.float64))
            count += len(a)
            details.append(dict(band_px=label, added_frame=i, overlap_px=len(a), seam_rows=len(y),
                                mean_jump_rgb=float(jump.mean()) if len(jump) else None,
                                mixed_disagreement_rgb=float(disagreement.mean()) if len(a) else None))
        rgb = p.to_uint8(panorama)
        Image.fromarray(rgb).save(out / f"band_{label}.png")
        jumps = np.concatenate(jumps)
        rows.append(dict(band_px=label, overlap_px=count,
                         mean_jump_rgb=float(jumps.mean()) if len(jumps) else None,
                         mixed_disagreement_rgb=ghost / count if count else None))
        title = "Full overlap" if band is None else ("Hard seam" if not band else f"{band} px")
        panels.append((title, rgb[crop].copy()))
    write_table(out / "seams.csv", details)
    diff = np.abs(layers[0][0][crop] - layers[1][0][crop])
    diff[(layers[0][1][crop] == 0) | (layers[1][1][crop] == 0)] = 0
    panels.append(("Frame difference in overlap (4x)", p.to_uint8(4 * diff)))
    viz.comparison(out / "figure.png", "E6    Same first seam at five blend widths",
                   panels, columns=3, box=(390, 240))
    return rows


def cycle_error(frame, forward, reverse):
    x, y = np.meshgrid(np.linspace(0, frame["width"] - 1, 9),
                       np.linspace(0, frame["height"] - 1, 7))
    grid = np.column_stack((x.ravel(), y.ravel()))
    errors = p.reprojection_errors(forward @ reverse, grid, grid)
    if not np.isfinite(errors).all():
        raise ValueError(f"E7 frame {frame['src_frame']}: non-finite grid projection")
    return float(errors.mean())


def interval_chain(args, samples, cache, stride):
    """Measure last-frame cycle consistency using separately estimated directions."""
    indices = [n for n in samples if n % stride == 0]
    common_last = max(n for n in samples if n % 60 == 0)
    if common_last == 0:
        raise ValueError("E7 needs a video of at least 61 frames")
    forward, reverse = np.eye(3), np.eye(3)
    records = []
    for start, end in zip(indices, indices[1:]):
        a, b = cache[start], cache[end]
        src, dst = p.matched_points(a, b, RATIO)
        tail, head = p.matched_points(b, a, RATIO)
        try:
            fwd = p.fit_ransac(src, dst, THRESHOLD, args.seed + 2 * start)
            rev = p.fit_ransac(tail, head, THRESHOLD, args.seed + 2 * start + 1)
        except ValueError as exc:
            raise ValueError(f"E7 stride {stride}, source frames {start} -> {end}: {exc}") from exc
        forward = fwd.H @ forward
        reverse = reverse @ rev.H
        forward /= np.linalg.norm(forward)
        reverse /= np.linalg.norm(reverse)
        if end == common_last:
            common_error = cycle_error(samples[end], forward, reverse)
        records.append(dict(stride=stride, start_src=start, end_src=end, matches=len(src),
                            inliers=int(fwd.mask.sum()), reverse_matches=len(tail),
                            reverse_inliers=int(rev.mask.sum()), H=json.dumps(fwd.H.tolist()),
                            H_reverse=json.dumps(rev.H.tolist())))
    summary = dict(stride=stride, frames=len(indices), last_src=indices[-1], pairs=len(records),
                   mean_inliers=float(np.mean([r["inliers"] for r in records])),
                   grid_points=63, last_cycle_error_px=cycle_error(samples[indices[-1]], forward, reverse),
                   common_last_src=common_last, common_cycle_error_px=common_error)
    return summary, records


def e7(args, images, out):
    """Every other requested stride is a subset of the every-5 extraction."""
    rows, records, cache = [], [], {}
    frames = getattr(args, "every_five", None)
    with (nullcontext(frames) if frames else TemporaryDirectory(prefix="e7-")) as tmp:
        if not frames:
            subprocess.run([sys.executable, "-B", str(SRC / "extract_frames.py"), str(args.video),
                            "--set", "1", "--every", "5", "-o", tmp], check=True)
        manifest = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
        manifest["video"] = args.video.name if frames else input_name(args.video)
        write_json(out / "extraction.json", manifest)
        samples = {rec["src_frame"]: rec for rec in manifest["saved"]}
        if list(samples) != manifest["selection"]["chosen_src_frames"]:
            raise ValueError("E7 extraction is incomplete. Check that all video frames decode.")
        for i, (n, rec) in enumerate(samples.items()):
            if i % 10 == 0:
                print(f"  E7 features {i + 1}/{len(samples)}", flush=True)
            image = p.read_rgb(Path(tmp) / rec["file"])
            cache[n] = p.my_sift(p.to_gray(image), args.max_features, variant=args.variant)
    # The seed study varies only RANSAC, so it can use these same descriptors.
    if getattr(args, "feature_cache", None) is not None:
        args.feature_cache.update(cache)
    for stride in (5, 15, 30, 60):
        print(f"  E7 stride {stride}", flush=True)
        row, pairs = interval_chain(args, samples, cache, stride)
        rows.append(row)
        records.extend(pairs)
    write_table(out / "pairs.csv", records)
    viz.chart(out / "figure.png", "E7    Frame interval    /    independent return path", rows,
              [f'Every {r["stride"]} frames' for r in rows],
              [("mean_inliers", "Mean inliers per pair", ".1f"),
               ("last_cycle_error_px", "Last-frame cycle error (px)", ".3f"),
               ("common_cycle_error_px", "Common end error (px)", ".3f")])
    return rows


def polygon_area(xy):
    x, y = xy.T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def e8(args, images, out):
    pairwise, _, _ = estimate_geometry(args, images, out)
    rows, bounds = [], []
    for name, index in (("first", 0), ("middle", (len(images) - 1) // 2)):
        to_ref = p.chain_homographies(pairwise, index)
        (height, width), transforms = p.panorama_canvas(images, to_ref)
        stretch = []
        for i, (image, H) in enumerate(zip(images, transforms)):
            corners = p.image_corners(image)
            projected = p.project(H, corners)
            stretch.append(polygon_area(projected) / polygon_area(corners))
            bounds.append(dict(reference=index, frame=i, area_ratio=stretch[-1],
                               canvas_corners=projected.tolist()))
        rows.append(dict(reference=name, index=index, first_area_ratio=stretch[0],
                         last_area_ratio=stretch[-1], canvas_width=width,
                         canvas_height=height, canvas_pixels=width * height))
    write_json(out / "footprints.json", bounds)
    viz.chart(out / "figure.png", "E8    End-frame area and canvas size", rows,
              [f'{r["reference"]}    ({r["index"]})' for r in rows],
              [("first_area_ratio", "First area / original", ".3f"),
               ("last_area_ratio", "Last area / original", ".3f"),
               ("canvas_pixels", "Canvas (pixels)", ",d")])
    return rows


def e9(args, images, out):
    """Retain evidence on Set 2, including failed fits and outliers."""
    features = features_for(args, images)
    rows, regions, panels, models = [], [], [], []
    for i, (a, b) in enumerate(zip(features, features[1:])):
        key = pair_name(i)
        src, dst = p.matched_points(a, b, RATIO)
        row = dict(pair=key, matches=len(src), inliers=None, inlier_ratio=None,
                   median_inlier_error_px=None, median_error_px=None, over_10px=None, status="ok")
        rows.append(row)
        try:
            fit = p.fit_ransac(src, dst, THRESHOLD, args.seed + i)
        except ValueError as exc:
            row["status"] = str(exc)
            panels.append((f"{key}    No usable model", images[i]))
            continue
        models.append(fit.H)
        errors = p.reprojection_errors(fit.H, src, dst)
        row.update(inliers=int(fit.mask.sum()), inlier_ratio=float(fit.mask.mean()),
                   median_inlier_error_px=float(np.median(errors[fit.mask])),
                   median_error_px=float(np.median(errors)), over_10px=int((errors > 10).sum()))
        h, w = images[i].shape[:2]
        cells = (src * [3 / w, 3 / h]).astype(int)
        for y in range(3):
            for x in range(3):
                subset = errors[(cells[:, 0] == x) & (cells[:, 1] == y)]
                regions.append(dict(pair=key, row=y, column=x, matches=len(subset),
                                    inliers=int((subset <= THRESHOLD).sum()),
                                    over_10px=int((subset > 10).sum()),
                                    median_error_px=float(np.median(subset)) if len(subset) else None))
        panel = viz.residual_map(images[i], src, errors)
        Image.fromarray(panel).save(out / f"residuals_{key}.png")
        panels.append((f'{key}    {row["inliers"]}/{len(src)} inliers', panel))
    if regions:
        write_table(out / "regions.csv", regions)
    panorama_status = "pair fit failed"
    if len(models) == len(images) - 1:
        try:
            shape, transforms = middle_canvas(images, models)
            rgb, _ = p.render_panorama(images, transforms, shape, p.inverse_warp)
            Image.fromarray(rgb).save(out / "panorama.png")
            panels.append(("Set 2    Inverse warp", rgb))
            panorama_status = "ok"
        except (ValueError, np.linalg.LinAlgError) as exc:
            panorama_status = str(exc)
    write_json(out / "geometry.json", {"panorama": panorama_status, "reference": (len(images) - 1) // 2,
                                       "valid_pairs": [r["pair"] for r in rows if r["status"] == "ok"],
                                       "homographies": [H.tolist() for H in models]})
    viz.comparison(out / "figure.png", "E9    Residuals    /    teal <= 3 px, amber <= 10 px, red > 10 px",
                   panels, box=(590, 330))
    return rows


EXPERIMENTS = {
    "e1a": (e1a, "Fixed-scale Harris vs SIFT detector"),
    "e1b": (e1b, "Lecture descriptor, improvements and ablations"),
    "e2": (e2, "Nearest-neighbour ratio"),
    "e3": (e3, "DLT normalization and inlier refit on manual points"),
    "e4": (e4, "RANSAC budget and threshold across 10 seeds"),
    "e5": (e5, "Warp direction, interpolation and holes"),
    "e6": (e6, "Five blending widths"),
    "e7": (e7, "Frame interval and end-of-chain cycle error"),
    "e8": (e8, "First vs middle reference"),
    "e9": (e9, "Set 2 parallax diagnostics"),
}


def input_name(path):
    # Keep the logical input name when a frame directory is a relative symlink.
    path = path.absolute()
    return str(path.relative_to(p.ROOT)) if path.is_relative_to(p.ROOT) else str(path)


def run_experiment(args, *, report=False, target=None):
    name = args.experiment
    run, title = EXPERIMENTS[name]
    print(f"{name.upper()}  {title}", flush=True)
    settings = {
        "experiment": name, "started_utc": datetime.now(timezone.utc).isoformat(),
        "prediction": args.prediction, "seed": args.seed, "max_features": args.max_features,
        "variant": list(extra.VARIANTS) if name == "e1b" else args.variant,
        "ratio": "sweep" if name == "e2" else RATIO,
        "ransac_threshold_px": "sweep" if name == "e4" else THRESHOLD,
        "numpy": np.__version__, "python": sys.version.split()[0],
    }
    images = []
    if name == "e7":
        settings["video"] = input_name(args.video)
    else:
        folder = args.set2 if name == "e9" else args.set1
        paths = p.frame_paths(folder)
        images = [p.read_rgb(path) for path in paths]
        settings.update(folder=input_name(folder), frames=[path.name for path in paths])
        if name in ("e1a", "e1b"):
            settings["test_frame"] = frame_index(args, images)
        if name == "e3":
            settings["checkpoints"] = input_name(args.points)
        if name == "e1a" and args.labels:
            settings["labels"] = input_name(args.labels)
    if report:
        # Output paths and wall-clock times change across fresh builds. Save
        # stable repository-relative paths in the submission.
        settings.pop("started_utc")
        if name != "e7":
            settings["folder"] = (FRAMES / folder.name).as_posix()
        settings["prediction_file"] = (INPUTS / name.capitalize() / "prediction.json").as_posix()
    target = target if target is not None else args.out / name
    target.parent.mkdir(parents=True, exist_ok=True)
    # Only publish complete runs. Missing check points cannot replace earlier results.
    with TemporaryDirectory(dir=target.parent, prefix=f".{name}-") as temp:
        stage = Path(temp)
        rows = run(args, images, stage)
        write_table(stage / "table.csv", rows)
        settings["rows"] = len(rows)
        settings["files"] = sorted(path.name for path in stage.iterdir())
        write_json(stage / "summary.json", settings)
        target.mkdir(exist_ok=True)
        for path in stage.iterdir():
            path.replace(target / path.name)
    print(f"Saved {len(rows)} rows and a figure in {target}", flush=True)
    return images


def main():
    parser = argparse.ArgumentParser(description="Run one panorama comparison. Record your prediction first.")
    flags = parser.add_mutually_exclusive_group(required=True)
    for name, (_, description) in EXPERIMENTS.items():
        flags.add_argument("--" + name, action="store_const", dest="experiment", const=name,
                           help=description)
    parser.add_argument("--set1", type=Path, default=p.ROOT / FRAMES / "set1_frames")
    parser.add_argument("--set2", type=Path, default=p.ROOT / FRAMES / "set2_frames")
    parser.add_argument("--video", type=Path, default=p.ROOT / VIDEOS / "set1.MOV", help="E7 source movie")
    parser.add_argument("--points", type=Path, default=p.ROOT / CHECKPOINTS, help="E3 JSON")
    parser.add_argument("--labels", type=Path, help="E1a reviewed adjacent_matches.csv (optional)")
    parser.add_argument("--frame", type=int, help="E1a/E1b test frame (default: left middle)")
    parser.add_argument("--out", type=Path, default=p.ROOT / "scratch/experiments")
    parser.add_argument("--max-features", type=int, default=2500)
    parser.add_argument("--variant", type=str.lower, choices=extra.VARIANTS, default="v0",
                        help="descriptor for E2-E9 (default: v0)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prediction", help="optional pre-run prediction saved in summary.json")
    args = parser.parse_args()
    if args.max_features < 4 or args.seed < 0:
        parser.error("Use at least 4 features and a nonnegative seed")
    if args.experiment in ("e1a", "e1b") and args.variant != "v0":
        parser.error("E1a uses V0 for both detectors and E1b runs all variants")
    if args.experiment not in ("e1a", "e1b") and args.frame is not None:
        parser.error("--frame is only used in E1a/E1b")
    if args.labels and args.experiment != "e1a":
        parser.error("--labels is only used in E1a")
    try:
        run_experiment(args)
    except (OSError, ValueError, np.linalg.LinAlgError, subprocess.CalledProcessError, ImportError) as exc:
        parser.exit(1, f"{args.experiment}: {exc}\n")


if __name__ == "__main__":
    main()
