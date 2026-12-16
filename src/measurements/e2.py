"""Ratio sweep with a same-seed continuation for runs that hit the cap."""
import csv
import gzip
import io
from math import ceil, comb, log, log1p

import numpy as np

import pipeline as p
from experiments import write_json, write_table
from . import records


RATIOS = ("off", "0.6", "0.75", "0.9")
CAP, MIN_TRIALS, THRESHOLD = 5000, 32, 3.0


def nearest_two(a, b):
    """Independent nearest-neighbour check using sorted direct L2 distances."""
    b = b.astype(np.float64)
    result = []
    for start in range(0, len(a), 32):
        part = a[start:start+32].astype(np.float64)
        diff = part[:, None, :] - b[None, :, :]
        distance = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        order = np.argsort(distance, axis=1, kind="stable")[:, :2]
        best = np.take_along_axis(distance, order, axis=1)
        result.append(np.column_stack((order[:, 0], best)))
    return np.vstack(result)


def stopping_target(n, total):
    # Sample four distinct matches per draw. Before refitting, n are inliers.
    q = comb(n, 4) / comb(total, 4)
    required = 1 if n == total else ceil(log(0.001) / log1p(-q))
    return q, required


def check_fit(src, dst, fit, limit):
    # Reproject using homogeneous rows, separate from pipeline.project.
    def errors(H):
        xyz = np.column_stack((src, np.ones(len(src)))) @ H.T
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = xyz[:, :2] / xyz[:, 2:] - dst
        return np.hypot(diff[:, 0], diff[:, 1])

    before, after = errors(fit.sample_H), errors(fit.H)
    assert np.array_equal(before <= THRESHOLD, fit.sample_mask)
    assert np.array_equal(after <= THRESHOLD, fit.mask)
    n = int(fit.sample_mask.sum())
    prob, required = stopping_target(n, len(src))
    # When the winner lowers the target below the current draw, stop right away.
    expected = max(fit.winning_trial, min(limit, max(MIN_TRIALS, required)))
    assert fit.trials == expected
    return prob, required, before, after


def summary(fit):
    return dict(sample_inliers=int(fit.sample_mask.sum()), inliers=int(fit.mask.sum()),
                inlier_ratio=float(fit.mask.mean()), trials=fit.trials,
                winning_trial=fit.winning_trial)


def measure(src, dst, seed, main_row):
    fit = p.fit_ransac(src, dst, THRESHOLD, seed)
    q, target, first_err, final_err = check_fit(src, dst, fit, CAP)
    info = summary(fit)
    assert len(src) == int(main_row["matches"])
    for key in ("inliers", "inlier_ratio", "trials", "winning_trial"):
        assert str(info[key]) == main_row[key], (key, info, main_row)
    assert (fit.trials == CAP) == (main_row["status"] == "cap")
    # Same initial RNG state and input. The best support cannot shrink, so the
    # target at the original cap is an upper bound on the future stopping time.
    limit = CAP
    extended, ext_target = fit, target
    if target > CAP:
        limit = target + 1
        extended = p.fit_ransac(src, dst, THRESHOLD, seed, max_trials=limit)
        _, ext_target, _, _ = check_fit(src, dst, extended, limit)
        assert CAP < extended.trials < limit
        assert extended.sample_mask.sum() >= fit.sample_mask.sum()
    record = dict(seed=seed, matches=len(src), **info, p_all_four=q, target=target,
                  capped=int(target > CAP), replay_limit=limit, adaptive_target=ext_target,
                  **{"adaptive_" + k: v for k, v in summary(extended).items()})
    matrices = dict(sample=fit.sample_H.tolist(), refit=fit.H.tolist(),
                    adaptive_sample=extended.sample_H.tolist(), adaptive_refit=extended.H.tolist())
    return record, matrices, first_err, final_err, extended.mask


def repeat_seeds(src, dst, i, key, base):
    runs = []
    for j in range(10):
        if j == 0:
            info = {k: base[k] for k in ("sample_inliers", "inliers", "inlier_ratio",
                                         "trials", "winning_trial", "capped")}
        else:
            fit = p.fit_ransac(src, dst, THRESHOLD, j + i)
            _, target, _, _ = check_fit(src, dst, fit, CAP)
            info = dict(**summary(fit), capped=int(target > CAP))
        runs.append(dict(**key, base_seed=j, seed=j+i, matches=len(src), **info))
    stats = dict(**key, matches=len(src), runs=len(runs), caps=sum(r["capped"] for r in runs))
    for field in ("inliers", "inlier_ratio", "trials"):
        values = [r[field] for r in runs]
        stats.update({f"{field}_min": min(values), f"{field}_median": float(np.median(values)),
                      f"{field}_max": max(values)})
    return runs, stats


def totals(measurements):
    for ratio in RATIOS:
        group = [r for r in measurements if r["ratio"] == ratio]
        assert len(group) == 2
        total = sum(r["matches"] for r in group)
        row = dict(ratio=ratio, matches=total, caps=sum(r["capped"] for r in group))
        for prefix in ("", "adaptive_"):
            n = sum(r[prefix+"inliers"] for r in group)
            row[prefix+"inliers"] = n
            row[prefix+"inlier_ratio"] = n / total
            row[prefix+"total_trials"] = sum(r[prefix+"trials"] for r in group)
        yield row


def fixed_model_bins(matches):
    """Group the unfiltered matches by d1/d2, keeping a single H per pair."""
    off = [m for m in matches if m["ratio"] == "off"]
    for pair in ("0-1", "1-2", "pooled"):
        subset = [m for m in off if pair == "pooled" or m["pair"] == pair]
        for lo, hi in ((0.0, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, None)):
            group = [m for m in subset if m["distance_ratio"] >= lo
                     and (hi is None or m["distance_ratio"] < hi)]
            n = sum(m["adaptive_inlier"] for m in group)
            yield dict(pair=pair, lower_inclusive=lo, upper_exclusive=hi,
                       matches=len(group), off_adaptive_inliers=n,
                       off_adaptive_inlier_ratio=n / len(group) if group else None)


def generate(dest, images, variant="v0"):
    table = records(dest / "table.csv")
    features = [p.my_sift(p.to_gray(im), 2500, variant=variant) for im in images]
    evidence, models, repeat, stability, matches = [], {}, [], [], []
    for i, (a, b) in enumerate(zip(features, features[1:])):
        pair = f"{i}-{i+1}"
        ref = nearest_two(a[1], b[1])
        best, d1, d2 = ref.T
        assert np.all(d2 > 0)
        for j, tag in enumerate(RATIOS):
            key = dict(pair=pair, ratio=tag)
            ratio = None if tag == "off" else float(tag)
            keep = np.arange(len(d1)) if ratio is None else np.flatnonzero(d1 < ratio*d2)
            ids = p.my_ratio_test(a[1], b[1], ratio)
            assert np.array_equal(ids, np.column_stack((keep, best[keep])))
            src, dst = a[0][ids[:, 0]], b[0][ids[:, 1]]
            data, matrices, first_err, final_err, adaptive_mask = measure(src, dst, i, table[4*i+j])
            evidence.append(dict(**key, **data))
            models[f"{pair}/{tag}"] = matrices
            for k, (s, t) in enumerate(ids):
                matches.append(dict(**key, source_id=s, target_id=t, x=src[k, 0], y=src[k, 1],
                                    x_prime=dst[k, 0], y_prime=dst[k, 1],
                                    d1=d1[s], d2=d2[s], distance_ratio=d1[s]/d2[s],
                                    sample_error_px=first_err[k], refit_error_px=final_err[k],
                                    inlier=int(final_err[k] <= THRESHOLD),
                                    adaptive_inlier=int(adaptive_mask[k])))
            print(variant, pair, tag, "matches", len(ids), "draws", data["trials"],
                  "adaptive draws", data["adaptive_trials"], flush=True)
            if variant == "v0":
                group, stats = repeat_seeds(src, dst, i, key, data)
                repeat.extend(group)
                stability.append(stats)
    write_table(dest / "trials.csv", evidence)
    write_table(dest / "totals.csv", list(totals(evidence)))
    write_table(dest / "fixed_model_bins.csv", list(fixed_model_bins(matches)))
    write_json(dest / "models.json", models)
    if repeat:
        write_table(dest / "replicates.csv", repeat)
        write_table(dest / "stability.csv", stability)
    with gzip.GzipFile(dest / "matches.csv.gz", "wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)
