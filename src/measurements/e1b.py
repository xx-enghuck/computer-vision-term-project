"""SIFT component ablations with per-match and pooled precision statistics."""
import csv
import gzip
import io
from unittest.mock import patch

import numpy as np

import pipeline as p
import improvements as extra
import test_pairs as tp
from experiments import write_table
from . import records


def features(gray):
    """Read out the exact orientations used by describe, without changing them."""
    levels = p.sift_detector(gray)
    original = p.dominant_orientation
    results = {}
    for version in extra.VARIANTS:
        angles = []
        def trace(*args, **kw):
            a = original(*args, **kw)
            angles.append(a.copy())
            return a

        with patch.object(p, "dominant_orientation", trace):
            xy, d = p.describe(levels, 2500, version)
        angle = np.degrees(np.concatenate(angles).astype(float))
        assert len(angle) == len(xy) == len(d)
        assert d.shape[1] == 128
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, atol=1e-6)
        if results:
            np.testing.assert_array_equal(xy, results["v0"][0])
        results[version] = (xy, d, angle)
    for i in (0, 1, 2):
        np.testing.assert_array_equal(results["v2"][i], results["no_clip"][i])
    for v, methods in extra.VARIANTS.items():
        # Only Gaussian weighting can affect dominant orientation.
        reference = "v1" if "gaussian" in methods else "v0"
        np.testing.assert_array_equal(results[v][2], results[reference][2])
    return results


def positional_candidates(tgt, xy):
    """For each source, count points in the labelled 2px disc in the copy."""
    counts, nearest = [], []
    for start in range(0, len(tgt), 128):
        d2 = np.sum((tgt[start:start + 128, None, :] - xy[None, :, :]) ** 2, axis=2)
        counts.append((d2 < 4).sum(axis=1))
        nearest.append(d2.argmin(axis=1))
    return np.concatenate(counts), np.concatenate(nearest)


def score_pair(name, rotation, T, orig, copy, rows, stream):
    """Validate scoring independently and record diagnostics on the same features."""
    tgt = p.project(T, orig["v0"][0])
    counts, nearest = positional_candidates(tgt, copy["v0"][0])
    unique = counts == 1
    # 0 = rejected by the ratio test, 1 = accepted but wrong, 2 = accepted and correct.
    states, statistics, changes = {}, [], []
    for v in extra.VARIANTS:
        a, da, theta_a = orig[v]
        b, db, theta_b = copy[v]
        matches = p.my_ratio_test(da, db, 0.8)
        valid = tp.correct_matches(a, b, matches, T, tol=2.0)
        i, j = matches.T
        errors = np.linalg.norm(tgt[i] - b[j], axis=1)
        np.testing.assert_array_equal(valid, errors < 2)
        assert len(i) == len(np.unique(i))
        state = np.zeros(len(a), dtype=np.int8)
        state[i] = 1 + valid.astype(np.int8)
        states[v] = state
        row = rows[name, v]
        n, k = len(matches), int(valid.sum())
        assert (n, k) == (int(row["matches"]), int(row["correct_matches"]))
        assert np.isclose(k / n, float(row["precision"]), rtol=0, atol=1e-14)
        # With y increasing downwards, a positive image rotation subtracts from gradient angle.
        residual = np.abs((theta_b[nearest] - theta_a + rotation + 180) % 360 - 180)
        aligned = unique & (residual <= 10.0001)
        statistics.append(dict(pair=name, variant=v, source=len(a), copy=len(b),
                               candidates_lt_2px=int((counts > 0).sum()), unique_candidates=int(unique.sum()),
                               unique_aligned_within_10deg=int(aligned.sum()),
                               unique_aligned_correct=int(((state == 2) & aligned).sum()),
                               unique_correct=int(((state == 2) & unique).sum()),
                               source_max_gt_0_2=int((da.max(axis=1) > 0.2).sum()),
                               source_entries_gt_0_2=int((da > 0.2).sum()), rejected=len(a) - n,
                               correct_matches=k, false_matches=n - k))
        for m, (ii, jj) in enumerate(matches):
            stream.writerow((name, v, ii, jj, *a[ii], *b[jj], *tgt[ii],
                             f"{errors[m]:.9f}", int(valid[m])))
        if v == "v0":
            continue
        ref = row["compared_to"]
        before = states[ref]
        gained = int(((state == 2) & (before != 2)).sum())
        dropped = int(((state != 2) & (before == 2)).sum())
        assert gained - dropped == int(row["delta_correct"])
        assert np.isclose(float(row["delta_precision"]), k/n - float(rows[name, ref]["precision"]))
        changes.append(dict(pair=name, reference=ref, variant=v, gained_correct=gained,
                            lost_correct=dropped, lost_to_rejection=int(((before == 2) & (state == 0)).sum()),
                            lost_to_wrong=int(((before == 2) & (state == 1)).sum()),
                            delta_correct=gained - dropped,
                            delta_false=int((state == 1).sum() - (before == 1).sum()),
                            delta_precision_pp=100 * float(row["delta_precision"])))
    return statistics, changes


def aggregate(rows, out):
    totals = {r["variant"]:r for r in records(out / "totals.csv")}
    result = []
    for group in ("all", "scale", "rotate"):
        pooled = {}
        for v in extra.VARIANTS:
            selected = [r for (test, version), r in rows.items()
                        if version == v and (group == "all" or test.startswith(group))]
            assert len(selected) == (6 if group == "all" else 3)
            n = sum(int(r["matches"]) for r in selected)
            k = sum(int(r["correct_matches"]) for r in selected)
            pooled[v] = (k, k / n)
            if group == "all":
                assert int(totals[v]["matches"]) == n and int(totals[v]["correct_matches"]) == k
                assert np.isclose(float(totals[v]["precision"]), k / n)
            ref = selected[0]["compared_to"]
            for reference in ([ref, "v0"] if ref != "v0" and v in extra.VERSIONS else [ref]):
                k0, p0 = pooled[reference]
                result.append(dict(group=group, variant=v, compared_to=reference, matches=n,
                                   correct_matches=k, false_matches=n-k, precision=k/n,
                                   macro_precision=float(np.mean([float(r["precision"]) for r in selected])),
                                   delta_correct=k-k0, delta_precision_pp=100*(k/n-p0)))
    write_table(out / "pooled_changes.csv", result)


def compare_versions(rows, out):
    comparisons = []
    for pair, version in rows:
        if version != "v0":
            continue
        record = {"pair": pair}
        for v in ("v0", extra.FINAL_VERSION):
            row = rows[pair, v]
            record[v + "_matches"] = int(row["matches"])
            record[v + "_correct"] = int(row["correct_matches"])
            record[v + "_precision"] = float(row["precision"])
        record["delta_correct"] = record["v3_correct"] - record["v0_correct"]
        record["delta_precision_pp"] = 100 * (record["v3_precision"] - record["v0_precision"])
        comparisons.append(record)
    write_table(out / "v0_vs_v3.csv", comparisons)


def generate(out, images):
    gray = p.to_gray(images[1])
    assert extra.STEPS == ("gaussian", "trilinear", "clip")
    assert extra.FINAL_VERSION == "v3"
    assert set(extra.VARIANTS) == {"v0", "v1", "v2", "v3", "no_gaussian", "no_trilinear", "no_clip"}
    raw = records(out / "table.csv")
    rows = {(r["pair"],r["variant"]):r for r in raw}
    assert len(rows) == len(raw) == 42
    for (_, version), row in rows.items():
        if version in extra.ABLATIONS:
            expected = set(extra.STEPS) - {version.removeprefix("no_")}
            reference = "v3"
        else:
            step = int(version[1:])
            expected = set(extra.STEPS[:step])
            reference = f"v{max(0,step-1)}"
        assert row["methods"] == "+".join(sorted(expected))
        assert row["compared_to"] == reference
    aggregate(rows, out)
    compare_versions(rows, out)
    orig = features(gray)
    statistics, changes = [], []
    tests = [(f"scale / {f:g}", tp.downscaled_copy, f, 0) for f in tp.FACTORS]
    tests += [(f"rotate {ang} deg", tp.rotated_copy, ang, ang) for ang in tp.ANGLES]
    # A wall-clock timestamp in the gzip header would invalidate the archived
    # file checksum even when every match and error is reproduced exactly.
    with gzip.GzipFile(out / "matches.csv.gz", "wb", mtime=0) as raw_stream, \
            io.TextIOWrapper(raw_stream, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair","variant","source_id","target_id","x","y","x_prime","y_prime",
                         "reference_x","reference_y","error_px","correct"])
        for name, make, value, angle in tests:
            image, T = make(gray, value)
            measures, delta = score_pair(name, angle, T, orig, features(image), rows, writer)
            statistics.extend(measures)
            changes.extend(delta)
            print("Verified", name, flush=True)
    write_table(out / "diagnostics.csv", statistics)
    write_table(out / "transitions.csv", changes)

    # Reconstruct the six baseline rows from the unmodified descriptor.
    baseline = []
    for r in statistics:
        if r["variant"] == "v0":
            pair = r["pair"]
            v0 = rows[pair, "v0"]
            baseline.append(dict(pair=pair, source=r["source"], copy=r["copy"],
                                 possible=r["candidates_lt_2px"], matches=v0["matches"],
                                 correct=v0["correct_matches"], precision=v0["precision"]))
    write_table(out / "baseline_first.csv", baseline)
