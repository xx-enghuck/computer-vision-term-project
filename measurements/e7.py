"""Endpoint errors by independent point propagation and repeated two-way fits."""
import csv
import json

import numpy as np

import pipeline as p
from experiments import write_table
from . import records, read_json


STRIDES = (5, 15, 30, 60)
COMMON = 480
WIDTH, HEIGHT = 1280, 720
GRID = np.array([(c*(WIDTH-1)/8, r*(HEIGHT-1)/6) for r in range(7) for c in range(9)])


def transform(H, pts):
    x, y = pts.T
    u, v, w = H
    d = w[0]*x + w[1]*y + w[2]
    result = np.column_stack(((u[0]*x+u[1]*y+u[2])/d, (v[0]*x+v[1]*y+v[2])/d))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite projection during sequential transport")
    return result


def transport(pts, matrices):
    for H in matrices:
        pts = transform(H, pts)
    return pts


def distance(a, b):
    return np.hypot(a[:, 0]-b[:, 0], a[:, 1]-b[:, 1])


def inside(pts):
    return ((pts[:, 0] >= 0) & (pts[:, 0] <= WIDTH-1) &
            (pts[:, 1] >= 0) & (pts[:, 1] <= HEIGHT-1))


def cycle(pts, forward, reverse):
    start = transport(pts, reversed(reverse))
    returned = transport(start, forward)
    return start, returned, distance(pts, returned)


def audit(out):
    points = read_json(out / "landmarks.json")["points"]
    xy = {i: np.array([pt["xy"][str(i)] for pt in points], dtype=float) for i in (0, COMMON, 510)}
    raw = records(out / "pairs.csv")
    summary = records(out / "table.csv")
    assert len(raw) == 161 and len(summary) == len(STRIDES)
    assert len(points) == 5 and all(inside(pt).all() for pt in xy.values())
    curves, endpoints, checks, samples, restarts = [], [], [], [], []
    for stride, result in zip(STRIDES, summary):
        assert stride == int(result["stride"])
        rows = [r for r in raw if int(r["stride"]) == stride]
        expected = list(range(0, 512, stride))
        assert list(zip(expected, expected[1:])) == [(int(r["start_src"]),int(r["end_src"])) for r in rows]
        assert len(rows)+1 == int(result["frames"]) == len(expected)
        assert len(rows) == int(result["pairs"]) and len(GRID) == int(result["grid_points"])
        assert int(result["last_src"]) == expected[-1] and int(result["common_last_src"]) == COMMON
        forward, reverse, ns, ms, single = [], [], [], [], []
        for r in rows:
            a, b = int(r["start_src"]), int(r["end_src"])
            f, v = np.array(json.loads(r["H"])), np.array(json.loads(r["H_reverse"]))
            assert f.shape == v.shape == (3, 3) and all(np.linalg.matrix_rank(H) == 3 for H in (f, v))
            forward.append(f)
            reverse.append(v)
            m, n = int(r["matches"]), int(r["inliers"])
            assert 4 <= n <= m and 4 <= int(r["reverse_inliers"]) <= int(r["reverse_matches"])
            ns.append(n)
            ms.append(m)
            local = float(cycle(GRID, [f], [v])[2].mean())
            single.append(local)
            start, returned, errors = cycle(GRID, forward, reverse)
            current = float(errors.mean())
            inner = float(errors.reshape(7, 9)[1:-1, 1:-1].mean())
            curves.append(dict(stride=stride, start_src=a, end_src=b, matches=m, inliers=n,
                               pair_ratio=n/m, reverse_inliers=int(r["reverse_inliers"]),
                               pair_cycle_px=local, cumulative_cycle_px=current,
                               inner35_cycle_px=inner, grid_inside_start=int(inside(start).sum())))
            if b not in (COMMON, expected[-1]):
                continue
            if b == COMMON:
                np.testing.assert_allclose(current, float(result["common_cycle_error_px"]), atol=1e-8, rtol=0)
            if b == expected[-1]:
                np.testing.assert_allclose(current, float(result["last_cycle_error_px"]), atol=1e-8, rtol=0)
                np.testing.assert_allclose(sum(ns)/len(ns), float(result["mean_inliers"]), rtol=1e-12)
            projected = transport(xy[0], forward)
            direct = distance(projected, xy[b])
            point_cycle = cycle(xy[b], forward, reverse)[2]
            for j, (p0, actual, estimate) in enumerate(zip(xy[0], xy[b], projected)):
                checks.append(dict(stride=stride, end_src=b, point=j+1, x0=int(p0[0]), y0=int(p0[1]),
                                   x=int(actual[0]), y=int(actual[1]), predicted_x=float(estimate[0]),
                                   predicted_y=float(estimate[1]), one_way_error_px=float(direct[j]),
                                   cycle_at_mark_px=float(point_cycle[j])))
            for j, (origin, back, mapped, d) in enumerate(zip(GRID, start, returned, errors)):
                samples.append(dict(stride=stride, end_src=b, grid_id=j, x=origin[0], y=origin[1],
                                    first_x=back[0], first_y=back[1], in_first=int(inside(start)[j]),
                                    return_x=mapped[0], return_y=mapped[1], error_px=d))
            endpoints.append(dict(stride=stride, end_src=b, pairs=len(ns), frames=len(ns)+1,
                                  mean_inliers=float(np.mean(ns)), min_inliers=min(ns),
                                  median_inliers=float(np.median(ns)), max_inliers=max(ns),
                                  mean_matches=float(np.mean(ms)), pooled_inlier_ratio=sum(ns)/sum(ms),
                                  median_pair_cycle_px=float(np.median(single)),
                                  grid_cycle_px=current, inner35_cycle_px=inner,
                                  grid_in_first=int(inside(start).sum()), grid_max_px=float(errors.max()),
                                  one_way_landmarks_px=float(direct.mean()),
                                  cycle_at_landmarks_px=float(point_cycle.mean())))
        for first in range(0, COMMON, 60):
            selection = slice(first//stride, COMMON//stride)
            err = cycle(GRID, forward[selection], reverse[selection])[2]
            restarts.append(dict(stride=stride, first_src=first, end_src=COMMON,
                                 pairs=(COMMON-first)//stride, cycle_px=float(err.mean())))
        print(f"stride={stride:2}  {len(rows):3} pairs, mean inliers={np.mean(ns):8.3f}  "
              f"last={expected[-1]}  cycle={current:.6f}  local one-way={direct.mean():.4f}")
    assert len(curves)==161 and len(endpoints)==7 and len(checks)==35 and len(samples)==441
    for name, rows in (("curves", curves), ("endpoints", endpoints), ("landmark_errors", checks),
                       ("grid_errors", samples), ("restart_control", restarts)):
        write_table(out / f"{name}.csv", rows)


def pairs(cache, stride, cfg, directory):
    records = []
    with (directory / "pairs.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["stride"]) != stride:
                continue
            a = cache[int(row["start_src"])]
            b = cache[int(row["end_src"])]
            fwd = p.matched_points(a, b, cfg["ratio"])
            rev = p.matched_points(b, a, cfg["ratio"])
            assert len(fwd[0]) == int(row["matches"])
            assert len(rev[0]) == int(row["reverse_matches"])
            records.append((row, fwd, rev))
    return records


def fit(points, threshold, seed):
    a, b = points
    result = p.fit_ransac(a, b, threshold, seed)
    # Verify each reported inlier count after the all-inlier refit.
    homogeneous = np.column_stack((a, np.ones(len(a)))) @ result.H.T
    residual = homogeneous[:, :2] / homogeneous[:, 2:] - b
    mask = np.hypot(residual[:, 0], residual[:, 1]) <= threshold
    np.testing.assert_array_equal(mask, result.mask)
    return result.H, int(mask.sum())


def simulate(stride, records, base, cfg, marks):
    width, height = cfg["grid_wh"]
    gx, gy = np.meshgrid(np.linspace(0, 1279, width), np.linspace(0, 719, height))
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    fwd, rev = np.eye(3), np.eye(3)
    counts, scores = [], {}
    for row, a, b in records:
        start, end = int(row["start_src"]), int(row["end_src"])
        h1, n1 = fit(a, cfg["ransac_threshold_px"], base+2*start)
        h2, n2 = fit(b, cfg["ransac_threshold_px"], base+2*start+1)
        if base == cfg["seed"]:
            assert (n1, n2) == (int(row["inliers"]), int(row["reverse_inliers"]))
            np.testing.assert_array_equal(h1, json.loads(row["H"]))
            np.testing.assert_array_equal(h2, json.loads(row["H_reverse"]))
        fwd = h1 @ fwd
        rev = rev @ h2
        fwd /= np.linalg.norm(fwd)
        rev /= np.linalg.norm(rev)
        counts.append(n1)
        if end in (cfg["common_end"], int(records[-1][0]["end_src"])):
            e = p.reprojection_errors(fwd @ rev, grid, grid).reshape(height, width)
            assert np.all(np.isfinite(e))
            local = p.reprojection_errors(fwd, marks[0], marks[end])
            scores[end] = (float(e.mean()), float(e[1:-1, 1:-1].mean()), float(local.mean()))
    common, last = cfg["common_end"], int(records[-1][0]["end_src"])
    return dict(base_seed=base, stride=stride, pairs=len(counts), mean_inliers=float(np.mean(counts)),
                last_src=last, last_cycle_px=scores[last][0], last_inner35_px=scores[last][1],
                common_src=common, common_mean_inliers=float(np.mean(counts[:common//stride])),
                common_cycle_px=scores[common][0], common_inner35_px=scores[common][1],
                common_landmarks_px=scores[common][2], last_landmarks_px=scores[last][2])


def generate(directory, cache):
    audit(directory)
    cfg = read_json(directory / "prediction.json")["conditions"]
    seeds = read_json(directory / "validation_plan.json")["base_seeds"]
    points = read_json(directory / "landmarks.json")["points"]
    marks = {i:np.array([pt["xy"][str(i)] for pt in points], dtype=float) for i in (0, 480, 510)}
    with (directory / "table.csv").open(encoding="utf-8", newline="") as f:
        baseline = {int(r["stride"]): r for r in csv.DictReader(f)}
    runs = []
    for stride in cfg["strides"]:
        data = pairs(cache, stride, cfg, directory)
        print(f"Stride {stride}, {len(data)} pairs in two directions", flush=True)
        for base in seeds:
            result = simulate(stride, data, base, cfg, marks)
            if base == cfg["seed"]:
                reference = baseline[stride]
                for column, original in (("mean_inliers", "mean_inliers"),
                                         ("last_cycle_px", "last_cycle_error_px"),
                                         ("common_cycle_px", "common_cycle_error_px")):
                    np.testing.assert_allclose(result[column], float(reference[original]), rtol=1e-10)
            runs.append(result)
        print(f"  All {len(seeds)} runs passed for stride {stride}.", flush=True)

    summary = []
    for metric in ("common_cycle_px", "common_inner35_px", "last_cycle_px", "mean_inliers",
                   "common_landmarks_px", "last_landmarks_px"):
        for stride in cfg["strides"]:
            group = [r[metric] for r in runs if r["stride"] == stride]
            best = min if metric != "mean_inliers" else max
            wins = sum(x == best(r[metric] for r in runs if r["base_seed"] == s)
                       for x, s in zip(group, seeds))
            summary.append(dict(metric=metric, stride=stride, runs=len(group),
                                mean=float(np.mean(group)), median=float(np.median(group)),
                                sample_std=float(np.std(group, ddof=1)), minimum=min(group), maximum=max(group),
                                best_runs=wins if not metric.startswith("last_") else ""))
    write_table(directory / "seed_runs.csv", runs)
    write_table(directory / "sensitivity.csv", summary)
