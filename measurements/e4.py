"""Re-score every RANSAC sample budget and threshold, independently checking variance."""
from math import isclose

import numpy as np

import pipeline as p
from experiments import write_json, write_table
from . import records


PAIRS = ("0-1", "1-2")
BUDGETS = (20, 100, 500)
THRESHOLDS = (1, 3, 10)
N = 10


def variance(counts):
    # Integer two-sum identity; a second check independent of numpy.var.
    n = len(counts)
    return (n*sum(x*x for x in counts) - sum(counts)**2) / (n*(n-1))


def distances(H, src, dst):
    """Explicit forward reprojection and Euclidean residuals."""
    x, y = src.T
    a, b, c = H
    z = c[0]*x + c[1]*y + c[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (a[0]*x + a[1]*y + a[2]) / z
        v = (b[0]*x + b[1]*y + b[2]) / z
    return np.hypot(u - dst[:, 0], v - dst[:, 1])


def sweep(src, dst, seed):
    """Recreate the same ordered samples for 20, 100 and 500 iterations.

    Keep the winner for each error threshold. Count every draw against the
    budget, including a degenerate sample for which DLT raises an exception.
    """
    rng = np.random.default_rng(seed)
    best = {}
    rejected = 0
    for draw in range(1, max(BUDGETS)+1):
        ids = rng.choice(len(src), 4, replace=False)
        try:
            H = p.dlt(src[ids], dst[ids], normalize=True)
        except (ValueError, np.linalg.LinAlgError):
            rejected += 1
        else:
            e = distances(H, src, dst)
            for tau in THRESHOLDS:
                ok = e <= tau
                n = int(ok.sum())
                score = (n, -float(e[ok].sum()))
                if n >= 4 and (tau not in best or score > best[tau][0]):
                    best[tau] = (score, draw, H, ids, e)
        if draw in BUDGETS:
            for tau in THRESHOLDS:
                score, win, model, chosen, residuals = best[tau]
                np.testing.assert_allclose(p.reprojection_errors(model, src, dst), residuals,
                                           rtol=1e-9, atol=1e-8)
                counts = {f"within_{t}px": int((residuals <= t).sum()) for t in THRESHOLDS}
                assert score[0] == counts[f"within_{tau}px"]
                audit = dict(matches=len(src), inliers=score[0], winning_trial=win,
                             degenerate_draws=rejected, **counts,
                             above_3_through_10px=counts["within_10px"]-counts["within_3px"])
                yield draw, tau, audit, {"match_indices": chosen.tolist(), "H": model.tolist()}


def key(r):
    return r["pair"], int(r["trials"]), int(r["threshold_px"])


def group_stats(group, original):
    n = [r["inliers"] for r in group]
    assert len(n) == int(original["runs"]) == N
    mean = sum(n)/N
    var = variance(n)
    assert isclose(mean, float(original["mean_inliers"]), abs_tol=1e-12)
    assert isclose(var, float(original["variance"]), rel_tol=1e-12, abs_tol=1e-12)
    assert isclose(var, sum((x-mean)**2 for x in n)/(N-1), rel_tol=1e-12)
    r = group[0]
    result = dict(pair=r["pair"], trials=r["trials"], threshold_px=r["threshold_px"],
                  runs=N, matches=r["matches"], mean_inliers=mean, variance=var,
                  std_inliers=var**0.5, minimum=min(n), median=float(np.median(n)), maximum=max(n))
    for col in ("within_1px", "within_3px", "within_10px", "above_3_through_10px"):
        values = [v[col] for v in group]
        result[f"mean_{col}"] = sum(values)/N
        result[f"var_{col}"] = variance(values)
    return result


def paired_changes(details):
    result = []
    for pair in PAIRS:
        for tau in THRESHOLDS:
            for early, late in zip(BUDGETS, BUDGETS[1:]):
                a = [details[pair, early, tau, r] for r in range(N)]
                b = [details[pair, late, tau, r] for r in range(N)]
                diff = [y["inliers"] - x["inliers"] for x, y in zip(a, b)]
                assert min(diff) >= 0 and all(x["seed"] == y["seed"] for x,y in zip(a,b))
                result.append(dict(pair=pair, threshold_px=tau, before=early, after=late,
                                   improved=sum(d > 0 for d in diff), unchanged=diff.count(0),
                                   mean_gain=sum(diff)/N, min_gain=min(diff), max_gain=max(diff),
                                   variance_change=variance([r["inliers"] for r in b]) -
                                                   variance([r["inliers"] for r in a])))
    return result


def generate(dest, images):
    features = [p.my_sift(p.to_gray(im), 2500, variant="v0") for im in images]
    runs, summary = records(dest / "runs.csv"), records(dest / "table.csv")
    observed = {(*key(r), int(r["repeat"])): r for r in runs}
    groups = {key(r): r for r in summary}
    expected = [(pair, t, tau) for pair in PAIRS for t in BUDGETS for tau in THRESHOLDS]
    assert len(runs) == len(observed) == 180
    assert len(summary) == 18 and list(groups) == expected
    models, details = {}, {}
    for i, pair in enumerate(PAIRS):
        src, dst = p.matched_points(features[i], features[i+1], 0.8)
        for r in range(N):
            seed = N*i + r
            for budget, tau, data, model in sweep(src, dst, seed):
                k = pair, budget, tau, r
                row = observed[k]
                assert seed == int(row["seed"]) and data["inliers"] == int(row["inliers"]), k
                details[k] = dict(pair=pair, trials=budget, threshold_px=tau, repeat=r, seed=seed, **data)
                models[f"{pair}/{budget}/{tau}/{seed}"] = model
            for t in BUDGETS:
                for fixed in THRESHOLDS:
                    # The winner at each threshold must maximize its own support.
                    scores = [details[pair,t,s,r][f"within_{fixed}px"] for s in THRESHOLDS]
                    assert max(scores) == details[pair,t,fixed,r]["inliers"]
                counts = [details[pair,t,s,r]["inliers"] for s in THRESHOLDS]
                assert sorted(counts) == counts
        print(f"{pair}: verified all 90 runs on {len(src)} matches.", flush=True)
    stats = [group_stats([details[(*k,r)] for r in range(N)], groups[k]) for k in expected]
    assert len(models) == 180
    write_table(dest / "audit_runs.csv", [details[k] for k in observed])
    write_table(dest / "diagnostics.csv", stats)
    write_table(dest / "paired_changes.csv", paired_changes(details))
    write_json(dest / "models.json", models)
