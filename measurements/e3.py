"""Independent reprojection checks and four-point support for the submitted annotations."""
import numpy as np

import pipeline as p
from experiments import write_table
from . import read_json, records


PAIRS = ("0-1", "1-2")
CONDITIONS = [(norm, method) for norm in (False, True) for method in ("four", "refit")]


def project(H, xy):
    """Independent scalar-form reprojection and homogeneous division."""
    x, y = np.asarray(xy, dtype=float).T
    bottom = H[2, 0]*x + H[2, 1]*y + H[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (H[0, 0]*x + H[0, 1]*y + H[0, 2]) / bottom
        v = (H[1, 0]*x + H[1, 1]*y + H[1, 2]) / bottom
    return np.column_stack((u, v))


def distances(H, src, dst):
    return np.hypot(*(project(H, src) - dst).T)


def design_range(src, dst, normalized):
    """Largest column L2 norm divided by smallest, not an SVD condition number."""
    def centered(xy):
        a = xy - xy.mean(axis=0)
        scale = np.sqrt(2) / np.hypot(*a.T).mean()
        return a * scale

    if normalized:
        src, dst = centered(src), centered(dst)
    xyz = np.c_[src, np.ones(len(src))]
    zeros = np.zeros_like(xyz)
    A = np.vstack((np.c_[xyz, zeros, -xyz*dst[:, :1]],
                   np.c_[zeros, xyz, -xyz*dst[:, 1:]]))
    sizes = np.linalg.norm(A, axis=0)
    return float(np.max(sizes) / np.min(sizes))


def summarize(reps):
    """Average exactly five independent-of-fitting labels per pair, no trimming."""
    data = []
    for pair in (*PAIRS, "pooled"):
        for norm, model in CONDITIONS:
            values = [r for r in reps if (pair == "pooled" or r["pair"] == pair)
                      and (r["normalized"], r["model"]) == (norm, model)]
            metrics = np.array([np.mean([r["mean_error_px"] for r in values if r["base_seed"] == seed])
                                for seed in range(10)])
            assert len(values) == (20 if pair == "pooled" else 10)
            data.append(dict(pair=pair, normalized=norm, model=model, checks=10 if pair == "pooled" else 5,
                             mean_error_px=metrics[0], seeds=len(metrics),
                             repeat_mean_px=metrics.mean(), repeat_median_px=np.median(metrics),
                             repeat_min_px=metrics.min(), repeat_max_px=metrics.max(),
                             repeat_sd_px=metrics.std(ddof=1)))
    return data


def compare_conditions(reps):
    data = []
    for pair in (*PAIRS, "pooled"):
        for base in range(10):
            subset = [r for r in reps if (r["pair"] == pair or pair == "pooled")
                      and r["base_seed"] == base]
            def mean(norm, model):
                return np.mean([r["mean_error_px"] for r in subset
                                if (r["normalized"], r["model"]) == (norm, model)])
            raw4, raw_all, norm4, norm_all = [mean(*k) for k in CONDITIONS]
            data.append(dict(pair=pair, base_seed=base, raw_four_px=raw4, raw_refit_px=raw_all,
                             norm_four_px=norm4, norm_refit_px=norm_all,
                             refit_gain_raw_px=raw4-raw_all, refit_gain_norm_px=norm4-norm_all,
                             normalization_gain_four_px=raw4-norm4,
                             normalization_gain_refit_px=raw_all-norm_all,
                             refit_gain_norm_percent=100*(1-norm_all/norm4)))
    return data


def generate(dest, images, checks):
    table, errors, Hs = records(dest / "table.csv"), records(dest / "errors.csv"), read_json(dest / "models.json")
    assert len(table) == len(Hs) == 8 and len(errors) == 40
    features = [p.my_sift(p.to_gray(rgb), 2500, variant="v0") for rgb in images]
    reports, projections, diagnostics, support, samples = [], [], [], [], []
    for i, pair in enumerate(PAIRS):
        src, dst = p.matched_points(features[i], features[i+1], 0.8)
        data = np.array(checks[pair], dtype=float)
        start, end = data[:, :2], data[:, 2:]
        # Check for exact coincidences after annotation. Never filter matches or labels.
        coincidences = sum(np.any(np.all(np.c_[src, dst] == pt, axis=1)) for pt in data)
        for base in range(10):
            seed = base + i
            rng = np.random.default_rng(seed)
            draws = np.array([rng.choice(len(src), size=4, replace=False) for _ in range(500)])
            fit_by_norm = {}
            for norm in (False, True):
                # The algorithm receives only feature matches, never the check points.
                fit = p.fit_ransac(src, dst, 3.0, seed, max_trials=500,
                                   normalize=norm, adaptive=False)
                fit_by_norm[norm] = fit
                assert fit.trials == len(draws)
                ids = draws[fit.winning_trial - 1]
                np.testing.assert_allclose(p.dlt(src[ids], dst[ids], norm), fit.sample_H)
                assert np.array_equal(distances(fit.sample_H, src, dst) <= 3, fit.sample_mask)
                mask = fit.sample_mask
                np.testing.assert_allclose(p.dlt(src[mask], dst[mask], norm), fit.H)
                assert np.array_equal(distances(fit.H, src, dst) <= 3, fit.mask)
                key = dict(pair=pair, normalized=norm)
                for model, H in (("four", fit.sample_H), ("refit", fit.H)):
                    subset = ids if model == "four" else np.flatnonzero(mask)
                    estimated = project(H, start)
                    err = distances(H, start, end)
                    assert np.isfinite(err).all()
                    lower_count = int((src[subset, 1] >= images[i].shape[0] / 2).sum())
                    reports.append(dict(**key, model=model, base_seed=base, seed=seed,
                                        winning_trial=fit.winning_trial, inliers_used=len(subset),
                                        upper_half_fit_points=len(subset)-lower_count,
                                        lower_half_fit_points=lower_count,
                                        mean_error_px=float(err.mean())))
                    if base != 0:
                        continue
                    pref = f"{pair}/{norm}/{model}"
                    np.testing.assert_allclose(H, Hs[pref], rtol=1e-11, atol=1e-10)
                    def relevant(r):
                        return (r["pair"], r["normalized"], r["model"]) == (pair, str(norm), model)
                    row, = [r for r in table if relevant(r)]
                    assert int(row["inliers_used"]) == len(subset) and int(row["checks"]) == 5
                    np.testing.assert_allclose(err.mean(), float(row["mean_error_px"]), atol=1e-9, rtol=0)
                    details = [r for r in errors if relevant(r)]
                    assert len(details) == 5
                    for j, r in enumerate(details):
                        assert int(r["point"]) == j
                        assert [float(r[k]) for k in ("x", "y", "x_prime", "y_prime")] == checks[pair][j]
                        assert abs(err[j]-float(r["error_px"])) < 1e-9
                        u, v = estimated[j]
                        projections.append(dict(**key, model=model, landmark=j+1,
                                                x=start[j, 0], y=start[j, 1], x_prime=end[j, 0],
                                                y_prime=end[j, 1], projected_x=u, projected_y=v,
                                                dx=u-end[j, 0], dy=v-end[j, 1], error_px=err[j]))
                    diagnostics.append(dict(**key, model=model, seed=seed, matches=len(src),
                                            trials=fit.trials, winning_trial=fit.winning_trial,
                                            fit_points=len(subset), pre_refit_inliers=int(mask.sum()),
                                            post_refit_inliers=int(fit.mask.sum()),
                                            source_y_min=src[subset, 1].min(), source_y_max=src[subset, 1].max(),
                                            lower_half_fit_points=lower_count,
                                            design_column_norm_ratio=design_range(src[subset], dst[subset], norm),
                                            exact_check_match_coincidences=coincidences))
                if base == 0 and norm:
                    for j in np.flatnonzero(mask):
                        support.append(dict(pair=pair, match_id=int(j), x=src[j,0], y=src[j,1],
                                            x_prime=dst[j,0], y_prime=dst[j,1], winning_four=int(j in ids)))
            a, b = fit_by_norm[False], fit_by_norm[True]
            samples.append(dict(pair=pair, base_seed=base, seed=seed,
                                raw_winner=a.winning_trial, normalized_winner=b.winning_trial,
                                same_winning_trial=int(a.winning_trial == b.winning_trial),
                                changed_inlier_memberships=int(np.count_nonzero(a.sample_mask ^ b.sample_mask)),
                                max_four_projection_change_px=float(np.max(distances(
                                    a.sample_H, start, project(b.sample_H, start))))))
        print(f"{pair}: verified {len(src)} candidate matches and 10 seeds.", flush=True)

    for name, values in (("replicates", reports), ("totals", summarize(reports)),
                         ("comparison_by_seed", compare_conditions(reports)),
                         ("projections", projections), ("diagnostics", diagnostics),
                         ("sample_checks", samples), ("fit_support", support)):
        write_table(dest / (name + ".csv"), values)
    means = []
    for norm, kind in CONDITIONS:
        x, y = [float(next(r["mean_error_px"] for r in table
                           if (r["pair"], r["normalized"], r["model"]) == (pair, str(norm), kind)))
                for pair in PAIRS]
        means.append({"normalized": norm, "model": kind, "mean_0-1_px": x,
                      "mean_1-2_px": y, "all_10_px": (x+y)/2})
    write_table(dest / "means.csv", means)
