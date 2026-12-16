"""Canvas geometry, projected area and sensitivity to RANSAC seeds."""
import numpy as np
from PIL import Image

import pipeline as p
from experiments import write_table, write_json
from . import records, read_json


NAMES = ("first", "middle")


def quad_area(q):
    """Two triangle determinants, independent of experiments.polygon_area()."""
    a, b, c = q[1:] - q[0]
    return (abs(a[0]*b[1] - a[1]*b[0]) + abs(b[0]*c[1] - b[1]*c[0])) / 2


def on_plane(xy, frame, ref, pairwise):
    """Move points a single frame at a time. Solve H p = q for reverse steps."""
    v = np.column_stack((xy, np.ones(len(xy)))).T
    while frame != ref:
        if frame < ref:
            v = pairwise[frame] @ v
            frame += 1
        else:
            frame -= 1
            v = np.linalg.solve(pairwise[frame], v)
        if np.min(v[2]) <= 0 <= np.max(v[2]):
            raise ValueError("The quadrilateral intersects the projective horizon")
        v /= v[2]
    return v[:2].T


def measure(images, cfg, pairwise, ref):
    """Check both the unshifted and canvas representations for all three frames."""
    w, h = cfg["size"]
    src = np.array([[0., 0.], [w-1., 0.], [w-1., h-1.], [0., h-1.]])
    original = (w-1)*(h-1)
    corners = [on_plane(src, i, ref, pairwise) for i in range(3)]
    points = np.vstack(corners)
    lo = np.floor(points.min(axis=0)).astype(int)
    hi = np.ceil(points.max(axis=0)).astype(int)
    width, height = map(int, hi-lo+1)
    ratios = np.array([quad_area(q) / original for q in corners])
    assert ratios[ref] == 1
    # Check the pipeline's matrix products against sequential point transport.
    to_ref = p.chain_homographies(pairwise, ref)
    shape, placed = p.panorama_canvas(images, to_ref)
    assert shape == (height, width)
    for i, q in enumerate(corners):
        np.testing.assert_allclose(p.project(to_ref[i], src), q, atol=1e-8, rtol=0)
        np.testing.assert_allclose(p.project(placed[i], src), q-lo, atol=1e-8, rtol=0)
        np.testing.assert_allclose(quad_area(q-lo), quad_area(q), atol=1e-7, rtol=0)
    metrics = dict(reference=NAMES[ref], index=ref, first_area_ratio=float(ratios[0]),
                   last_area_ratio=float(ratios[-1]), canvas_width=width,
                   canvas_height=height, canvas_pixels=width*height)
    return metrics, to_ref, placed, corners, ratios, lo, hi


def details(cfg, pairwise, measured, folder):
    base = records(folder / "table.csv")
    raw = read_json(folder / "footprints.json")
    assert len(base) == 2 and len(raw) == 6
    h0 = pairwise[0]
    areas, strips, bounds = [], [], []
    w, h = cfg["size"]
    original = (w-1)*(h-1)
    edges = np.linspace(0, w-1, 5)
    xy = np.array([[[x, 0], [x, h-1]] for x in edges], dtype=float)
    for ref, (metrics, to_ref, placed, corners, ratios, lo, hi) in enumerate(measured):
        for k, v in metrics.items():
            if isinstance(v, float):
                np.testing.assert_allclose(float(base[ref][k]), v, rtol=1e-12)
            else:
                assert str(v) == base[ref][k]
        for i, q in enumerate(corners):
            saved = raw[3*ref + i]
            assert (saved["reference"], saved["frame"]) == (ref, i)
            np.testing.assert_allclose(saved["canvas_corners"], q-lo, rtol=0, atol=1e-8)
            np.testing.assert_allclose(saved["area_ratio"], ratios[i], rtol=1e-12)
            # Equal-width strips have equal area before projection. Measure how
            # non-uniformly they expand across the frame after projection.
            lines = on_plane(xy.reshape(-1, 2), i, ref, pairwise).reshape(xy.shape)
            strip_areas = []
            for col, (left, right) in enumerate(zip(lines, lines[1:])):
                quad = np.array([left[0], right[0], right[1], left[1]])
                a = quad_area(quad)
                strip_areas.append(a)
                strips.append(dict(reference=NAMES[ref], frame=i, quarter=col+1,
                                   x_min=edges[col], x_max=edges[col+1], projected_area_px2=a,
                                   area_ratio=a/(original/4), fraction_of_frame=a/quad_area(q)))
            np.testing.assert_allclose(sum(strip_areas), quad_area(q), rtol=1e-12)
            M = to_ref[i] / to_ref[i][2, 2]
            den = np.column_stack((xy.reshape(-1, 2), np.ones(10))) @ M[2]
            assert den.min() > 0
            areas.append(dict(reference=NAMES[ref], frame=i, src_frame=cfg["src_frames"][i],
                              source_area_px2=original, projected_area_px2=quad_area(q),
                              area_ratio=ratios[i], left_edge_px=np.linalg.norm(q[3]-q[0]),
                              right_edge_px=np.linalg.norm(q[2]-q[1]), w_min=den.min(), w_max=den.max()))
        # Both frames of reference give the same geometry after a change of plane.
        for m, n in zip(measured[0][1], to_ref):
            a = (np.eye(3) if ref == 0 else h0) @ m
            np.testing.assert_allclose(a/a[2,2], n/n[2,2], rtol=1e-11, atol=1e-10)
        bounds.append(dict(**metrics, max_end_ratio=max(ratios[0], ratios[-1]),
                           xmin=int(lo[0]), ymin=int(lo[1]), xmax=int(hi[0]), ymax=int(hi[1]),
                           to_ref=[m.tolist() for m in to_ref], to_canvas=[m.tolist() for m in placed]))
    write_table(folder/"areas.csv", areas)
    write_table(folder/"quarters.csv", strips)
    write_json(folder/"bounds.json", bounds)
    print("All six projected quadrilaterals, strip sums, references and canvas limits agree.")


def seed_study(images, cfg, seeds, folder):
    feats = [p.my_sift(p.to_gray(im), cfg["max_features"], variant=cfg["variant"]) for im in images]
    matches = [p.matched_points(a, b, cfg["ratio"]) for a, b in zip(feats, feats[1:])]
    recorded = read_json(folder / "pairs.json")
    assert [len(x) for x, _ in matches] == [r["matches"] for r in recorded]
    trials = []
    for seed in seeds:
        trial = dict(base_seed=seed, status="ok", inliers_01=None, inliers_12=None,
                     first_area_0=None, first_area_2=None, first_canvas_px=None,
                     middle_area_0=None, middle_area_2=None, middle_canvas_px=None,
                     max_end_decrease_pct=None, canvas_decrease_pct=None)
        try:
            fits = [p.fit_ransac(a, b, cfg["ransac_threshold_px"], seed+i,
                                 max_trials=cfg["max_trials"], normalize=cfg["normalize"],
                                 refit=cfg["refit"], adaptive=cfg["adaptive"])
                    for i, (a, b) in enumerate(matches)]
            pairwise = [f.H for f in fits]
            if seed == cfg["seed"]:
                for fit, saved in zip(fits, recorded):
                    np.testing.assert_array_equal(fit.H, saved["H"])
                    assert int(fit.mask.sum()) == saved["inliers"]
            trial.update(inliers_01=int(fits[0].mask.sum()), inliers_12=int(fits[1].mask.sum()))
            max_ratio, canvas = [], []
            for ref, name in enumerate(NAMES):
                m = measure(images, cfg, pairwise, ref)[0]
                first, last = m["first_area_ratio"], m["last_area_ratio"]
                max_ratio.append(max(first, last))
                canvas.append(m["canvas_pixels"])
                trial[name+"_area_0"], trial[name+"_area_2"] = first, last
                trial[name+"_canvas_px"] = canvas[-1]
            trial.update(max_end_decrease_pct=100*(1-max_ratio[1]/max_ratio[0]),
                         canvas_decrease_pct=100*(1-canvas[1]/canvas[0]))
        except (ValueError, np.linalg.LinAlgError) as err:
            trial["status"] = str(err)
        trials.append(trial)
    write_table(folder/"seed_runs.csv", trials)
    successful = [r for r in trials if r["status"] == "ok"]
    if not successful:
        raise ValueError("All trials failed")
    summary = []
    for key in ("first_area_0", "first_area_2", "middle_area_0", "middle_area_2",
                "first_canvas_px", "middle_canvas_px", "max_end_decrease_pct", "canvas_decrease_pct"):
        vals = np.array([r[key] for r in successful])
        summary.append(dict(metric=key, valid=len(vals), total=len(seeds),
                            minimum=vals.min(), median=np.median(vals), maximum=vals.max(),
                            mean=vals.mean(), sample_std=vals.std(ddof=1) if len(vals)>1 else None,
                            decreases=int((vals>0).sum()) if key.endswith("_pct") else None))
    write_table(folder/"sensitivity.csv", summary)
    print(f"Baseline H and inliers reproduced. Valid seed comparisons: {len(successful)}/{len(seeds)}")


def coverage(measured, folder, images, render):
    """Rasterize convex polygons in row blocks and verify the inverse warp mask."""
    records = []
    for metrics, _, placed, corners, _, lo, hi in measured:
        name = metrics["reference"]
        width, height = metrics["canvas_width"], metrics["canvas_height"]
        support = np.zeros((height, width), dtype=bool)
        # All six source quads have the same vertex winding after projection.
        for q in corners:
            q = q - lo
            for top in range(0, height, 64):
                bot = min(top+64, height)
                y, x = np.ogrid[top:bot, :width]
                valid = np.ones((bot-top, width), dtype=bool)
                for (x0, y0), (dx, dy) in zip(q, np.roll(q, -1, axis=0)-q):
                    valid &= dx*(y-y0)-dy*(x-x0) >= -1e-7
                support[top:bot] |= valid
        n = int(support.sum())
        total = width*height
        records.append(dict(reference=name, canvas_pixels=total, covered_pixels=n,
                            unused_pixels=total-n, covered_pct=n*100/total))
        if render:
            rgb, inside = p.render_panorama(images, placed, (height, width),
                                            p.inverse_warp, interpolation="bilinear", band=None)
            np.testing.assert_array_equal(inside, support)
            path = folder / (name+".png")
            Image.fromarray(rgb).save(path)
            del rgb, inside
        print(f"{name}: {n:,} pixels inside projected frames / {total:,} canvas pixels")
    write_table(folder/"coverage.csv", records)



def generate(folder, images):
    plan = read_json(folder / "prediction.json")
    cfg = plan["conditions"]
    pairwise = [np.array(r["H"]) for r in read_json(folder / "pairs.json")]
    measured = [measure(images, cfg, pairwise, ref) for ref in cfg["reference"]]
    details(cfg, pairwise, measured, folder)
    seed_study(images, cfg, plan["checks"]["seeds"], folder)
    coverage(measured, folder, images, True)
