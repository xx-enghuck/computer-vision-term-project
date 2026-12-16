"""Warping coverage from image supports and forward pixel footprints."""
import csv

import numpy as np
from PIL import Image

import experiments as exp
import pipeline as p
from . import pixels, read_json


METHODS = [(warp, interp) for warp in ("forward", "inverse")
           for interp in ("nearest", "bilinear")]
# Fixed after viewing the panoramas. These coordinates illustrate the edge case.
CROP = (3030, 680, 96, 96)  # left, top, width, height
POINT = (3079, 729)  # a forward-bilinear hole near the centre of the crop


def mapped(H, x, y):
    """Direct inhomogeneous formulas, without the project's project() helper."""
    a, b, c = H
    scale = c[0]*x + c[1]*y + c[2]
    return (a[0]*x + a[1]*y + a[2])/scale, (b[0]*x + b[1]*y + b[2])/scale


def back_support(H, frame, shape):
    """Test the whole canvas by inverse coordinates, without polygon clipping."""
    dst_h, dst_w = shape
    h, w = frame.shape[:2]
    inside = np.zeros(shape, bool)
    inv = np.linalg.inv(H)
    for top in range(0, dst_h, 128):
        block = inside[top:top + 128]
        yy, xx = np.ogrid[top:top + len(block), :dst_w]
        u, v = mapped(inv, xx, yy)
        block[:] = (u >= -1e-8) & (u <= w-1+1e-8) & (v >= -1e-8) & (v <= h-1+1e-8)
    return inside


def scatter_masks(H, frame, shape):
    """Count hits, using floor and ceil to omit zero-weight neighbours.

    Also find the closest projected source centre to POINT in max norm.
    Bilinear deposition is positive exactly when this distance is < 1.
    """
    h, w = frame.shape[:2]
    nearest, linear = np.zeros(shape, bool), np.zeros(shape, bool)
    best = (float("inf"),)
    for top in range(0, h, 128):
        yy, xx = np.ogrid[top:min(top+128, h), :w]
        u, v = mapped(H, xx, yy)
        dist = np.maximum(abs(u-POINT[0]), abs(v-POINT[1]))
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        best = min(best, (float(dist[i, j]), int(j), top+int(i), float(u[i, j]), float(v[i, j])))

        def hit(mask, x, y):
            valid = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
            mask[y[valid].astype(int), x[valid].astype(int)] = True

        hit(nearest, np.rint(u), np.rint(v))
        for x in (np.floor(u), np.ceil(u)):
            for y in (np.floor(v), np.ceil(v)):
                hit(linear, x, y)
    assert not np.any(nearest & ~linear)
    return nearest, linear, best


def probe(images, transforms, best, out):
    """Explain one missed point with an exhaustive distance check and both RGBs."""
    u, v = POINT
    d, j, i, a, b = best[2]
    assert d == min(t[0] for t in best) and d >= 1
    H = transforms[2]
    x, y = mapped(np.linalg.inv(H), u, v)
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    source = images[2]
    around = []
    mix = np.zeros(3)
    for row in (y0, y0+1):
        for col in (x0, x0+1):
            px, py = mapped(H, col, row)
            coeff = (1-abs(col-x)) * (1-abs(row-y))
            mix += coeff * source[row, col]
            around.append(dict(source_xy=[col, row], canvas_xy=[px, py], inverse_weight=coeff,
                               source_rgb=source[row, col].tolist()))
    nn = source[round(y), round(x)].tolist()
    bl = np.rint(mix).astype(int).tolist()
    for mode, value in (("nearest", nn), ("bilinear", bl)):
        assert pixels(out / f"inverse_{mode}.png")[v, u].tolist() == value
        assert pixels(out / f"forward_{mode}_holes.png")[v, u]
    return dict(canvas_xy=[u, v], frame=2, inverse_xy=[x, y], source_corners=around,
                min_max_norm_px=d, closest_source_xy=[j, i], closest_projection_xy=[a, b],
                inverse_nearest_rgb=nn, inverse_bilinear_rgb=bl)


def self_test():
    """A valid black image and an exactly countable non-integer enlargement."""
    black = np.zeros((5, 5, 3), np.uint8)
    for scale, side, counts in ((1, 5, (0, 0, 0, 0)), (2.5, 11, (96, 72, 0, 0))):
        H = np.diag([scale, scale, 1.])
        shape = (side, side)
        valid = exp.projected_support([black], [H], shape)
        assert valid.all()
        for (warp, interp), expected in zip(METHODS, counts):
            render = p.forward_warp if warp == "forward" else p.inverse_warp
            rgb, covered = p.render_panorama([black], [H], shape, render, interpolation=interp)
            assert not rgb.any() and int((valid & ~covered).sum()) == expected


def check(images, pairwise, out):
    shape, Hs = exp.middle_canvas(images, pairwise)
    np.testing.assert_allclose(Hs[0], Hs[1] @ pairwise[0])
    np.testing.assert_allclose(Hs[2] @ pairwise[1], Hs[1], atol=1e-9)
    supports, scatter, best = [], [], []
    for image, H in zip(images, Hs):
        valid = back_support(H, image, shape)
        np.testing.assert_array_equal(valid, exp.projected_support([image], [H], shape))
        nn, bl, closest = scatter_masks(H, image, shape)
        supports.append(valid)
        scatter.append(dict(nearest=nn, bilinear=bl))
        best.append(closest)

    layers = np.sum(supports, axis=0, dtype=np.uint8)
    valid = layers > 0
    np.testing.assert_array_equal(valid, exp.projected_support(images, Hs, shape))
    Image.fromarray(valid).save(out / "support.png")
    x, y, w, h = CROP
    roi = np.s_[y:y+h, x:x+w]
    assert valid[roi].sum() == w*h and np.all(layers[roi] == 1)
    assert supports[2][roi].all()
    with (out / "table.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(METHODS)
    total = int(valid.sum())
    rows, details = [], []
    for row, (warp, interp) in zip(table, METHODS):
        assert (row["warp"], row["interpolation"]) == (warp, interp)
        render = p.forward_warp if warp == "forward" else p.inverse_warp
        hits = []
        for k, (image, H, footprint) in enumerate(zip(images, Hs, supports)):
            hit = scatter[k][interp] if warp == "forward" else footprint
            _, weight = render(image, H, shape, interp)
            np.testing.assert_array_equal(hit, weight > 0)
            hits.append(hit)
        covered = np.logical_or.reduce(hits)
        holes = valid & ~covered
        n = int(holes.sum())
        np.testing.assert_array_equal(holes, pixels(out / f"{warp}_{interp}_holes.png"))
        assert int(row["expected_pixels"]) == total and int(row["holes"]) == n
        assert float(row["hole_fraction"]) == n / total
        cols = np.nonzero(holes)[1]
        rows.append(dict(warp=warp, interpolation=interp, support=total, filled_inside=total-n,
                         holes=n, hole_percent=round(n*100/total, 7),
                         holes_single=int((holes & (layers == 1)).sum()),
                         holes_overlap=int((holes & (layers > 1)).sum()),
                         hits_outside=int((covered & ~valid).sum()), crop_holes=int(holes[roi].sum()),
                         min_hole_x=int(cols.min()) if n else None, max_hole_x=int(cols.max()) if n else None))
        for k, (footprint, hit) in enumerate(zip(supports, hits)):
            missed = footprint & ~hit
            final = missed & holes
            xs = np.nonzero(final)[1]
            details.append(dict(warp=warp, interpolation=interp, frame=k,
                                projected_pixels=int(footprint.sum()),
                                holes_before_compositing=int(missed.sum()),
                                filled_by_other_frames=int((missed & covered).sum()),
                                holes_after_inside_frame=int(final.sum()),
                                min_final_hole_x=int(xs.min()) if len(xs) else None,
                                max_final_hole_x=int(xs.max()) if len(xs) else None))

    nn = pixels(out / "inverse_nearest.png")
    bl = pixels(out / "inverse_bilinear.png")
    diff = valid & np.any(nn != bl, axis=2)
    geometry = dict(canvas_width=shape[1], canvas_height=shape[0], reference_frame=1,
                    source_to_canvas=[H.tolist() for H in Hs],
                    pixels_by_number_of_projected_frames=np.bincount(layers.ravel(), minlength=4).tolist(),
                    support=total, inverse_changed_rgb_pixels=int(diff.sum()),
                    crop_xywh=list(CROP), crop_support=int(valid[roi].sum()),
                    example=probe(images, Hs, best, out))
    exp.write_table(out / "coverage.csv", rows)
    exp.write_table(out / "by_frame.csv", details)
    exp.write_json(out / "geometry.json", geometry)
    print(f"{total:,} pixels in the union. Holes: {[r['holes'] for r in rows]}")
    print("Back-projection and polygon support agree for all frames.")
    print("All 12 per-frame masks and four saved panorama hole masks match exactly.")



def generate(out, images):
    pairs = read_json(out / "pairs.json")
    self_test()
    check(images, [np.array(r["H"]) for r in pairs], out)
