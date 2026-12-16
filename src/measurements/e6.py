"""Blend widths, seam samples and ghosting probes on a shared canvas."""
import numpy as np

import experiments as exp
import pipeline as p
from . import pixels, read_json, records


BANDS = (0, 10, 50, 200, "full")
# Locations chosen after viewing the images. Each rectangle stays fixed across widths.
CROPS = ((1, 1170, 222, 160, 120), (2, 1750, 232, 160, 120), (2, 1734, 358, 160, 120))
SHELF = (1830, 269)  # horizontal jump from x to x+1
P = (1782, 418)  # bright motif from frame 1
Q = (1811, 430)  # displaced motif from frame 2


def independently_blend(before, existing, layer, incoming, band):
    """Evaluate the formula directly. All overlap runs in Set 1 are contiguous."""
    overlap = existing & incoming
    a = existing.astype(np.float32)
    mixed = clipped = 0
    spans, edges = [], []
    for y in np.flatnonzero(np.any(overlap, axis=1)):
        xs = np.flatnonzero(overlap[y])
        left, right = int(xs[0]), int(xs[-1])
        span = right - left
        assert span >= 1 and len(xs) == span + 1
        spans.append(span)
        mid = (left+right)/2
        if band == 0:
            weights = (xs < mid).astype(float)
        else:
            w = span if band == "full" else min(band, span)
            clipped += int(band != "full" and span < band)
            weights = np.clip((mid+w/2-xs)/w, 0, 1)
        assert weights[0] == 1 and weights[-1] == 0
        assert np.all(np.diff(weights) <= 0)
        mixed += int(((weights > 0) & (weights < 1)).sum())
        a[y, xs] = weights
        edges.append((y, int(np.ceil(mid))))
    # Weights outside the overlap preserve a single available input.
    y, x = np.array(edges).T
    assert (a[y, x-1] > 0.5).all() and (a[y, x] <= 0.5).all()
    w = a[overlap].astype(np.float64)
    first, second = before[overlap].astype(float), layer[overlap].astype(float)
    direct = w[:, None]*first + (1-w[:, None])*second
    discord = (4*w*(1-w)) * np.mean(np.abs(first-second), axis=1)
    metrics = dict(overlap_px=int(overlap.sum()), seam_rows=len(y), mixed_px=mixed,
                   clipped_rows=clipped, span_min_px=min(spans),
                   span_median_px=float(np.median(spans)), span_max_px=max(spans))
    return a, direct, overlap, (y, x), discord, metrics


def check_scores(row, summary):
    for k in ("band_px", "overlap_px", "added_frame", "seam_rows"):
        if k in row:
            assert str(summary[k]) == row[k]
    for k in ("mean_jump_rgb", "mixed_disagreement_rgb"):
        np.testing.assert_allclose(float(row[k]), summary[k], atol=5e-6, rtol=5e-7)


def center_control(old, new, alpha, edge):
    """Split the signed RGB step into a within-image term and an alpha-change term."""
    y, x = edge
    a0, a1 = alpha[y, x-1, None].astype(float), alpha[y, x, None].astype(float)
    mean_a = (a0+a1)/2
    l1, r1 = old[y, x-1].astype(float), old[y, x].astype(float)
    l2, r2 = new[y, x-1].astype(float), new[y, x].astype(float)
    fixed = mean_a*(r1-l1) + (1-mean_a)*(r2-l2)
    change = (a1-a0)*(l1+r1-l2-r2)/2
    return fixed, change


def stats(label, step, counts, jumps, disagreement):
    return dict(band_px=label, added_frame=step, **counts,
                mixed_percent=100*counts["mixed_px"]/counts["overlap_px"],
                mean_jump_rgb=float(np.mean(jumps)),
                mixed_disagreement_rgb=float(np.mean(disagreement)))


def sample(rgb, xy):
    x, y = xy
    return rgb[y, x].astype(int)


def probe(band, rgb, a):
    """Read the saved 8-bit image at the shelf and at the two cover positions."""
    x, y = SHELF
    l, r = sample(rgb, (x, y)), sample(rgb, (x+1, y))
    return dict(band_px=band, shelf_left_rgb=l.tolist(), shelf_right_rgb=r.tolist(),
                shelf_jump_8bit=float(np.mean(np.abs(l-r))),
                P_frame1_weight=round(float(a[P[1], P[0]]), 7),
                P_rgb=sample(rgb, P).tolist(),
                Q_frame2_weight=round(1-float(a[Q[1], Q[0]]), 7),
                Q_rgb=sample(rgb, Q).tolist())


def audit(layers, out):
    pooled, seams = records(out/"table.csv"), records(out/"seams.csv")
    assert len(pooled) == 5 and len(seams) == 10
    masks = np.stack([layer[1] > 0 for layer in layers])
    depth = masks.sum(axis=0)
    for i, x, y, w, h in CROPS:
        region = np.s_[y:y+h, x:x+w]
        assert masks[i][region].all() and masks[i-1][region].all()
        assert (depth[region] == 2).all()
    details, probes, ramps, controls = [], [], {}, []
    for order, band in enumerate(BANDS):
        panorama, total = layers[0][0].copy(), layers[0][1].copy()
        all_jumps, all_discord, fixed_rows, change_rows = [], [], [], []
        clipped = mixed = 0
        for i, (second, incoming, _) in enumerate(layers[1:], 1):
            before = panorama.copy()
            old, new = total > 0, incoming > 0
            a, direct, overlap, edge, disagreement, counts = independently_blend(
                before, old, second, new, band)
            actual = p.alpha_blend(panorama, total, second, incoming,
                                   band=None if band == "full" else band)
            np.testing.assert_array_equal(a, actual)
            np.testing.assert_array_equal(total > 0, old | new)
            np.testing.assert_array_equal(panorama[old & ~new], before[old & ~new])
            np.testing.assert_array_equal(panorama[new & ~old], second[new & ~old])
            np.testing.assert_allclose(panorama[overlap], direct, rtol=0, atol=4e-5)
            y, x = edge
            delta = panorama[y, x].astype(float)-panorama[y, x-1]
            fixed, change = center_control(before, second, a, edge)
            np.testing.assert_allclose(fixed+change, delta, rtol=0, atol=8e-5)
            fixed_rows.append(fixed)
            change_rows.append(change)
            jumps = np.abs(delta).mean(axis=1)
            info = stats(band, i, counts, jumps, disagreement)
            check_scores(seams[order*2+i-1], info)
            details.append(info)
            all_jumps.extend(jumps)
            all_discord.append(disagreement)
            clipped += counts["clipped_rows"]
            mixed += counts["mixed_px"]
            if i == 2:
                row = Q[1]
                for xx in np.flatnonzero(overlap[row]):
                    ramps.setdefault(int(xx), dict(y=row, x=int(xx)))[f"alpha_{band}"] = float(a[row, xx])

        discord = np.concatenate(all_discord)
        # The triple intersection is visited twice by sequential composition.
        assert len(discord) == int((depth >= 2).sum() + (depth == 3).sum())
        counts = dict(overlap_px=len(discord), seam_rows=len(all_jumps), mixed_px=mixed,
                      clipped_rows=clipped, span_min_px="", span_median_px="", span_max_px="")
        info = stats(band, "both", counts, all_jumps, discord)
        check_scores(pooled[order], info)
        details.append(info)
        fixed, change = np.vstack(fixed_rows), np.vstack(change_rows)
        # These means of absolute values do not add. Opposite signs can cancel.
        controls.append(dict(band_px=band, seam_rows=len(fixed),
                             observed_jump=float(np.mean(np.abs(fixed+change))),
                             same_alpha_jump=float(np.mean(np.abs(fixed))),
                             alpha_change_term=float(np.mean(np.abs(change))),
                             net_change=float(np.mean(np.abs(fixed+change)-np.abs(fixed)))))
        rgb = pixels(out / f"band_{band}.png")
        np.testing.assert_array_equal(rgb, p.to_uint8(panorama))
        probes.append(probe(band, rgb, a))
        print(f"width={str(band):>4}  mixed={mixed:>6}  J={info['mean_jump_rgb']:.6f}  "
              f"G={info['mixed_disagreement_rgb']:.6f}")

    exp.write_table(out/"diagnostics.csv", details)
    exp.write_table(out/"center_control.csv", controls)
    exp.write_table(out/"alpha_profiles.csv", list(ramps.values()))
    exp.write_table(out/"probes.csv", probes)
    locations = dict(canvas_wh=list(map(int, depth.shape[::-1])),
                     pixels_by_coverage=np.bincount(depth.ravel()).tolist(),
                     crops_step_xywh=CROPS, shelf_left_xy=SHELF, P_xy=P, Q_xy=Q,
                     second_overlap_row=Q[1], x_first=min(ramps), x_last=max(ramps),
                     center=(min(ramps)+max(ramps))/2, warped_inputs=[])
    for frame in (1, 2):
        rgb = p.to_uint8(layers[frame][0])
        locations["warped_inputs"].append(dict(frame=frame, P_rgb=sample(rgb, P).tolist(),
            Q_rgb=sample(rgb, Q).tolist(), shelf_left_rgb=sample(rgb, SHELF).tolist(),
            shelf_right_rgb=sample(rgb, (SHELF[0]+1, SHELF[1])).tolist()))
    exp.write_json(out/"locations.json", locations)



def generate(out, images):
    pairwise = [np.array(r["H"]) for r in read_json(out / "pairs.json")]
    shape, transforms = exp.middle_canvas(images, pairwise)
    layers = list(p.warped_layers(images, transforms, shape, p.inverse_warp))
    audit(layers, out)
