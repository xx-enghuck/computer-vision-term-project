"""Controls for refitting, stopping, blending, canvas placement, splatting and cycle errors."""
import json

import numpy as np
from PIL import Image

import pipeline as p
from experiments import write_json, write_table
from . import records as read_rows, read_json

CFG = {"max_features": 2500, "tau": 3.0, "reference": 1}
SEEDS = tuple(range(0, 200, 20))


def edge_filtered(gray):
    """Control for improvements.refine_extrema, omitting just the location update.

    D. Lowe (2004), section 4.1. Keep the integer point after the same curvature
    criterion. Verify order, scores and membership against the combined option.
    """
    levels = []
    for size, gauss, sigmas in p.gaussian_octaves(gray):
        dogs = [b-a for a, b in zip(gauss, gauss[1:])]
        for s in range(1, 4):
            xy, score = p.dog_extrema(dogs, s, 0.01)
            x, y = xy.T
            d = dogs[s]
            v = d[y, x]
            xx = d[y, x+1] + d[y, x-1] - 2*v
            yy = d[y+1, x] + d[y-1, x] - 2*v
            xy2 = (d[y+1, x+1] + d[y-1, x-1] - d[y+1, x-1] - d[y-1, x+1]) * .25
            det = xx*yy - xy2**2
            keep = (det > 0) & ((xx+yy)**2 < 121/10 * det)
            refined, strength = p.dog_extrema(dogs, s, 0.01, refine=True)
            np.testing.assert_array_equal(strength, score[keep])
            assert np.all(np.abs(refined-xy[keep]) <= .5)
            if keep.any():
                levels.append(p.Level(gauss[s], xy[keep], score[keep], float(sigmas[s]), size))
    return levels


def features(gray, code, variant):
    if code == "harris":
        levels = p.harris_detector(gray)
    elif code == "edge":
        levels = edge_filtered(gray)
    else:
        levels = p.sift_detector(gray, refine=code == "refine")
    out = p.describe(levels, CFG["max_features"], variant)
    return out, sum(len(level.xy) for level in levels)


def transfer(H, xy):
    """Distance in the destination image. No point influences fitting."""
    a = np.column_stack((xy[:, :2], np.ones(len(xy)))) @ H.T
    err = np.hypot(a[:, 0]/a[:, 2]-xy[:, 2], a[:, 1]/a[:, 2]-xy[:, 3])
    np.testing.assert_allclose(err, p.reprojection_errors(H, xy[:, :2], xy[:, 2:]), atol=1e-9)
    return err


def check_cases(images, points, out):
    # No seed or point is discarded. Fail rather than publish a partial table.
    cases = [
        ("joint", "harris", "v0", .75, 500, False),
        ("joint", "harris", "v3", .75, 500, False),
        ("joint", "sift", "v0", .75, 500, False),
        ("joint", "sift", "v3", .75, 500, False),
        ("localize", "sift", "v0", .80, 500, False),
        ("localize", "edge", "v0", .80, 500, False),
        ("localize", "refine", "v0", .80, 500, False),
        ("stop", "sift", "v0", .75, 5000, True),
        ("stop", "sift", "v0", .75, 5000, False),
    ]
    feats, matches = {}, {}
    runs, means, summary, count_rows, models = [], [], [], [], {}
    for group, det, variant, ratio, limit, adaptive in cases:
        case = f"{group}_{det}_{variant}" + (("_adaptive" if adaptive else "_fixed") if group == "stop" else "")
        print(case, flush=True)
        tag = det, variant
        if tag not in feats:
            feats[tag] = []
            for idx, im in enumerate(images):
                data, n = features(p.to_gray(im), det, variant)
                feats[tag].append(data)
                count_rows.append(dict(detector=det, variant=variant, frame=idx,
                                       detections=n, descriptors=len(data[0])))
        if (tag, ratio) not in matches:
            f = feats[tag]
            matches[tag, ratio] = [p.matched_points(a, b, ratio) for a,b in zip(f, f[1:])]
        paired = matches[tag, ratio]
        trials = []
        for seed in SEEDS:
            mats, rows = [], []
            for i, (a, b) in enumerate(paired):
                pair = f"{i}-{i+1}"
                fit = p.fit_ransac(a, b, CFG["tau"], seed+i, max_trials=limit,
                                   adaptive=adaptive, normalize=True, refit=True)
                errors = transfer(fit.H, np.asarray(points[pair], dtype=float))
                mask = fit.mask
                np.testing.assert_array_equal(transfer(fit.H, np.column_stack((a,b))) <= CFG["tau"], mask)
                values = dict(case=case, base_seed=seed, pair=pair, detector=det, variant=variant,
                              ratio=ratio, max_trials=limit, adaptive=int(adaptive), attempted=fit.trials,
                              winner=fit.winning_trial, matches=len(a), inliers=int(mask.sum()),
                              upper_half_inliers=int((mask & (a[:,1]<360)).sum()), checks=len(errors),
                              mean_check_px=errors.mean())
                rows.append(values)
                mats.append(fit.H)
                models[f"{case}/{seed}/{pair}"] = fit.H.tolist()
            runs.extend(rows)
            def total(key):
                return sum(r[key] for r in rows)
            trials.append(dict(case=case, base_seed=seed, attempted=total("attempted"),
                               matches=total("matches"), inliers=total("inliers"),
                               inlier_pct=100*total("inliers")/total("matches"),
                               upper_half_inliers=total("upper_half_inliers"),
                               mean_check_px=total("mean_check_px")/len(rows)))
            if group == "joint" and seed == 0:
                shape, placed = p.panorama_canvas(images, p.chain_homographies(mats, 1))
                rgb, valid = p.render_panorama(images, placed, shape, p.inverse_warp, band=50)
                Image.fromarray(rgb).save(out / (case+".png"))
                del rgb, valid
        means.extend(trials)
        record = dict(case=case, runs=len(trials), matches=trials[0]["matches"])
        for k in ("attempted", "inliers", "inlier_pct", "upper_half_inliers", "mean_check_px"):
            vector = [v[k] for v in trials]
            record["avg_"+k] = np.mean(vector)
            record["sd_"+k] = np.std(vector, ddof=1)
            record["initial_"+k] = vector[0]
        summary.append(record)
    write_json(out / "models.json", models)
    write_table(out / "detection.csv", count_rows)
    write_table(out / "by_pair.csv", runs)
    write_table(out / "by_seed.csv", means)
    write_table(out / "controls.csv", summary)


def unnormalized(im, H, shape):
    """Accumulate forward bilinear votes. Keep the unnormalized image for comparison."""
    rgb = np.zeros((*shape, 3), np.float32)
    mass = np.zeros(shape, np.float32)
    for start in range(0, len(im), 96):
        y, x = np.mgrid[start:min(start+96,len(im)), :im.shape[1]].reshape(2,-1)
        xy = p.project(H, np.column_stack((x, y)))
        bu, bv = np.floor(xy).astype(int).T
        for du, dv in ((0,0),(1,0),(0,1),(1,1)):
            u, v = bu+du, bv+dv
            c = (1-np.abs(xy[:,0]-u))*(1-np.abs(xy[:,1]-v))
            ok = (c > 0) & (u>=0) & (u<shape[1]) & (v>=0) & (v<shape[0])
            dst = (v[ok], u[ok])
            np.add.at(mass, dst, c[ok])
            np.add.at(rgb, dst, im[y[ok],x[ok]]*c[ok,None])
    return rgb, mass


def warp_audit(images, transforms, shape, out):
    # These are per-image comparisons before any blending. Exclude empty cells.
    rows = []
    for i, (im, H) in enumerate(zip(images, transforms)):
        raw, mass = unnormalized(im, H, shape)
        filled = mass > 0
        normal, mask = p.forward_warp(im, H, shape, "bilinear")
        np.testing.assert_array_equal(filled, mask > 0)
        np.testing.assert_array_equal(raw[filled]/mass[filled,None], normal[filled])
        base = p.to_uint8(normal[filled]).astype(float)
        alt = p.to_uint8(raw[filled]).astype(float)
        rows.append(dict(frame=i, filled=int(filled.sum()), mean_with_division=base.mean(),
                         mean_no_division=alt.mean(), mean_abs_change=np.abs(base-alt).mean(),
                         changed_pixels=int((alt!=base).any(axis=1).sum())))
        del normal, mask, base, alt, raw, mass
    write_table(out/"splat.csv",rows)


def check_blends(images, transforms, shape, out, experiments):
    # Reuse E6's metric on a fixed support. The full canvas, frames and H are identical.
    rows=[]
    for kind in ("full","50","center"):
        center = kind == "center"
        band = 50 if kind=="50" else None
        rgb = np.zeros((*shape,3),np.float32)
        total = np.zeros(shape,np.float32)
        count, mismatch, mixed = 0, 0., 0
        selector = p.warped_layers(images,transforms,shape,p.inverse_warp,"bilinear",center)
        for layer, weight, right in selector:
            same = (total>0) & (weight>0)
            err = np.abs(rgb[same]-layer[same]).mean(axis=1)
            alpha = p.alpha_blend(rgb,total,layer,weight,band=band,from_right=right,center=center)
            a = alpha[same]
            mismatch += (4*a*(1-a)*err).sum(dtype=np.float64)
            mixed += int(((a>.25) & (a<.75)).sum())
            count += len(a)
        valid = total>0
        result = p.to_uint8(rgb)
        if not center:
            np.testing.assert_array_equal(result,p.read_rgb(experiments / f"e6/band_{kind}.png"))
            src = next(r for r in read_rows(experiments / "e6/table.csv") if r["band_px"]==kind)
            np.testing.assert_allclose(mismatch/count, float(src["mixed_disagreement_rgb"]), atol=1e-6)
        else:
            Image.fromarray(result).save(out/"center.png")
        rows.append(dict(blend=kind,overlap_samples=count,near_equal_weights=mixed,
                         near_equal_pct=100*mixed/count,mixed_disagreement_rgb=mismatch/count,
                         covered=int(valid.sum()), valid_black=int((valid & (result==0).all(axis=2)).sum())))
    write_table(out/"blends.csv",rows)
    # Clip the same union to two counterfactual output rectangles, with no refitting.
    h,w = images[1].shape[:2]
    dx,dy = np.rint(transforms[1][:2,2]).astype(int)
    full = int(valid.sum())
    tallies = []
    for name,n in (("union",full), ("unshifted_same_size",int(valid[dy:,dx:].sum())),
                   ("reference_only",int(valid[dy:dy+h,dx:dx+w].sum()))):
        tallies.append(dict(canvas=name,dx=int(dx),dy=int(dy),kept=n,lost=full-n,lost_pct=100*(full-n)/full))
    write_table(out/"canvas.csv",tallies)
    # Synthetic diagnostic only. A valid black pixel is invisible to an RGB>0 test.
    test = np.full((5,5,3),128,np.uint8)
    test[2,2]=0
    black,weight = p.inverse_warp(test,np.eye(3),(5,5))
    assert weight.sum()==25 and (black!=0).any(axis=2).sum()==24
    write_json(out/"black_test.json",dict(synthetic=True,mask_count=int(weight.sum()),
                                         rgb_count=int((black!=0).any(axis=2).sum())))


def cycle_control(out, experiments):
    """Compare the independent reverse fit to the purely algebraic inverse."""
    from experiments import cycle_error
    obs=read_rows(experiments / "e7/pairs.csv")
    rows=[]
    for key in read_rows(experiments / "e7/table.csv"):
        fwd, rev = np.eye(3), np.eye(3)
        for pair in obs:
            if pair["stride"]==key["stride"] and int(pair["end_src"])<=int(key["common_last_src"]):
                fwd = np.array(json.loads(pair["H"])) @ fwd
                rev = rev @ np.array(json.loads(pair["H_reverse"]))
                fwd /= np.linalg.norm(fwd)
                rev /= np.linalg.norm(rev)
        frame=dict(width=1280,height=720,src_frame=int(key["common_last_src"]))
        actual=cycle_error(frame,fwd,rev)
        trivial=cycle_error(frame,fwd,np.linalg.inv(fwd))
        np.testing.assert_allclose(actual,float(key["common_cycle_error_px"]),atol=1e-8)
        assert trivial < 1e-7
        rows.append(dict(stride=key["stride"],common_src=frame["src_frame"],independent_px=actual,
                         inverse_only_px=trivial))
    write_table(out/"cycle.csv",rows)


def prepare_controls(images, out, experiments):
    warp_H=[np.array(r["H"]) for r in json.loads((experiments / "e5/pairs.json").read_text())]
    blend_H=[np.array(r["H"]) for r in json.loads((experiments / "e6/pairs.json").read_text())]
    np.testing.assert_array_equal(warp_H,blend_H)
    shape, placed=p.panorama_canvas(images,p.chain_homographies(warp_H,CFG["reference"]))
    check_blends(images,placed,shape,out,experiments)
    warp_audit(images,placed,shape,out)
    cycle_control(out, experiments)


def system(xy):
    a, A = p.normalize_points(xy[:,:2])
    b, B = p.normalize_points(xy[:,2:])
    u = np.column_stack((a,np.ones(len(a))))
    z = np.zeros_like(u)
    R = np.empty((len(a)*2,9))
    R[0::2] = np.column_stack((u,z,-u*b[:,0,None]))
    R[1::2] = np.column_stack((z,u,-u*b[:,1,None]))
    return R,A,B


def compare_solvers(checks, experiments, out):
    rows=[]
    support=read_rows(experiments / "e3/fit_support.csv")
    for pair in ("0-1","1-2"):
        test=np.array(checks[pair],dtype=float)
        for kind in ("four","refit"):
            obs=np.array([[float(row[k]) for k in ("x","y","x_prime","y_prime")]
                          for row in support if row["pair"]==pair and
                          (kind=="refit" or int(row["winning_four"]))])
            R,T,U=system(obs)
            H=p.dlt(obs[:,:2],obs[:,2:])
            base=p.project(H,test[:,:2])
            for name,h in (("lecture_eigen", np.linalg.eigh(R.T@R)[1][:,0]),
                           ("svd_full",np.linalg.svd(R,full_matrices=True)[2][-1]),
                           ("svd_reduced",np.linalg.svd(R,full_matrices=False)[2][-1])):
                alt=np.linalg.solve(U,h.reshape(3,3)@T)
                diff=np.linalg.norm(p.project(alt,test[:,:2])-base,axis=1)
                if kind!="four" or name!="svd_reduced":
                    assert diff.max()<1e-6
                rows.append(dict(pair=pair, model=kind, points=len(obs), solver=name,
                                 norm_Ah=np.linalg.norm(R@h), mean_check_px=transfer(alt,test).mean(),
                                 max_projection_difference_px=diff.max()))
    write_table(out / "solvers.csv",rows)



def generate(root):
    experiments = root / "experiments"
    out = root / "discussion"
    measures = out / "measurements"
    measures.mkdir(parents=True, exist_ok=True)
    images = [p.read_rgb(im) for im in p.frame_paths(root / "set1_frames")]
    checks = read_json(experiments / "e3/checkpoints_used.json")
    check_cases(images, checks, measures)
    compare_solvers(checks, experiments, out)
    prepare_controls(images, measures, experiments)
    comparison = read_rows(measures / "by_pair.csv")
    for row in read_rows(experiments / "e3/table.csv"):
        if row["normalized"] == "True" and row["model"] == "refit":
            run, = (r for r in comparison if r["case"]=="localize_sift_v0"
                    and r["base_seed"]=="0" and r["pair"]==row["pair"])
            np.testing.assert_allclose(float(run["mean_check_px"]), float(row["mean_error_px"]), atol=1e-9)
