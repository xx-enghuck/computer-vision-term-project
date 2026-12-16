"""Detector diagnostics with two shelf models and known scale changes."""
import numpy as np

import pipeline as p
import test_pairs as tp
from experiments import write_table, write_json
from . import records


def with_octaves(gray, detector):
    """Reattach detector metadata. Check every descriptor against the actual run."""
    levels = (p.harris_detector if detector == "Harris" else p.sift_detector)(gray)
    xy, desc = p.describe(levels, max_features=2500, variant="v0")
    # The full detector returns a subset of the feature vectors for each level,
    # preserving the order of levels. Index these by both position and descriptor.
    meta = {}
    for lv in levels:
        positions, vectors = p.describe([lv], max_features=2500, variant="v0")
        for point, vec in zip(positions, vectors):
            key = (tuple(point), vec.tobytes())
            value = (int(np.log2(lv.pixel_size)), float(lv.sigma))
            if key in meta and meta[key] != value:
                raise ValueError("Ambiguous keypoint scale")
            meta[key] = value
    info = [meta[tuple(point), vec.tobytes()] for point, vec in zip(xy, desc)]
    octaves, sigmas = zip(*info)
    return xy, desc, np.array(octaves), np.array(sigmas)


def scale_diagnostics(gray, table, out):
    summary, by_octave, details = [], [], []
    for name in ("Harris", "SIFT"):
        a, da, oa, sa = with_octaves(gray, name)
        for factor in tp.FACTORS:
            small, T = tp.downscaled_copy(gray, factor)
            b, db, ob, sb = with_octaves(small, name)
            matches = p.my_ratio_test(da, db, ratio=0.8)
            ok = tp.correct_matches(a, b, matches, T)
            tgt = p.project(T, a)
            src, dst = matches.T
            errors = np.linalg.norm(tgt[src] - b[dst], axis=1)
            np.testing.assert_array_equal(ok, errors < 2)
            base = next(r for r in table if r["detector"] == name and r["pair"] == f"scale / {factor:g}")
            assert (len(a), len(b), len(matches), ok.sum()) == tuple(
                int(base[k]) for k in ("features_a", "features_b", "matches", "correct_matches"))
            # How many source points have at least one candidate within 2 px?
            # This is an upper bound, not a claim of identical physical features.
            possible = 0
            for start in range(0, len(a), 100):
                delta = tgt[start:start+100, None, :] - b[None, :, :]
                possible += int(np.any(np.sum(delta * delta, axis=2) < 4, axis=1).sum())
            gap = oa[src] - ob[dst]
            summary.append(dict(detector=name, factor=factor, width=small.shape[1], height=small.shape[0],
                                source_features=len(a), copy_features=len(b), within_2px_candidates=possible,
                                matches=len(ok), correct_matches=int(ok.sum()), precision=float(ok.mean()),
                                matched_fraction_of_candidates=float(ok.sum()/possible),
                                correct_one_octave=int((ok & (gap == 1)).sum()),
                                correct_one_octave_same_level=int((ok & (gap == 1) & (sa[src]==sb[dst])).sum())))
            for i, j in np.unique(np.column_stack((oa[src], ob[dst])), axis=0):
                keep = (oa[src] == i) & (ob[dst] == j)
                by_octave.append(dict(detector=name, factor=factor, source_octave=i, copy_octave=j,
                                      matches=int(keep.sum()), correct=int((keep & ok).sum())))
            for m, (i, j) in enumerate(matches):
                details.append(dict(detector=name, factor=factor, match=m, ax=a[i,0], ay=a[i,1],
                                    bx=b[j,0], by=b[j,1], expected_bx=tgt[i,0], expected_by=tgt[i,1],
                                    source_octave=oa[i], copy_octave=ob[j], sigma_a=sa[i], sigma_b=sb[j],
                                    error_px=errors[m], correct=int(ok[m])))
            print(f"{name} / {factor:g}: {ok.sum()} correct of {len(ok)} matches", flush=True)
    write_table(out/'scale_diagnostics.csv', summary)
    write_table(out/'scale_octaves.csv', by_octave)
    write_table(out/'scale_matches.csv', details)


def align_anchor(image_a, image_b, pos_a, guess_b, H):
    """Locate an AI-selected point near the visual reading via mean-free correlation.

    The fitted initial map supplies only a local change of shape. The anchor
    in image B is the centre of a +/- 8 px search, independently of all matches.
    """
    y, x = np.mgrid[-12:13, -12:13]
    points = pos_a + np.column_stack([x.ravel(),y.ravel()])
    offsets = p.project(H, points) - p.project(H, pos_a[None])
    h,w=image_b.shape
    valid = (points[:,0]>=0)&(points[:,0]<image_a.shape[1])&(points[:,1]>=0)&(points[:,1]<image_a.shape[0])
    valid &= ((offsets + guess_b >= 9) & (offsets + guess_b <= [w-10, h-10])).all(axis=1)
    if valid.sum() < 120:
        raise ValueError("Anchor is too close to an image boundary")
    ref=p.bilinear(image_a,*points[valid].T).astype(float)
    ref-=ref.mean()
    ref/=max(np.linalg.norm(ref),1e-12)
    def score(center, radius, step):
        dy,dx=np.mgrid[-radius:radius+1,-radius:radius+1]
        candidates=center+step*np.column_stack((dx.ravel(),dy.ravel()))
        coords=offsets[valid]+candidates[:,None,:]
        vals=p.bilinear(image_b,coords[...,0],coords[...,1]).astype(float)
        vals-=vals.mean(axis=1,keepdims=True)
        corr=(vals@ref)/np.maximum(np.linalg.norm(vals,axis=1),1e-12)
        best=corr.argmax()
        return candidates[best],float(corr[best])
    integer,_=score(guess_b,8,1)
    return score(integer,3,0.25)


def anchors(frames, out):
    inputs=records(out / 'adjacent_landmarks.csv')
    aligned, models = [], {}
    for i in (0,1):
        for scene in ('display','travel'):
            rows=[r for r in inputs if r['pair']==f'{i}-{i+1}' and r['group']==scene]
            xy = np.array([[float(r[k]) for k in ('ax','ay','bx','by')] for r in rows])
            src, guess = xy[:,:2], xy[:,2:]
            init=p.dlt(src,guess)
            pos,corr=zip(*[align_anchor(frames[i],frames[i+1],a,b,init)for a,b in zip(src,guess)])
            dst=np.array(pos)
            scores=np.array(corr)
            selected=(scores>=0.85)&(np.max(abs(guess-dst),axis=1)<8)
            H=p.dlt(src[selected],dst[selected])
            models[i,scene]=H
            loo=[]
            for j, r in enumerate(rows):
                hold=selected.copy()
                hold[j]=False
                Hj=p.dlt(src[hold],dst[hold])
                error=p.reprojection_errors(Hj,src[j:j+1],dst[j:j+1])[0]
                if selected[j]:
                    loo.append(error)
                aligned.append(dict(**r,bx_refined=dst[j,0],by_refined=dst[j,1],ncc=scores[j],
                                    included=int(selected[j]),loo_error_px=error))
            print(i,scene,'points',len(loo),'of',len(rows),'LOO median,mean,max',np.round([np.median(loo),np.mean(loo),np.max(loo)],3))
    write_table(out/'anchor_checks.csv',aligned)
    return models


def adjacent_diagnostics(frames, table, out):
    """Post-hoc sensitivity check, not a replacement for the original RANSAC."""
    matches = records(out / "adjacent_matches.csv")
    reference = anchors(frames, out)
    write_json(out/"shelf_models.json",
               {f"{i}-{i+1}_{name}": H.tolist() for (i,name),H in reference.items()})
    summary, details = [], []
    for i in (0,1):
        for name in ("Harris","SIFT"):
            key = f"{i}-{i+1}"
            rr = [r for r in matches if r["detector"]==name and r["pair"]==key]
            z = np.array([[float(r[k]) for k in ("x","y","x_prime","y_prime")] for r in rr])
            a,b = z[:,:2],z[:,2:]
            fit = p.fit_ransac(a,b,threshold=3,seed=i)
            model_error = p.reprojection_errors(fit.H, a,b)
            base = next(r for r in table if r["detector"]==name and r["pair"]==key)
            assert len(a)==int(base["matches"]) and fit.mask.sum()==int(base["inliers_3px"])
            errors = np.array([p.reprojection_errors(reference[i,g],a,b)
                               for g in ("display","travel")])
            best = errors.min(axis=0)
            agree = best <= 3
            summary.append(dict(pair=key,detector=name,matches=len(a),inliers_3px=int(fit.mask.sum()),
                                inlier_ratio=float(fit.mask.mean()),display_3px=int((errors[0]<=3).sum()),
                                travel_3px=int((errors[1]<=3).sum()),either_2px=int((best<=2).sum()),
                                either_3px=int(agree.sum()),either_5px=int((best<=5).sum()),
                                agreement_ratio_3px=float(agree.mean()),
                                gained=int((agree & ~fit.mask).sum()),lost=int((~agree & fit.mask).sum())))
            for j,r in enumerate(rr):
                details.append(dict(detector=name,pair=key,match=r["match"],ransac_px=model_error[j],
                                    display_px=errors[0,j],travel_px=errors[1,j],
                                    ransac_inlier_3px=int(fit.mask[j]),either_3px=int(agree[j])))
    write_table(out/"adjacent_diagnostics.csv",summary)
    write_table(out/"adjacent_errors.csv",details)



def generate(out, images):
    frames = [p.to_gray(im) for im in images]
    table = records(out / "table.csv")
    scale_diagnostics(frames[1], table, out)
    adjacent_diagnostics(frames, table, out)
