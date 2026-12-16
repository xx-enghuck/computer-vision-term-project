"""Set 2 parallax by depth layer and the same pipeline on Set 1."""
import numpy as np

import pipeline as p
from experiments import write_json, write_table
from . import records, read_json


def matches_for(folder, cfg):
    images = [p.read_rgb(path) for path in p.frame_paths(folder)]
    assert all(im.shape[:2] == (720,1280) for im in images)
    features = [p.my_sift(p.to_gray(im), cfg["max_features"], variant=cfg["variant"]) for im in images]
    matches = [p.matched_points(a, b, cfg["ratio"]) for a, b in zip(features, features[1:])]
    return images, matches


def estimate(matches, cfg, base):
    return [p.fit_ransac(a, b, cfg["ransac_threshold_px"], base+i,
                         max_trials=cfg["max_trials"], normalize=cfg["normalize"],
                         refit=cfg["refit"], adaptive=cfg["adaptive"])
            for i, (a,b) in enumerate(matches)]


def apply(H, pts):
    x, y = pts.T
    u, v, w = H
    d = w[0]*x+w[1]*y+w[2]
    out = np.column_stack(((u[0]*x+u[1]*y+u[2])/d, (v[0]*x+v[1]*y+v[2])/d))
    if not np.isfinite(out).all():
        raise ValueError("Non-finite location in E9")
    return out


def dist(a,b):
    return np.hypot(a[:,0]-b[:,0], a[:,1]-b[:,1])


def manual(marks, pair, layer):
    name = f"{pair}-{pair+1}"
    group = marks["back"] if layer=="back" else marks["front"][name]
    xy = np.array([pt["xy"][pair:pair+2] if layer=="back" else pt["xy"] for pt in group])
    assert xy.shape==(6,2,2) and ((xy>=[0,0]) & (xy<[1280,720])).all()
    assert all(len(set(map(tuple,xy[:,j])))==6 for j in (0,1))
    return xy[:,0], xy[:,1], [pt["id"] for pt in group]


def summarize(errors):
    n = len(errors)
    return dict(matches=n, inliers=int((errors<=3).sum()), over_10px=int((errors>10).sum()),
                median_error_px=float(np.median(errors)) if n else None)


def check_summary(record, computed):
    for k,v in computed.items():
        if isinstance(v,float):
            np.testing.assert_allclose(float(record[k]),v,rtol=1e-10,atol=1e-9)
        else:
            assert record[k]==(str(v) if v is not None else ""), (record,k,v)


def auto_eval(set_id, fits, matches, folder):
    """Recheck E9 from coordinates and pool spatial counts, never pooling medians."""
    baseline = records(folder / "table.csv")
    regional = records(folder / "regions.csv")
    if set_id==2:
        assert len(fits)==3 and len(regional)==27
    pairs, bands, points = [], [], []
    for i,((a,b),fit) in enumerate(zip(matches,fits)):
        key = f"{i}-{i+1}"
        pred = apply(fit.H,a)
        err = dist(pred,b)
        np.testing.assert_array_equal(err<=3,fit.mask)
        # Use inequalities instead of the main routine's integer division.
        y = np.searchsorted([240,480],a[:,1],side="right")
        x = np.searchsorted([1280/3,2560/3],a[:,0],side="right")
        if set_id==2:
            assert baseline[i]["pair"]==key and baseline[i]["status"]=="ok"
            check_summary(baseline[i],dict(**summarize(err),inlier_ratio=float(fit.mask.mean()),
                                          median_inlier_error_px=float(np.median(err[fit.mask]))))
            for j in range(3):
                for k in range(3):
                    cell = regional[9*i+3*j+k]
                    assert (cell["pair"],cell["row"],cell["column"]) == (key,str(j),str(k))
                    check_summary(cell,summarize(err[(x==k)&(y==j)]))
            for n,(a0,b0,c0) in enumerate(zip(a,b,pred)):
                points.append(dict(pair=key,match=n,x=a0[0],y=a0[1],observed_x=b0[0],observed_y=b0[1],
                                   projected_x=c0[0],projected_y=c0[1],row=int(y[n]),column=int(x[n]),
                                   error_px=err[n],inlier=int(fit.mask[n])))
        pairs.append((key,y,err))
    pairs.append(("all",np.concatenate([v[1] for v in pairs]),np.concatenate([v[2] for v in pairs])))
    for key,y,err in pairs:
        for row, tag in enumerate(("upper","middle","lower","all")):
            stats = summarize(err[y==row] if tag!="all" else err)
            bands.append(dict(dataset=set_id,pair=key,band=tag,**stats,
                              inlier_pct=100*stats["inliers"]/stats["matches"] if stats["matches"] else None))
    if set_id==2:
        write_table(folder/"automatic.csv",points)
    return bands


def landmark_eval(marks, fits, placed, out):
    observations, results = [], []
    for i,fit in enumerate(fits):
        for layer in ("back","front"):
            src,dst,ids=manual(marks,i,layer)
            predicted=apply(fit.H,src)
            error=dist(predicted,dst)
            ca, cb = apply(placed[i],src),apply(placed[i+1],dst)
            diff=dist(ca,cb)
            for j,mark in enumerate(ids):
                observations.append(dict(pair=f"{i}-{i+1}",layer=layer,mark=mark,
                                         x=src[j,0],y=src[j,1],observed_x=dst[j,0],observed_y=dst[j,1],
                                         dx=dst[j,0]-src[j,0],dy=dst[j,1]-src[j,1],
                                         projected_x=predicted[j,0],projected_y=predicted[j,1],
                                         error_px=error[j],canvas_x1=ca[j,0],canvas_y1=ca[j,1],
                                         canvas_x2=cb[j,0],canvas_y2=cb[j,1],canvas_gap_px=diff[j]))
    for key in ("0-1","1-2","2-3","all"):
        for layer in ("back","front"):
            block = [pt for pt in observations if pt["layer"]==layer and (key=="all" or pt["pair"]==key)]
            dx = np.array([pt["dx"] for pt in block])
            err = np.array([pt["error_px"] for pt in block])
            assert len(block)==(18 if key=="all" else 6) and np.all(dx<0)
            results.append(dict(pair=key,layer=layer,observations=len(err),
                                median_leftward_px=np.median(-dx),median_error_px=np.median(err),
                                mean_error_px=np.mean(err),minimum_error_px=err.min(),
                                maximum_error_px=err.max(),within_3px=int((err<=3).sum()),
                                median_canvas_gap_px=np.median([pt["canvas_gap_px"] for pt in block])))
    write_table(out/"landmark_errors.csv",observations)
    write_table(out/"depth.csv",results)
    for v in results[-2:]:
        print(v["layer"], len(observations)//2, "observations, median transfer error",v["median_error_px"])


def repeat(fits, matches, cfg, marks, seeds, folder):
    trials, pooled = [], []
    for base in seeds:
        # Report failed trials explicitly. Never replace the baseline with another seed.
        bag = {"back":[],"front":[]}
        bottom = []
        for i,(a,b) in enumerate(matches):
            row=dict(base_seed=base,pair=f"{i}-{i+1}",status="ok",inliers=None,lower_inliers=None,
                     back_median_px=None,front_median_px=None)
            try:
                f = (fits[i] if base==cfg["seed"] else
                     p.fit_ransac(a,b,cfg["ransac_threshold_px"],base+i,max_trials=cfg["max_trials"],
                                  adaptive=cfg["adaptive"],normalize=cfg["normalize"],refit=cfg["refit"]))
                row["inliers"]=int(f.mask.sum())
                row["lower_inliers"]=int(f.mask[a[:,1]>=480].sum())
                bottom.append(row["lower_inliers"])
                for group in ("back","front"):
                    src,dst,_=manual(marks,i,group)
                    errors=dist(apply(f.H,src),dst)
                    row[group+"_median_px"]=np.median(errors)
                    bag[group].extend(errors)
            except (ValueError,np.linalg.LinAlgError) as err:
                row["status"]=str(err)
            trials.append(row)
        ok = all(len(x)==18 for x in bag.values())
        pooled.append(dict(base_seed=base,complete=int(ok),
                           lower_inliers=sum(bottom) if ok else None,
                           back_median_px=np.median(bag["back"]) if ok else None,
                           front_median_px=np.median(bag["front"]) if ok else None))
    write_table(folder/"seed_pairs.csv",trials)
    write_table(folder/"seed_runs.csv",pooled)
    print(f"Complete runs: {sum(r['complete'] for r in pooled)}/{len(seeds)}")


def replay(images, fitted, cfg, out):
    geom=read_json(out / "geometry.json")
    assert geom["valid_pairs"]==["0-1","1-2","2-3"] and geom["panorama"]=="ok"
    assert geom["reference"]==cfg["reference"]==1
    pairwise=[f.H for f in fitted]
    np.testing.assert_array_equal(geom["homographies"],pairwise)
    transforms=p.chain_homographies(pairwise,cfg["reference"])
    shape, placed=p.panorama_canvas(images,transforms)
    # Verify the complete chain on a grid by moving one step at a time.
    pts=np.array([(x,y) for y in np.linspace(0,719,7) for x in np.linspace(0,1279,9)])
    for i, M in enumerate(transforms):
        v=pts.copy()
        if i==0:
            v=apply(pairwise[0],v)
        for j in range(i-1,0,-1):
            t=np.linalg.solve(pairwise[j],np.column_stack((v,np.ones(len(v)))).T).T
            v=t[:,:2]/t[:,2:]
        np.testing.assert_allclose(v,apply(M,pts),atol=1e-8,rtol=0)
    panorama=np.zeros((*shape,3),np.float32)
    total=np.zeros(shape,np.float32)
    weights=[]
    for layer, weight, right in p.warped_layers(images,placed,shape,p.inverse_warp,"bilinear"):
        alpha=p.alpha_blend(panorama,total,layer,weight,band=None,from_right=right)
        for prev in weights:
            prev *= alpha
        weights.append((1-alpha)*(weight>0))
    np.testing.assert_array_equal(p.to_uint8(panorama),p.read_rgb(out/"panorama.png"))
    np.testing.assert_allclose(sum(weights),(total>0).astype(float),atol=2e-6)
    # Windows were chosen after inspecting the panorama. The two main windows
    # have the same x limits, and the same four source frames cover both.
    windows={"back":[726,165,174,130],"front":[726,566,174,130],
             "beam":[728,355,174,130],"sign":[1360,190,252,189]}
    crops=[]
    for name,(x,y,w,h) in windows.items():
        cut=np.s_[y:y+h,x:x+w]
        assert total[cut].shape==(h,w)
        if name in ("back","front"):
            assert np.all(total[cut]==4)
        crops.append(dict(region=name,x=x,y=y,width=w,height=h,
                          min_sources=int(total[cut].min()),max_sources=int(total[cut].max()),
                          **{f"weight_{i}":float(a[cut].mean(dtype=np.float64)) for i,a in enumerate(weights)}))
    log=dict(canvas_wh=list(shape[::-1]),reference=cfg["reference"],
             covered_pixels=int((total>0).sum()),pixels_by_count=[int((total==n).sum()) for n in range(5)],
             to_reference=[M.tolist() for M in transforms],to_canvas=[M.tolist() for M in placed],
             pair_trials=[int(f.trials) for f in fitted],pair_winners=[int(f.winning_trial) for f in fitted])
    write_json(out/"canvas.json",log)
    write_table(out/"crops.csv",crops)
    print("Four-frame chain, full canvas, blended image and coverage verified.",log["canvas_wh"])
    return placed



def generate(folder, root):
    plan = read_json(folder / "prediction.json")
    cfg = plan["conditions"]
    marks = read_json(folder / "landmarks.json")
    images, matches = matches_for(root / cfg["folder"], cfg)
    fits = estimate(matches, cfg, cfg["seed"])
    bands = auto_eval(2, fits, matches, folder)
    placed = replay(images, fits, cfg, folder)
    landmark_eval(marks, fits, placed, folder)
    repeat(fits, matches, cfg, marks, plan["checks"]["base_seeds"], folder)
    _, matches_set1 = matches_for(root / "set1_frames", cfg)
    fits_set1 = estimate(matches_set1, cfg, cfg["seed"])
    write_table(folder / "bands.csv", auto_eval(1, fits_set1, matches_set1, folder) + bands)
