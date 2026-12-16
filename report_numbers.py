#!/usr/bin/env python3
"""Recompute the report measurements directly from this project's generated data.

Uses only the standard library. Without --docx this requires no Word document.
--body additionally checks the wording of the original report draft.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, variance
from xml.etree import ElementTree
from zipfile import ZipFile

TAGS = ("e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")
PAIRS = ("0-1", "1-2")
NUM = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project(H, point):
    x, y = point
    u, v, z = (a*x + b*y + c for a, b, c in H)
    require(abs(z) > 1e-12, "Projection is undefined")
    return u / z, v / z


def transport(matrices, point):
    for H in matrices:
        point = project(H, point)
    return point


def area(points):
    return abs(sum(x*v - y*u for (x, y), (u, v)
                   in zip(points, points[1:] + points[:1]))) / 2


def normalized(text):
    return re.sub(r"\s+", "", text).casefold().replace("→", "-")


def word_tables(path):
    with ZipFile(path) as doc:
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    tables = []
    for tbl in root.find(W+"body").findall(W+"tbl"):
        rows = [["".join(t.text or "" for t in cell.iter(W+"t"))
                 for cell in row.findall(W+"tc")] for row in tbl.findall(W+"tr")]
        tables.append(rows[1:])
    require(len(tables) == len(TAGS), "Expected ten Word tables in E1a–E9 order.")
    return dict(zip(TAGS, tables))


ROOT = Path(__file__).resolve().parent


def evidence(source):
    """Expose repository-relative paths in every CSV, regardless of CSV location."""
    paths = []
    for name in source.split(" + "):
        if name in ("checkpoints.json", "experiments.py"):
            paths.append(name)
        elif name.split("/")[0] in TAGS:
            paths.append("output/experiments/" + name)
        else:
            paths.append("output/" + name)
    return " + ".join(paths)


class Data:
    def __init__(self, path):
        self.path = path

    def read(self, name):
        if name == "checkpoints.json":
            return (ROOT / name).read_bytes()
        return (self.path / name).read_bytes()

    def obj(self, name):
        return json.loads(self.read(name))

    def rows(self, name):
        raw = self.read(name)
        if name.endswith(".gz"):
            raw = gzip.decompress(raw)
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


class Audit:
    def __init__(self, source, docx):
        self.source = source
        self.tables = word_tables(docx) if docx else {}
        self.records = []
        self.counts = Counter()

    def row(self, tag, labels, columns, fields, values, source):
        """Read only result columns. Check the condition labels separately."""
        self.counts[tag] += 1
        index = self.counts[tag]
        require(len(fields) == len(values), f"{tag}: unexpected number of values")
        printed = [""] * len(values)
        if self.tables:
            row = self.tables[tag][index-1]
            for i, label in enumerate(labels):
                require(normalized(row[i]) == normalized(label),
                        f"{tag} row {index}: expected {label}, found {row[i]}")
            printed = [token for i in columns for token in NUM.findall(row[i].replace("−", "-"))]
            require(len(printed) == len(values), f"{tag} row {index}: unexpected numeric fields")
            require(sum(row[i].count("%") for i in columns) == sum("%" in name for name, _ in fields),
                    f"{tag} row {index}: check percentage signs")
        for field, value, literal in zip(fields, values, printed):
            name, digits = field
            expected = f"{value:.{digits}f}"
            result = "계산" if not literal else (
                "일치" if float(literal.replace(",", "")) == float(expected) else "불일치")
            self.records.append(("표", tag.upper(), " · ".join(labels), name,
                                 literal, expected, result, evidence(tag + "/" + source)))

    def extra(self, tag, label, value, places, source, unit=""):
        self.records.append(("보조", tag.upper(), label, unit, "",
                             f"{value:.{places}f}", "계산", evidence(source)))

    def e1a(self):
        adj = self.source.rows("experiments/e1a/adjacent_errors.csv")
        scaled = self.source.rows("experiments/e1a/scale_matches.csv")
        diagnostics = self.source.rows("experiments/e1a/scale_diagnostics.csv")
        checks = self.source.rows("experiments/e1a/anchor_checks.csv")
        for pair in PAIRS:
            kept = Counter(r["group"] for r in checks if r["pair"] == pair and int(r["included"]))
            for group in ("display","travel"):
                self.extra("e1a", pair+" 기준점 "+group, kept[group], 0, "e1a/anchor_checks.csv", "개")
            self.extra("e1a", pair+" 기준점 합", sum(kept.values()), 0, "e1a/anchor_checks.csv", "개")
        fields = [(d + " " + what, n) for d in ("Harris", "SIFT")
                  for what, n in (("개수", 0), ("전체", 0), ("비율(%)", 2))]
        for method in ("Inlier", "추정 정답", "Correct Match"):
            for key in (("1.5", "2", "3") if method == "Correct Match" else PAIRS):
                numbers = []
                for det in ("Harris", "SIFT"):
                    if method == "Correct Match":
                        rows = [r for r in scaled if r["detector"] == det and float(r["factor"]) == float(key)]
                        good = [r for r in rows if float(r["error_px"]) < 2]
                        score = len(good)
                        label = key + "배 축소"
                        src = "scale_matches.csv"
                        if key == "1.5":
                            diag, = [r for r in diagnostics if r["detector"] == det and float(r["factor"]) == 1.5]
                            self.extra("e1a", det + " 1.5배 후보", int(diag["within_2px_candidates"]), 0,
                                       "e1a/scale_diagnostics.csv", "개")
                        if key == "2" and det == "SIFT":
                            octave = sum(int(r["source_octave"])-int(r["copy_octave"]) == 1 for r in good)
                            self.extra("e1a", "SIFT 2배 정답 중 한 옥타브 차이", octave, 0, "e1a/"+src, "개")
                    else:
                        rows = [r for r in adj if r["detector"] == det and r["pair"] == key]
                        if method == "Inlier":
                            score = sum(float(r["ransac_px"]) <= 3 for r in rows)
                        else:
                            score = sum(min(float(r["display_px"]), float(r["travel_px"])) <= 3 for r in rows)
                        label = "Frame " + key.replace("-", "→")
                        src = "adjacent_errors.csv"
                    numbers.extend((score, len(rows), 100*score/len(rows)))
                self.row("e1a", [label, method], range(2, 6), fields, numbers, src)

    def e1b(self):
        source = "experiments/e1b/"
        counts = Counter()
        good = Counter()
        for r in self.source.rows(source+"matches.csv.gz"):
            k = r["pair"], r["variant"]
            counts[k] += 1
            good[k] += int(float(r["error_px"]) < 2)
        base = self.source.rows(source+"table.csv")
        require(len(base) == len(counts) == 42, "E1b: incomplete conditions")
        for r in base:
            k = r["pair"], r["variant"]
            require((counts[k], good[k]) == (int(r["matches"]), int(r["correct_matches"])),
                    f"E1b: mismatch at {k}")
        versions = ("v0", "v1", "v2", "v3")
        conditions = [(f"scale / {x}", x+"배 축소") for x in ("1.5", "2", "3")]
        conditions += [(f"rotate {x} deg", x+"° 회전") for x in ("15", "30", "90")]
        fields = [(v+" "+k, n) for v in versions for k, n in (("정답", 0), ("정밀도(%)", 2))]
        for pair, label in conditions:
            numbers = []
            for v in versions:
                c = good[pair, v]
                numbers.extend((c, 100*c/counts[pair, v]))
            self.row("e1b", [label], range(1, 5), fields, numbers, "matches.csv.gz")
        require(len({good["rotate 90 deg", v] for v in versions}) == 1,
                "E1b: 90-degree counts vary by variant")
        src = "e1b/matches.csv.gz + e1b/table.csv + e1b/totals.csv"
        def precision(k):
            return 100 * good[k] / counts[k]
        gap = precision(("rotate 30 deg", "v0")) - precision(("rotate 15 deg", "v0"))
        self.extra("e1b", "V0 회전 30°와 15° 정밀도 차이", gap, 2, src, "%p")
        for v in ("v1", "v2"):
            key = "rotate 15 deg", v
            self.extra("e1b", "15° "+v+" 오매칭", counts[key]-good[key], 0, src, "개")
        totals = {r["variant"]: r for r in self.source.rows(source+"totals.csv")}
        for v in ("v3", "no_gaussian", "no_trilinear", "no_clip"):
            correct = sum(good[pair, v] for pair, _ in conditions)
            matches = sum(counts[pair, v] for pair, _ in conditions)
            pct = 100*correct/matches
            require((correct,matches) == (int(totals[v]["correct_matches"]),int(totals[v]["matches"]))
                    and abs(pct - 100*float(totals[v]["precision"])) < 1e-9, "E1b totals differ")
            self.extra("e1b", v+" 전체 매칭 합", matches, 0, src, "개")
            self.extra("e1b", v+" 정답 합", correct, 0, src, "개")
            self.extra("e1b", v+" 통합 정밀도", pct, 2, src, "%")
            if v == "v3":
                ref, ref_pct = correct, pct
            else:
                self.extra("e1b", v+" 정답 변화", correct-ref, 0, src, "개")
                self.extra("e1b", v+" 정밀도 변화", pct-ref_pct, 2, src, "%p")
            if v in ("v3", "no_gaussian"):
                self.extra("4.1", v+" 축소 3종 합", sum(good[p, v] for p, _ in conditions[:3]), 0, src, "개")
        for pair in ("scale / 1.5", "scale / 3"):
            self.extra("e1b", pair+" 가중치 제거", good[pair,"no_gaussian"]-good[pair,"v3"], 0, src, "개")

    def e2(self):
        rows = self.source.rows("experiments/e2/trials.csv")
        cap, = {int(r["trials"]) for r in rows if int(r["capped"])}
        self.extra("e2", "기본 반복 상한", cap, 0, "e2/trials.csv", "회")
        inliers = {}
        for ratio in ("off", "0.6", "0.75", "0.9"):
            part = [r for r in rows if r["ratio"] == ratio]
            require(sorted(r["pair"] for r in part) == list(PAIRS), "E2: missing pair")
            m, base, n, t, extended = [sum(int(r[k]) for r in part) for k in
                ("matches", "inliers", "adaptive_inliers", "trials", "adaptive_trials")]
            inliers[ratio] = n
            for r in part:
                self.extra("e2", ratio+" "+r["pair"]+" 연장 후 반복", int(r["adaptive_trials"]),
                           0, "e2/trials.csv", "회")
            self.row("e2", [ratio], range(1, 6),
                     [("매칭", 0), ("연장 후 인라이어", 0), ("연장 후 비율(%)", 2),
                      ("기본 반복", 0), ("연장 후 반복", 0)], [m, n, 100*n/m, t, extended], "trials.csv")
            if t != extended:
                self.extra("e2", ratio+" 기본 인라이어", base, 0, "e2/trials.csv", "개")
                self.extra("e2", ratio+" 기본 비율", 100*base/m, 2, "e2/trials.csv", "%")
        self.extra("e2", "0.75와 0.6의 인라이어 차이", inliers["0.75"]-inliers["0.6"], 0,
                   "e2/trials.csv", "개")

    def e3(self):
        pts = self.source.obj("checkpoints.json")
        path = "experiments/e3/"
        require(pts == self.source.obj(path+"checkpoints_used.json"), "E3: two point files differ")
        info = self.source.obj(path+"point_source.json")
        require(hashlib.sha256(self.source.read("checkpoints.json")).hexdigest() == info["checkpoints_sha256"],
                "E3: unexpected point file digest")
        models = self.source.obj(path+"models.json")
        saved = self.source.rows(path+"errors.csv")
        require(len(saved) == 40, "E3: need 40 point errors")
        self.extra("e3", "한 쌍의 검증점", len(pts["0-1"]), 0, "checkpoints.json", "개")
        self.extra("e3", "조건별 반복 수", self.source.obj(path+"prediction.json")["conditions"]["trials"],
                   0, "e3/prediction.json + experiments.py", "회")
        avgs = {}
        for norm in (False, True):
            for kind in ("four", "refit"):
                all_errors = []
                pairmeans = []
                for pair in PAIRS:
                    require(len(pts[pair]) == 5, pair + " needs five check points")
                    H = models[f"{pair}/{norm}/{kind}"]
                    errors = [math.dist(project(H, xy[:2]), xy[2:]) for xy in pts[pair]]
                    records = [r for r in saved if (r["pair"], r["normalized"], r["model"]) ==
                               (pair, str(norm), kind)]
                    require(len(records) == 5, "E3: missing point errors")
                    require(sorted(int(r["point"]) for r in records) == list(range(5)), "E3: point IDs")
                    for r in records:
                        i = int(r["point"])
                        require([float(r[k]) for k in ("x","y","x_prime","y_prime")] == pts[pair][i]
                                and abs(errors[i]-float(r["error_px"])) < 1e-8,
                                f"E3: reprojected point differs at {pair}, {i}")
                    all_errors.extend(errors)
                    pairmeans.append(mean(errors))
                avgs[norm,kind] = mean(all_errors)
                self.row("e3", ["O" if norm else "X", "4-point" if kind == "four" else "Refitting"],
                         range(2, 5), [("0→1(px)",2), ("1→2(px)",2), ("평균(px)",2)],
                         pairmeans+[mean(all_errors)], "models.json + checkpoints.json")
        for label, k in [("정규화 제거", (False,"refit")), ("재추정 제거", (True,"four"))]:
            self.extra("4.3", label, avgs[k]-avgs[True,"refit"], 2, "checkpoints.json + e3/models.json", "px")

    def e4(self):
        runs = defaultdict(list)
        seeds = defaultdict(set)
        for r in self.source.rows("experiments/e4/runs.csv"):
            key = r["pair"], int(r["threshold_px"]), int(r["trials"])
            runs[key].append(int(r["inliers"]))
            seeds[key].add(int(r["seed"]))
        require(len(seeds) == 18 and all(len(s) == 10 for s in seeds.values()), "E4: seed count")
        self.extra("e4", "한 조건의 시드 수", len(seeds["0-1",3,500]), 0, "e4/runs.csv", "개")
        fields = [(p+" "+k, n) for p in PAIRS for k, n in (("평균",1),("표본분산",2))]
        for tau in (1,3,10):
            for trials in (20,100,500):
                values = []
                for pair in PAIRS:
                    sample = runs[pair,tau,trials]
                    require(len(sample) == 10, "E4: expected ten runs per condition")
                    values.extend((mean(sample), variance(sample)))
                self.row("e4", [str(tau),str(trials)], [2,3], fields, values, "runs.csv")
        for pair in PAIRS:
            reduction = 100*(1-variance(runs[pair,3,500])/variance(runs[pair,3,100]))
            self.extra("e4", pair + " 분산 감소", reduction, 1, "e4/runs.csv", "%")

    def e5(self):
        holes = {}
        for r in self.source.rows("experiments/e5/coverage.csv"):
            key = r["warp"], r["interpolation"]
            total = int(r["support"])
            missing = total-int(r["filled_inside"])
            holes[key] = missing
            self.row("e5", [x.title() for x in key], [2,3], [("빈 픽셀",0),("비율(%)",2)],
                     [missing,100*missing/total], "coverage.csv")
        self.extra("e5", "투영 합집합", total, 0, "e5/coverage.csv", "픽셀")
        delta = 100*(1-holes["forward","bilinear"]/holes["forward","nearest"])
        self.extra("e5", "정방향 양선형 보간 시 빈 픽셀 감소", delta, 2, "e5/coverage.csv", "%")

    def e6(self):
        rows = self.source.rows("experiments/e6/seams.csv")
        jumps = {}
        for band in ("0","10","50","200","full"):
            sub = [r for r in rows if r["band_px"] == band]
            n = sum(int(r["seam_rows"]) for r in sub)
            jumps[band] = sum(float(r["mean_jump_rgb"])*int(r["seam_rows"]) for r in sub)/n
            label = "Full Overlap" if band == "full" else band+" px"
            self.row("e6", [label], [1], [("RGB 차이", 2 if band == "0" else 3)],
                     [jumps[band]], "seams.csv")
        self.extra("e6", "50px와 200px의 경계 차이", jumps["50"]-jumps["200"], 3, "e6/seams.csv", "RGB")

    def e7(self):
        base = "experiments/e7/"
        marks = self.source.obj(base+"landmarks.json")["points"]
        rows = self.source.rows(base+"pairs.csv")
        cfg = self.source.obj(base+"prediction.json")["conditions"]
        frame = self.source.obj(base+"extraction.json")["saved"][0]
        w, h = frame["width"], frame["height"]
        nx, ny = cfg["grid_wh"]
        grid = [(x*(w-1)/(nx-1),y*(h-1)/(ny-1)) for x in range(nx) for y in range(ny)]
        common = cfg["common_end"]
        require(len(marks) == 5 and len(grid) == 63, "E7: unexpected sample sizes")
        for stride in cfg["strides"]:
            sub = [r for r in rows if int(r["stride"]) == stride]
            ids = list(range(0, cfg["frames"], stride))
            require([(int(r["start_src"]),int(r["end_src"])) for r in sub] == list(zip(ids,ids[1:])),
                    "E7: inconsistent frame sequence")
            ff = [json.loads(r["H"]) for r in sub]
            rr = [json.loads(r["H_reverse"]) for r in sub]
            last = ids[-1]
            def cycle(end):
                n = ids.index(end)
                chain = list(reversed(rr[:n]))+ff[:n]
                return mean(math.dist(transport(chain, xy), xy) for xy in grid)
            def direct(end):
                return mean(math.dist(transport(ff[:ids.index(end)], pt["xy"]["0"]), pt["xy"][str(end)])
                            for pt in marks)
            self.row("e7", [str(stride)], range(1,7),
                     [("장수",0),("쌍당 평균 인라이어",2),("끝 번호",0),("끝 단방향(px)",2),
                      ("끝 왕복(px)",2),(f"{common}번 왕복(px)",2)],
                     [len(ids), mean(int(r["inliers"]) for r in sub), last,
                      direct(last), cycle(last), cycle(common)], "pairs.csv + e7/landmarks.json + e7/prediction.json + e7/extraction.json")
            self.extra("e7", f"{stride} 간격 {common}번 단방향", direct(common), 2,
                       "e7/pairs.csv + e7/landmarks.json", "px")
        self.extra("e7", "단방향 관찰점", len(marks), 0, "e7/landmarks.json", "개")
        self.extra("e7", "왕복 격자점", len(grid), 0, "e7/prediction.json", "개")
        seeds = defaultdict(dict)
        for row in self.source.rows(base+"seed_runs.csv"):
            require(int(row["common_src"]) == common, "E7: inconsistent common frame")
            seeds[int(row["base_seed"])][int(row["stride"])] = float(row["common_cycle_px"])
        require(len(seeds) == 10 and all(set(r) == set(cfg["strides"]) for r in seeds.values()),
                "E7: incomplete sensitivity analysis")
        winners = Counter(min(row, key=row.get) for row in seeds.values())
        for stride in cfg["strides"]:
            self.extra("e7", f"{stride} 간격 {common}번 왕복 오차 최솟값 횟수",
                       winners[stride], 0, "e7/seed_runs.csv", f"회 / {len(seeds)}개 시드")

    def e8(self):
        frames = self.source.obj("set1_frames/summary.json")["saved"]
        for item in self.source.obj("experiments/e8/bounds.json"):
            projected, ratios = [], []
            for frame, H in zip(frames, item["to_ref"]):
                x, y = frame["width"]-1, frame["height"]-1
                polygon = [project(H, p) for p in [(0,0), (x,0), (x,y), (0,y)]]
                ratios.append(area(polygon)/(x*y))
                projected.extend(polygon)
            size = [math.ceil(max(a)-1e-8)-math.floor(min(a)+1e-8)+1 for a in zip(*projected)]
            self.row("e8", [item["reference"].title()], [1,2,3],
                     [("첫 장 면적(배)",2),("마지막 장 면적(배)",2),("가로(px)",0),("세로(px)",0)],
                     [ratios[0],ratios[-1]]+size, "bounds.json + set1_frames/summary.json")

    def e9(self):
        base = "experiments/e9/"
        marks = self.source.obj(base+"landmarks.json")
        matrices = self.source.obj(base+"geometry.json")["homographies"]
        cfg = self.source.obj(base+"summary.json")
        self.extra("e9", "기본 비율", cfg["ratio"], 1, "e9/summary.json", "비율")
        self.extra("e9", "한 쌍의 책장별 관찰점", len(marks["back"]), 0, "e9/landmarks.json", "개")
        require(len(matrices) == 3, "E9: expected three pairs")
        for layer, label in (("back","뒤쪽 책장"), ("front","앞쪽 책장")):
            errors = []
            for i,H in enumerate(matrices):
                xy = ([p["xy"][i:i+2] for p in marks["back"]] if layer == "back"
                      else [p["xy"] for p in marks["front"][f"{i}-{i+1}"]])
                require(len(xy) == 6, "E9: need six observations per layer and pair")
                errors.extend(math.dist(project(H, a), b) for a, b in xy)
            self.row("e9", [label], [1,2], [("평균 오차(px)",2),("3px 이내",0),("전체",0)],
                     [mean(errors), sum(d <= 3 for d in errors), len(errors)],
                     "landmarks.json + e9/geometry.json")

    def discussion(self):
        for i in (1,2):
            src = f"set{i}_frames/summary.json"
            data = self.source.obj(src)
            for k, n, unit in [("가로",data["resolution"][0],"px"),("세로",data["resolution"][1],"px"),
                               ("프레임 속도",data["fps"],"fps"),("추출",len(data["saved"]),"장")]:
                self.extra("1–2", f"Set {i} "+k, n, 0, src, unit)
            if i == 1:
                self.extra("1", "가정한 수평 화각", data["hfov_deg_assumed"], 0, src, "°")
                self.extra("1", "회전각 추정", data["sweep_deg_estimate"], 1, src, "°")
                self.extra("1", "최대 회전 속도", data["pan_speed_deg_per_s"]["max"], 2, src, "°/s")
        src = "discussion/measurements/by_seed.csv"
        runs = self.source.rows(src)
        for mode in ("fixed","adaptive"):
            subset = [r for r in runs if r["case"] == "stop_sift_v0_" + mode]
            require(len({r["base_seed"] for r in subset}) == len(subset) == 10, "Expected ten seeds")
            self.extra("4.3", mode+" 두 쌍 반복 합의 평균", mean(int(r["attempted"]) for r in subset),
                       0, src, "회")
        src = "discussion/measurements/cycle.csv"
        self.extra("4.3", "역행렬만 사용한 왕복 오차의 최댓값",
                   max(float(r["inverse_only_px"]) for r in self.source.rows(src)), 15, src, "px")
        src = "discussion/measurements/canvas.csv"
        canvas, = (r for r in self.source.rows(src) if r["canvas"] == "unshifted_same_size")
        self.extra("4.3", "같은 크기에서 평행 이동 생략 시 손실", int(canvas["lost"]), 0, src, "픽셀")
        src = "discussion/measurements/splat.csv"
        last, = (r for r in self.source.rows(src) if r["frame"] == "2")
        for label, col in (("적용","mean_with_division"), ("생략","mean_no_division")):
            self.extra("4.3", "2번 프레임 가중치 합 나눗셈 "+label, float(last[col]), 2, src, "평균 RGB")
        s = self.source.obj("final/summary.json")
        src = "final/summary.json"
        indices = self.source.obj("final/set1_05_frames/summary.json")["selection"]["chosen_src_frames"]
        stride, = set(b-a for a,b in zip(indices,indices[1:]))
        require(len(s["frames"]) == len(indices) == len(s["pairs"])+1, "Final: frame count mismatch")
        require(s["reference"] == (len(s["frames"])-1)//2 and s["detector"] == "sift"
                and s["variant"] == "v3" and not s["ransac"]["adaptive"]
                and all(r["trials"] == s["ransac"]["max_trials"] for r in s["pairs"]),
                "Check final detector, reference and RANSAC mode")
        self.extra("4.1", "최종 추출 간격", stride, 0, "final/set1_05_frames/summary.json", "프레임")
        for label,value,digits,unit in (
                ("최종 Ratio",s["ratio"],2,"비율"),("쌍별 RANSAC",s["ransac"]["max_trials"],0,"회"),
                ("임곗값",s["ransac_threshold_px"],0,"px"),("혼합 폭",s["blend"]["band"],0,"px"),
                ("추출 프레임",len(s["frames"]),0,"장"),("중앙 인덱스",s["reference"],0,"번호"),
                ("프레임 쌍",len(s["pairs"]),0,"쌍"),("가로",s["canvas_wh"][0],0,"px"),
                ("세로",s["canvas_wh"][1],0,"px"),("평균 인라이어",mean(r["inliers"] for r in s["pairs"]),2,"개")):
            self.extra("4.1",label,value,digits,src,unit)

    def compare_body(self, path):
        """Compare measured values in the original Korean prose with computed records.

        Keys locate each paragraph, then each numeric token within the paragraph.
        Counts guard against edits shifting token positions. This is not an OCR or
        a natural-language check. Repeated references are counted separately.
        """
        with ZipFile(path) as doc:
            root = ElementTree.fromstring(doc.read("word/document.xml"))
        paras = ["".join(node.text or "" for node in p.iter(W+"t"))
                 for p in root.find(W+"body").findall(W+"p")]
        extra = {r[2]:r for r in self.records if r[0] == "보조"}
        tab = {(r[1],r[2],r[3]):r for r in self.records if r[0] == "표"}
        def check(marker, count, mapping):
            hits = [(i,p) for i,p in enumerate(paras,1) if marker in p]
            require(len(hits) == 1, f"Check paragraph containing {marker!r}. Use the original DOCX.")
            pos, paragraph = hits[0]
            numbers = NUM.findall(paragraph.replace("−","-"))
            require(len(numbers) == count, f"Paragraph {pos} changed. Review --body mappings.")
            for n, key in mapping.items():
                if isinstance(key, str):
                    # A decrease of X is described as a positive magnitude in prose.
                    row = extra[key.removeprefix("-")]
                    expected = row[5]
                    if key.startswith("-"):
                        require(float(expected) < 0, f"Expected a decrease for {key}")
                        expected = expected.removeprefix("-")
                else:
                    row = tab[key]
                    expected = row[5]
                literal = numbers[n]
                result = "일치" if float(literal.replace(",","")) == float(expected) else "불일치"
                self.records.append(("본문",row[1],f"¶{pos} · {row[2]}",row[3],
                                     literal,expected,result,row[7]))
        require(extra["Set 1 프레임 속도"][5] == extra["Set 2 프레임 속도"][5]
                and all((extra[f"Set {i} 가로"][5],extra[f"Set {i} 세로"][5]) == ("3840","2160")
                        for i in (1,2)), "Check resolution or frame rate in capture settings")
        check("두 동영상 모두",4,{3:"Set 1 프레임 속도"})
        check("수평 화각을",4,{1:"가정한 수평 화각",2:"회전각 추정",3:"최대 회전 속도"})
        check("기본 실험에서는 extract_frames",7,{4:"Set 1 추출",6:"Set 2 추출"})
        check("인접한 두 쌍에서 Harris의",8,{
            1:"Harris 1.5배 후보",2:"SIFT 1.5배 후보",
            4:("E1A","2배 축소 · Correct Match","SIFT 개수"),
            5:"SIFT 2배 정답 중 한 옥타브 차이",7:("E1A","3배 축소 · Correct Match","SIFT 비율(%)")})
        check("기본 SIFT의 한계점",6,{1:"SIFT 1.5배 후보",2:("E1B","1.5배 축소","v0 정답")})
        check("mismatching은",16,{
            1:("E1B","1.5배 축소","v0 정밀도(%)"),2:("E1B","1.5배 축소","v3 정밀도(%)"),
            4:("E1B","90° 회전","v0 정답"),8:"V0 회전 30°와 15° 정밀도 차이",
            10:("E1B","15° 회전","v1 정답"),11:("E1B","15° 회전","v2 정답"),
            12:"15° v1 오매칭",13:"15° v2 오매칭",14:("E1B","15° 회전","v1 정밀도(%)"),
            15:("E1B","15° 회전","v2 정밀도(%)")})
        require(extra["scale / 1.5 가중치 제거"][5] == extra["scale / 3 가중치 제거"][5],
                "Check the separate scale effects for Gaussian weighting")
        check("interpolation을 빼면 정답이",9,{
            0:"-no_trilinear 정답 변화",1:"-no_trilinear 정밀도 변화",
            2:"-no_clip 정답 변화",3:"-no_clip 정밀도 변화",
            4:"no_gaussian 정답 변화",5:"no_gaussian 정밀도 변화",8:"-scale / 1.5 가중치 제거"})
        check("같은 시드로 상한을",4,{3:"기본 반복 상한"})
        check("네 점 모두 Inlier인",7,{2:"0.75와 0.6의 인라이어 차이",
              4:("E2","0.9","연장 후 반복"),5:("E2","0.75","연장 후 반복")})
        check("자동 매칭과 별개로",2,{0:"한 쌍의 검증점",1:"조건별 반복 수"})
        require(tab["E3","X · 4-point","평균(px)"][5] == tab["E3","O · 4-point","평균(px)"][5],
                "Four-point means differ at printed precision")
        check("4-point 모델은 좌표",4,{1:("E3","X · 4-point","평균(px)"),
              2:("E3","X · Refitting","평균(px)"),3:("E3","O · Refitting","평균(px)")})
        check("두 쌍의 분산이",8,{3:"0-1 분산 감소",4:"1-2 분산 감소"})
        check("유효 영역",2,{1:"투영 합집합"})
        check("픽셀에 값을 분배하자",2,{1:"정방향 양선형 보간 시 빈 픽셀 감소"})
        check("넓혀도 경계부 RGB",5,{3:"50px와 200px의 경계 차이"})
        check("단방향 오차는 책장의",3,{1:"단방향 관찰점",2:"왕복 격자점"})
        check("오른쪽 책장이 과도하게",1,{0:("E8","First","마지막 장 면적(배)")})
        check("인접한 세 쌍에서 앞뒤",6,{2:"기본 비율",4:"한 쌍의 책장별 관찰점",5:("E9","뒤쪽 책장","전체")})
        check("뒤쪽 책장에서는",4,{0:("E9","뒤쪽 책장","전체"),1:("E9","뒤쪽 책장","3px 이내")})
        check("축소 세 조건의",6,{3:"v3 축소 3종 합",4:"no_gaussian 축소 3종 합"})
        check("E2와 E4의 결과를",7,{2:"최종 Ratio",3:"쌍별 RANSAC",4:"임곗값",5:"최종 추출 간격",6:"혼합 폭"})
        check("강의 외 추가 구현 사항",11,{1:"정규화 제거",2:"재추정 제거",
              5:"fixed 두 쌍 반복 합의 평균",6:"adaptive 두 쌍 반복 합의 평균"})
        check("직접 발견한 오류",9,{2:"-no_trilinear 정밀도 변화",6:"-no_trilinear 정답 변화",
              7:"-no_trilinear 정밀도 변화"})
        rows = [r for r in self.records if r[0] == "본문"]
        failures = [r for r in rows if r[-2] == "불일치"]
        for row in failures:
            print(" / ".join(row))
        print(f"본문 수치 {len(rows)}개, 불일치 {len(failures)}개")
        return int(bool(failures))

    def run(self, selected):
        for tag in selected:
            getattr(self,tag)()
            if tag in self.tables:
                require(self.counts[tag] == len(self.tables[tag]), f"Row count mismatch for {tag}")
        failures = []
        for tag in selected:
            table = [r for r in self.records if r[0]=="표" and r[1]==tag.upper()]
            if table:
                print(f"{tag:>4}   {self.counts[tag]}행   {len(table)}개   {dict(Counter(r[-2] for r in table))}")
                failures.extend(r for r in table if r[-2] == "불일치")
        for r in failures:
            print(" / ".join(r))
        total = sum(r[0] == "표" for r in self.records)
        if total:
            print(f"표 {sum(self.counts.values())}행, 수치 {total}개", end="")
            print(f", 불일치 {len(failures)}개" if self.tables else " (DOCX 대조 생략)")
        return int(bool(failures))


def calculated(directory, tags=None):
    """Rows derived entirely from fresh experiment files, without report answers."""
    audit = Audit(Data(directory), None)
    for tag in (tags if tags is not None else TAGS + ("discussion",)):
        getattr(audit, tag)()
    return [(r[0], r[1], r[2], r[3], r[5], r[7]) for r in audit.records]


def save_numbers(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["구분", "절", "조건 또는 지표", "항목 또는 단위", "재계산", "근거"])
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "output",
                     help="Generated output directory")
    cli.add_argument("--docx", type=Path, help="Original Word report with ten tables")
    cli.add_argument("--body", action="store_true", help="Check numeric claims in the original DOCX prose")
    cli.add_argument("--csv", type=Path, help="New comparison CSV (UTF-8 BOM)")
    flags = cli.add_mutually_exclusive_group()
    for tag in TAGS+("discussion",):
        flags.add_argument("--"+tag, dest="tag", action="store_const", const=tag)
    args = cli.parse_args()
    if args.body and (not args.docx or args.tag):
        cli.error("--body requires --docx and all experiments")
    data = Data(args.data)
    audit = Audit(data, args.docx)
    code = audit.run([args.tag] if args.tag else TAGS+("discussion",))
    if args.body:
        code |= audit.compare_body(args.docx)
    if args.csv:
        require(args.csv.suffix.lower() == ".csv", "Use a .csv destination")
        with args.csv.open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["구분","절","조건 또는 지표","항목 또는 단위","보고서","재계산","판정","근거"])
            writer.writerows(audit.records)
    else:
        for r in audit.records:
            if args.tag or r[0] != "표":
                print(f"{r[1]}  {r[2]}  {r[3]}  {r[5]}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
