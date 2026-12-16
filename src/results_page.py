"""Produce a GitHub-readable page from the raw-data calculations in report_numbers."""
from itertools import groupby

from report_numbers import TAGS

SECTIONS = {
    "e1a": ("특징점 검출기", ["비교 조건", "평가 지표", "Harris", "비율", "SIFT", "비율"],
            "인라이어는 RANSAC 오차 3px 이하입니다. 추정 정답은 두 서가 모델 중 하나에서 오차가 3px 이하인 매칭입니다. 축소본의 정답 기준은 알려진 변환에서 오차 2px 미만입니다."),
    "e1b": ("SIFT 기술자", ["변환", "V0 기본", "V1 가중치", "V2 보간", "V3 제한·재정규화"],
            "각 열에 정답 수와 정밀도를 표시했습니다. V1부터 V3까지 앞 단계에 한 기법씩 더했습니다."),
    "e2": ("최근접 거리 비율", ["비율", "매칭 수", "연장 후 인라이어", "연장 후 비율", "기본 반복", "연장 후 반복"],
           "두 쌍의 합입니다. 기본 상한은 쌍당 5,000회입니다. 상한에 도달한 조건은 같은 시드로 반복 한도를 늘려 다시 측정했습니다. 아래 표의 인라이어 수와 비율은 연장 후 값이고, 비교 그림은 기본 상한에서 얻은 값입니다."),
    "e3": ("호모그래피 검증", ["정규화", "추정 방식", "0→1 (px)", "1→2 (px)", "평균 (px)"],
           "각 쌍에서 별도로 표시한 5점의 재투영 오차를 평균했습니다. 검증점은 모델 추정에서 제외했습니다."),
    "e4": ("RANSAC 반복 수와 임곗값", ["τ (px)", "반복", "0→1", "1→2"],
           "조건마다 시드 10개에서 얻은 인라이어 수의 평균입니다. 괄호 안의 값은 표본분산입니다."),
    "e5": ("워핑", ["방향", "보간", "빈 픽셀", "비율"],
           "투영된 영역의 합집합에 속하면서 값을 받지 못한 픽셀을 셌습니다."),
    "e6": ("블렌딩", ["혼합 폭", "경계부 RGB 차이"],
           "두 경계의 절대 RGB 차이를 유효 행 수로 가중해 평균했습니다. 실제 잔상은 비교 그림을 함께 확인하세요."),
    "e7": ("프레임 간격", ["간격", "장수", "평균 인라이어", "끝 번호", "끝 단방향 (px)", "끝 왕복 (px)", "480번 왕복 (px)"],
           "단방향은 뒤쪽 서가의 5점, 왕복은 독립 추정한 양방향 변환과 격자 63점을 사용했습니다. 마지막 번호가 다르므로 480번 열에서 공통 시점을 비교할 수 있습니다."),
    "e8": ("기준 프레임", ["기준", "첫 장 면적 (배)", "마지막 장 면적 (배)", "캔버스 (px)"],
           "모서리 네 점을 투영한 사각형의 면적과 전체 좌표의 경계로 계산했습니다."),
    "e9": ("시차", ["위치", "평균 오차 (px)", "3px 이내"],
           "앞뒤 책장별로 프레임 쌍마다 6점씩 세 쌍에서 18회 관찰했습니다. 뒤쪽은 같은 6점의 반복 관찰입니다."),
}


def format_row(tag, key, raw):
    parts = key.split(" · ")
    values = [f"{int(v):,}" if v.isdigit() else v for v in raw]
    if tag == "e1a":
        values = [f"{values[0]}/{values[1]}", values[2]+"%", f"{values[3]}/{values[4]}", values[5]+"%"]
    elif tag in ("e1b", "e4"):
        suffix = "%" if tag == "e1b" else ""
        values = [f"{n} ({rate}{suffix})" for n, rate in zip(values[::2], values[1::2])]
    elif tag == "e2":
        values[2] += "%"
    elif tag == "e5":
        values[1] += "%"
    elif tag == "e8":
        values = values[:2] + [" × ".join(values[2:])]
    elif tag == "e9":
        values = [values[0], "/".join(values[1:])]
    return parts + values


def table(headers, rows):
    def line(items):
        if len(items) != len(headers):
            raise ValueError(f"Unexpected columns: {items}")
        return "| " + " | ".join(items) + " |"
    return [line(headers), line(["---"] + ["---:"] * (len(headers)-1)), *(line(row) for row in rows)]


def markdown(data):
    extra = {r[2]: r[4] for r in data if r[0] == "보조"}
    lines = [
        "# 파노라마 실험 결과",
        "",
        "각 표는 실행 중 생성한 매칭, 행렬, 검증점 오차와 픽셀 통계에서 계산합니다. "
        "[실행 방법](../README.md) · [계산 결과와 근거 CSV](report_numbers.csv)",
        "",
        "## Set 1 회전 촬영",
        "",
        f"SIFT V3, {extra['최종 추출 간격']}프레임 간격, {extra['추출 프레임']}장, "
        f"중앙 인덱스 {extra['중앙 인덱스']}, {extra['가로']} × {extra['세로']}px.",
        "",
        "![회전 촬영으로 합성한 최종 파노라마](final_panoramas/set1.png)",
        "",
        "[합성 설정](final_panoramas/summary.json) · [프레임 쌍별 통계](final_panoramas/per_pair.csv)",
        "",
    ]
    for tag in TAGS:
        title, headers, note = SECTIONS[tag]
        label = "E1" + tag[2] if tag.startswith("e1") else tag.upper()
        rows = [r for r in data if r[0] == "표" and r[1] == tag.upper()]
        body = [format_row(tag, key, [r[4] for r in group]) for key, group in groupby(rows, key=lambda r: r[2])]
        folder = tag.capitalize()
        stats = (f"[연장 후 합계]({folder}/details/totals.csv) · [쌍별 기록]({folder}/details/trials.csv) · " if tag == "e2" else "")
        lines.extend([f"## {label} {title}", "", note, "", *table(headers, body), "",
                      stats + f"[기본 표]({folder}/table.csv) · [계산 근거]({folder}/report.csv) · "
                      f"[비교 그림]({folder}/figure.png) · [상세 통계]({folder}/details/)", ""])
        if tag == "e1b":
            sub = []
            for method, name in (("v3","전체 적용"), ("no_gaussian","가중치 제거"),
                                 ("no_trilinear","보간 제거"), ("no_clip","성분 제한 제거")):
                delta = "기준" if method == "v3" else f"{float(extra[method+' 정밀도 변화']):+.2f}"
                sub.append([name, extra[method+" 정답 합"], extra[method+" 전체 매칭 합"],
                            extra[method+" 통합 정밀도"]+"%", delta])
            lines.extend(["### 단독 제거 실험", "", "정밀도 변화량은 반올림 전의 통합 정밀도에서 구했습니다.", "",
                          *table(["조건","정답","전체","통합 정밀도","변화 (%p)"], sub), ""])
        if tag == "e3":
            lines.extend(["[사용한 좌표](E3/details/checkpoints_used.json) · "
                          "[점별 오차](E3/details/errors.csv) · [모델 행렬](E3/details/models.json)", ""])
        if tag == "e9":
            lines.extend(["![평행 이동 중 앞쪽 서가가 겹쳐 보이는 Set 2](final_panoramas/set2.png)", ""])
    lines.extend(["## 추가 대조 실험", "",
                  f"두 기법을 모두 적용한 E3를 기준으로 정규화를 빼면 평균 오차가 {extra['정규화 제거']}px, "
                  f"재추정을 빼면 {extra['재추정 제거']}px 증가했습니다.", "",
                  "Set 1의 두 쌍에 SIFT V0와 비율 0.75를 적용했습니다. "
                  f"10개 시드에서 두 쌍의 반복 수 합을 평균하면 고정 방식은 {extra['fixed 두 쌍 반복 합의 평균']}회, "
                  f"적응형은 {extra['adaptive 두 쌍 반복 합의 평균']}회입니다. "
                  f"최종 V3 합성에는 쌍당 {extra['쌍별 RANSAC']}회 고정을 적용했습니다.", "",
                  "[시드별 기록](discussion/by_seed.csv) · [추가 실험 통계](discussion/)", ""])
    return "\n".join(lines)
