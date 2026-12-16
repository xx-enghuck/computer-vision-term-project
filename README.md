# Computer Vision Term Project · Panorama

[실험 결과 10개](results/RESULTS.md) · [보고서 수치와 근거](results/report_numbers.csv) · [Set 1 파노라마](results/final_panoramas/set1.png) · [Set 2 파노라마](results/final_panoramas/set2.png)

한자리에서 회전하며 찍은 영상과 옆으로 이동하며 찍은 영상으로 파노라마를 합성했습니다. 두 촬영 방식에서 특징점 매칭, 정렬 오차와 시차가 결과에 미치는 영향을 비교합니다.

![Set 1 · 회전 촬영 영상의 103개 프레임을 합성한 파노라마](results/final_panoramas/set1.png)

## 제출 자료

| 항목 | 파일 |
|---|---|
| [구현 코드](src/) | [단계별 함수](src/pipeline.py) · [실험별 함수](src/experiments.py) · [프레임 추출](src/extract_frames.py) · [실행 스크립트](run.sh) |
| [촬영 영상](data/videos/) | [Set 1 · 회전](data/videos/set1.MOV) · [Set 2 · 평행 이동](data/videos/set2.MOV) |
| [추출 프레임](data/frames/) | [Set 1 · 3장](data/frames/set1_frames/) 및 [요약](data/frames/set1_frames/summary.json) · [Set 2 · 4장](data/frames/set2_frames/) 및 [요약](data/frames/set2_frames/summary.json) |
| 5프레임 간격 추출 | [Set 1 · 103장](data/frames/set1_05_frames/) · [요약](data/frames/set1_05_frames/summary.json) · [프레임 번호](data/frames/set1_05_frames/manifest.csv) |
| 검증점과 실험 입력 | [검증점 10개](data/checkpoints.json) · [사전 예측과 관찰점](data/experiment_inputs/) |
| [실험 통계](results/) | [표와 그림](results/RESULTS.md) · [수치별 계산 근거](results/report_numbers.csv) · [4.3절 추가 실험](results/discussion/) |
| [최종 파노라마](results/final_panoramas/) | [Set 1](results/final_panoramas/set1.png) · [Set 2](results/final_panoramas/set2.png) · [Set 1 설정](results/final_panoramas/summary.json) · [102쌍의 통계](results/final_panoramas/per_pair.csv) |

두 MOV에서 GPS 좌표와 위치 정확도 정보를 제거했습니다. 영상과 음성은 재인코딩하지 않았습니다.

## 설치와 재현

저장소 루트에서 실행합니다. macOS Apple Silicon과 CPython 3.12.13에서 검증했으며, 패키지 버전은 [requirements.txt](requirements.txt)에 고정했습니다.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --verify
```

- **제출 파일 검산**은 `./run.sh --verify`로 실행합니다. 프레임, 실험별 통계와 파노라마를 [검증 기준](src/reference.json)과 대조하고, 세부 기록에서 표의 수치를 다시 계산합니다. 성공하면 마지막 줄에 `PASS`가 표시됩니다.
- **전체 재실행**은 `./run.sh --all`로 시작합니다. 빈 임시 폴더에서 두 영상을 다시 읽어 모든 계산을 마친 후 `data/frames/`와 `results/`를 교체합니다. 원본과 관찰점은 유지됩니다. 실행 후 `./run.sh --verify`로 비교할 수 있습니다.
- **개별 실험**은 아래 명령 중 하나를 실행합니다. 필요한 프레임이 없으면 자동으로 추출합니다. 이미 있으면 재사용합니다.

## 실험별 명령과 통계

실험 번호는 결과 폴더로 연결됩니다. **보고서 수치**는 원고의 표 순서대로 재계산한 값이며, 각 행의 ‘근거’ 열은 저장소 루트 기준 경로입니다.

| 실험 | 명령 | 보고서 수치 | 세부 측정 |
|---|---|---|---|
| [E1a · 특징점 검출](results/E1a/) | `./run.sh --e1a` | [Harris와 SIFT](results/E1a/report.csv) | [서가별 오차](results/E1a/details/adjacent_errors.csv) · [축소본 매칭](results/E1a/details/scale_matches.csv) |
| [E1b · SIFT 기술자](results/E1b/) | `./run.sh --e1b` | [기법별 정밀도](results/E1b/report.csv) | [42개 조건](results/E1b/table.csv) · [단독 제거](results/E1b/details/pooled_changes.csv) |
| [E2 · 거리 비율](results/E2/) | `./run.sh --e2` | [연장 후 인라이어](results/E2/report.csv) | [쌍별 반복](results/E2/details/trials.csv) · [합계](results/E2/details/totals.csv) |
| [E3 · 호모그래피](results/E3/) | `./run.sh --e3` | [재투영 오차](results/E3/report.csv) | [점별 오차](results/E3/details/errors.csv) · [조건별 평균](results/E3/details/means.csv) |
| [E4 · RANSAC](results/E4/) | `./run.sh --e4` | [평균과 표본분산](results/E4/report.csv) | [시드 10개 · 총 180회](results/E4/details/runs.csv) |
| [E5 · 워핑](results/E5/) | `./run.sh --e5` | [빈 픽셀](results/E5/report.csv) | [유효 영역](results/E5/details/coverage.csv) |
| [E6 · 블렌딩](results/E6/) | `./run.sh --e6` | [경계부 RGB 차이](results/E6/report.csv) | [경계별 측정](results/E6/details/seams.csv) |
| [E7 · 프레임 간격](results/E7/) | `./run.sh --e7` | [누적 오차](results/E7/report.csv) | [쌍별 행렬](results/E7/details/pairs.csv) · [끝점 오차](results/E7/details/endpoints.csv) |
| [E8 · 기준 프레임](results/E8/) | `./run.sh --e8` | [면적과 캔버스](results/E8/report.csv) | [면적](results/E8/details/areas.csv) · [경계](results/E8/details/bounds.json) |
| [E9 · 시차](results/E9/) | `./run.sh --e9` | [앞뒤 책장 오차](results/E9/report.csv) | [깊이별 통계](results/E9/details/depth.csv) |

각 실험 폴더의 `table.csv`에는 기본 조건별 측정값, `report.csv`에는 보고서 수치, `figure.png`에는 비교 그림, `summary.json`에는 실행 설정이 있습니다. `details/`에 원시 기록, 중간 계산, 보조 실험을 모았습니다.

**E2를 검산할 때** 기본 반복 상한은 쌍당 5,000회입니다. 기본 표와 그림은 이 상한에서 얻었습니다. 보고서 표에는 상한을 연장한 뒤 [합계 파일](results/E2/details/totals.csv)의 `adaptive_inliers`와 `adaptive_inlier_ratio`를 사용했습니다.

## 단계별 구현

[파노라마 처리 과정](src/pipeline.py)은 NumPy 배열 연산과 선형대수를 사용합니다. 영상 입출력, 색 변환, 시각화와 과제 제공 스크립트의 기능은 별도로 사용했습니다.

| 단계 | 함수 |
|---|---|
| 특징점 검출 | `harris_detector`, `sift_detector` |
| 대표 방향과 기술자 | `dominant_orientation`, `sift_descriptor` |
| 최근접 매칭 | `my_ratio_test` |
| 호모그래피 추정 | `normalize_points`, `dlt`, `fit_ransac` |
| 프레임 연결 | `chain_homographies`, `panorama_canvas` |
| 워핑과 보간 | `forward_warp`, `inverse_warp`, `bilinear` |
| 혼합 | `linear_alpha`, `alpha_blend` |

[기술자 개선](src/improvements.py)에는 Gaussian 가중치, 삼선형 보간과 0.2 제한 후 재정규화를 구현했습니다. [세부 측정 코드](src/measurements/)는 같은 실행에서 나온 자료를 바탕으로 보조 통계와 교차 검증을 수행합니다.

<details>
<summary><strong>검증점 출처와 실험 조건</strong></summary>

- E3는 [검증점 JSON](data/checkpoints.json)의 두 쌍에 각각 5개의 `[x, y, x_prime, y_prime]`을 사용합니다. 원점은 1,280 × 720 JPEG의 왼쪽 위입니다. 기존 6곳에 추가한 4곳은 직접 표시해 둔 그림에서 좌표를 복원했습니다. [좌표 출처](data/experiment_inputs/E3/point_source.json)와 [실제 사용한 좌표](results/E3/details/checkpoints_used.json)를 제공합니다. 모델 추정 후 이 10점에서 평가했습니다.
- [E1a 기준점](data/experiment_inputs/E1a/adjacent_landmarks.csv), [E7 단방향 관찰점](data/experiment_inputs/E7/landmarks.json), [E9 깊이별 관찰점](data/experiment_inputs/E9/landmarks.json)은 AI를 활용해 표시한 보조 자료입니다. E1a는 인접 쌍에서 두 서가 모델 중 하나에 3px 이내로 맞으면 추정 정답으로 셌습니다. 축소·회전 복사본은 알려진 변환의 오차가 2px 미만이면 정답입니다.
- [실험별 입력](data/experiment_inputs/)의 `prediction.json`은 당시의 예측과 조건을 보존합니다. 당시 기록에 적힌 프레임 폴더, 영상, 검증점은 각각 `data/frames/`, `data/videos/`, `data/checkpoints.json`에서 찾을 수 있습니다. E2의 [V3 비교](results/E2/details/supplement_v3/)는 보조 실험입니다.
- E1b의 통합 정밀도는 6조건의 정답 합을 매칭 합으로 나눈 값입니다. 변화량은 반올림 전에 계산했습니다. E4는 적응형 종료와 재추정을 끄고 시드 10개의 표본분산을 계산했습니다. E6의 차이는 두 경계의 유효 행 수를 반영한 가중평균입니다.
- E7은 두 방향의 변환을 따로 추정했습니다. 단방향은 관찰점 5개, 왕복은 격자 63개를 사용합니다. 60프레임 간격만 480번에서 끝나므로 공통 480번 오차도 함께 비교했습니다.
- 최종 Set 1은 SIFT V3, 비율 0.75, 임곗값 3px, 쌍당 500회 고정, 중앙 인덱스 51, 역방향 양선형 보간과 혼합 폭 50px입니다. 4.3절의 [반복 수 비교](results/discussion/by_seed.csv)는 V0에서 두 쌍의 반복 합을 시드 10개에 걸쳐 평균한 별도 실험입니다. 최종 Set 2는 E9의 기본 V0 결과입니다.

</details>

<details>
<summary><strong>추가 명령과 원고 수치 대조</strong></summary>

| 명령 | 동작 |
|---|---|
| `./run.sh --extract` | 세 프레임 폴더와 각 폴더의 `manifest.csv`, `summary.json`을 다시 생성합니다. |
| `./run.sh --final` | [두 파노라마](results/final_panoramas/)를 만듭니다. Set 2는 E9 결과를 사용하며 없으면 E9부터 실행합니다. |
| `./run.sh --discussion` | [추가 대조 실험](results/discussion/)과 [DLT 풀이 비교](results/discussion/solvers.csv)를 실행합니다. |
| `./run.sh --numbers --e3` | [검산 코드](src/report_numbers.py)로 E3 수치를 다시 계산합니다. 다른 실험도 같은 방식으로 지정할 수 있습니다. |
| `./run.sh --e3 --seed 1` | 다른 시드의 기본 측정 결과를 `scratch/experiments/`에 저장합니다. |

모든 실험과 검산은 Word 없이 실행할 수 있습니다. 원본 Word 문서가 있으면 아래 명령에서 경로를 바꿔 표 10개의 수치 209개와 본문 수치 66개를 대조할 수 있습니다. 본문 문장이 달라졌다면 `--body`를 빼고 표부터 대조합니다. CSV는 새 파일 이름을 지정하세요.

```sh
./run.sh --numbers --docx "/path/to/final.docx" --body --csv comparison.csv
```

스크립트는 `CV_PYTHON`, `.venv/bin/python`, 시스템 Python 순으로 찾습니다. 실행 권한이 없으면 `sh run.sh --e3`처럼 실행합니다. 메모리가 부족하면 기본 동시 작업 2개를 `./run.sh --all --jobs 1`로 줄일 수 있습니다. 운영체제, 디코더, 선형대수 라이브러리가 다르면 표시값이 같아도 파일 해시가 달라질 수 있습니다. 이 경우 [보고서 수치](results/report_numbers.csv)와 세부 기록을 비교하세요.

</details>

## 참고 자료와 도구

- 강의 자료 Lecture 3, 6, 7과 과제 제공 [extract_frames.py](src/extract_frames.py), [test_pairs.py](src/test_pairs.py)를 사용했습니다. 제공된 복사본 생성과 정답 판정 함수를 호출했습니다.
- D. G. Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), 2004, 5–6절. 기술자 개선과 제거 비교의 근거입니다.
- R. Hartley와 A. Zisserman, [Multiple View Geometry in Computer Vision, Chapter 4](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/WebPage/chapter_4.html). 좌표 정규화, DLT와 RANSAC을 참고했습니다.
- [NumPy의 SVD 문서](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)를 참고해 4점 DLT에서 전체 오른쪽 특이벡터를 구했습니다.
- ChatGPT와 Codex를 과제 해석, 구현, 보조 관찰점 표시, 실험 검산과 재실행 절차 정리에 사용했습니다.
