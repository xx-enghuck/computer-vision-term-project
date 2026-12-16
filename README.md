# Computer Vision Term Project · Panorama

스마트폰으로 촬영한 두 영상에서 프레임을 추출하고 NumPy로 파노라마를 합성합니다. Set 1은 한 자리에서 카메라를 회전했고, Set 2는 옆으로 이동하면서 촬영했습니다. 두 번째 영상에서는 깊이가 다른 책장에 생기는 시차를 분석합니다.

[실험표와 파노라마](output/RESULTS.md) · [표 수치와 근거 CSV](output/report_numbers.csv) · [검증점 JSON](checkpoints.json)

![Set 1 최종 파노라마](output/final/set1.png)

## 설치와 재현

프로젝트 루트에서 실행합니다. 검증 환경은 Apple Silicon, macOS, CPython 3.12.13입니다. 사용한 NumPy, Pillow, OpenCV 버전은 [requirements.txt](requirements.txt)에 고정했습니다.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --verify
```

**영상부터 새로 계산하려면** 다음 두 명령을 실행합니다. `output/`을 미리 지울 필요가 없습니다.

```sh
./run.sh --all
./run.sh --verify
```

- `--all`은 빈 임시 폴더에서 원본 MOV 두 개를 다시 디코딩합니다. 추출, E1a~E9, 두 파노라마와 추가 대조 실험을 마친 뒤 `output/`을 새 결과로 교체합니다. 이 폴더에는 생성물만 두세요.
- `--verify`는 저장한 파일의 무결성을 검사하고 세부 기록에서 표의 수치를 다시 계산합니다. [이전 결과의 검산 기준](checks/reference.json)은 검증할 때만 읽습니다. 정상적으로 일치하면 마지막 줄에 `PASS`를 출력합니다.
- 메모리가 부족하면 `./run.sh --all --jobs 1`로 한 작업씩 실행합니다. 기본값은 동시 작업 2개입니다. 전체 재실행에는 디스크 여유 공간과 시간이 필요합니다.
- 셸에서 실행 권한이 없으면 `sh run.sh --e3`처럼 호출합니다. 셸 스크립트는 `CV_PYTHON`, 프로젝트의 `.venv/bin/python`, 시스템 Python 순으로 인터프리터를 찾습니다. 가상환경을 활성화했다면 `python reproduce.py --all`과 `python reproduce.py --verify`도 사용할 수 있습니다.

## 실험별 명령

각 명령은 필요한 프레임이 없으면 동영상에서 추출하고, 해당 실험의 기본 표와 세부 통계를 함께 계산합니다. 단일 실험은 이미 존재하는 추출 프레임을 재사용합니다. 결과 경로는 `output/experiments/실험명/`입니다.

| 명령 | 비교 | 보고서 수치의 근거 |
|---|---|---|
| `./run.sh --e1a` | Harris, SIFT와 세 축소 배율 | [서가별 오차](output/experiments/e1a/adjacent_errors.csv) · [축소본 매칭](output/experiments/e1a/scale_matches.csv) |
| `./run.sh --e1b` | 3종 축소와 3종 회전, 기술자 7종 | [42개 조건](output/experiments/e1b/table.csv) · [단독 제거](output/experiments/e1b/pooled_changes.csv) |
| `./run.sh --e2` | 거리 비율 off, 0.6, 0.75, 0.9 | [쌍별 반복](output/experiments/e2/trials.csv) · [연장 결과](output/experiments/e2/totals.csv) |
| `./run.sh --e3` | 좌표 정규화와 전체 인라이어 재추정 | [점별 오차](output/experiments/e3/errors.csv) · [조건별 평균](output/experiments/e3/means.csv) |
| `./run.sh --e4` | 반복 3종 × 임곗값 3종 × 10회 | [시드별 기록](output/experiments/e4/runs.csv) · [평균과 표본분산](output/experiments/e4/table.csv) |
| `./run.sh --e5` | 정방향·역방향 워핑과 두 보간법 | [유효 영역과 빈 픽셀](output/experiments/e5/coverage.csv) |
| `./run.sh --e6` | 혼합 폭 0, 10, 50, 200px, 전체 겹침 | [경계별 RGB 차이](output/experiments/e6/seams.csv) |
| `./run.sh --e7` | 5, 15, 30, 60프레임 간격 | [쌍별 행렬](output/experiments/e7/pairs.csv) · [끝점 오차](output/experiments/e7/endpoints.csv) |
| `./run.sh --e8` | 첫 프레임과 중앙 프레임 | [면적](output/experiments/e8/areas.csv) · [캔버스](output/experiments/e8/bounds.json) |
| `./run.sh --e9` | Set 2 앞·뒤 책장의 시차 | [깊이별 오차](output/experiments/e9/depth.csv) · [파노라마](output/final/set2.png) |

각 실험의 `table.csv`는 기본 조건별 측정값, `report.csv`는 보고서 순서의 수치와 계산 근거입니다. CSV의 ‘근거’ 열에는 저장소 루트에서 시작하는 파일 경로를 적었습니다. 여러 파일을 참조할 때는 ` + `로 구분했습니다. `summary.json`에는 설정과 측정 파일 목록이 있고 `figure.png`는 비교 그림입니다. `prediction.json`에는 원래 예측 시점과 조건이 남아 있습니다.

| 추가 명령 | 생성하는 자료 |
|---|---|
| `./run.sh --extract` | 두 세트의 기본 프레임과 Set 1의 5프레임 간격 추출본, 각 폴더의 `manifest.csv` 및 `summary.json` |
| `./run.sh --final` | [Set 1](output/final/set1.png)과 [Set 2](output/final/set2.png), [최종 설정](output/final/summary.json), [쌍별 통계](output/final/per_pair.csv) |
| `./run.sh --discussion` | [시드별 반복](output/discussion/measurements/by_seed.csv), [DLT 풀이](output/discussion/solvers.csv), [캔버스](output/discussion/measurements/canvas.csv), [보간](output/discussion/measurements/splat.csv), [왕복 대조](output/discussion/measurements/cycle.csv) |

## 입력 자료와 검증점

두 MOV 파일에서 촬영 위치와 위치 정확도 정보를 제거했습니다. 영상과 음성은 재인코딩하지 않았습니다. [검증 기준](checks/reference.json)의 영상 해시는 이 저장소에 포함된 파일을 기준으로 합니다.

| 입력 | 추출 결과 |
|---|---|
| [set1.MOV](set1.MOV) | [회전 촬영 3장과 요약](output/set1_frames/summary.json) · [기본 프레임](output/set1_frames/) |
| [set2.MOV](set2.MOV) | [평행 이동 4장과 요약](output/set2_frames/summary.json) · [기본 프레임](output/set2_frames/) |
| Set 1을 5프레임마다 추출 | [103장과 요약](output/final/set1_05_frames/summary.json) · [합성 입력](output/final/set1_05_frames/) |

E3는 [checkpoints.json](checkpoints.json)의 `0-1`, `1-2`에 각각 5개의 `[x, y, x_prime, y_prime]`을 사용합니다. 좌표는 추출한 1,280 × 720 JPEG의 왼쪽 위가 원점입니다. 기존에 선택한 6곳과 추가로 선택한 4곳을 반영했습니다. 추가 4곳의 좌표는 저장된 표시 그림에서 복원했습니다. [좌표 출처](inputs/e3/point_source.json)와 [실제 사용한 사본](output/experiments/e3/checkpoints_used.json)을 함께 제공합니다. 예비 실험의 주석은 당시 기록입니다. 모델을 추정한 후 이 10점에서 오차를 평가합니다.

E1a의 [서가 기준점](inputs/e1a/adjacent_landmarks.csv), E7의 [단방향 관찰점](inputs/e7/landmarks.json), E9의 [깊이별 관찰점](inputs/e9/landmarks.json)은 AI를 활용해 표시한 별도 보조 자료입니다. E1a에서 인접 쌍의 추정 정답은 두 서가 모델 중 하나에 3px 이내로 맞는 경우이고, 축소·회전 복사본은 알려진 변환의 오차가 2px 미만인 경우입니다.

## 단계별 구현

핵심 계산은 [pipeline.py](pipeline.py)에 있습니다. 영상 입출력·색 변환·그리기와 제공 스크립트에서 사용하는 기능 외에는 NumPy 배열 연산과 선형대수를 사용합니다.

| 단계 | 진입 함수 |
|---|---|
| 특징점 검출 | `harris_detector`, `sift_detector` |
| 대표 방향과 기술자 | `dominant_orientation`, `sift_descriptor` |
| 최근접 매칭 | `my_ratio_test` |
| 호모그래피 추정 | `normalize_points`, `dlt`, `fit_ransac` |
| 프레임 연결 | `chain_homographies`, `panorama_canvas` |
| 워핑과 보간 | `forward_warp`, `inverse_warp`, `bilinear` |
| 혼합 | `linear_alpha`, `alpha_blend` |

[experiments.py](experiments.py)는 실험별 기본 측정을, [measurements/](measurements/)는 같은 실행에서 나온 자료의 보조 통계와 교차 검증을 담당합니다. [improvements.py](improvements.py)는 Gaussian 가중치, 삼선형 보간과 0.2 제한 후 재정규화를 구현합니다. 강의의 이산 방향과 고정된 16 × 16 창을 유지해 각 추가 기법의 효과를 측정했습니다.

## 표를 읽을 때

- E1b는 각 기법을 차례로 추가하고 V3에서 한 번에 하나씩 뺍니다. 통합 정밀도는 전체 정답 수를 전체 매칭 수로 나누며, 변화량은 반올림 전에 계산합니다.
- E2의 기본 반복 상한은 쌍당 5,000회입니다. `table.csv`와 `figure.png`는 기본 결과입니다. 보고서의 인라이어와 비율에는 상한을 늘린 후 [totals.csv](output/experiments/e2/totals.csv)의 `adaptive_inliers`와 `adaptive_inlier_ratio`를 사용합니다. [V3 실험](output/experiments/e2/supplement_v3/e2/)은 보조 비교입니다.
- E4는 적응형 종료와 재추정을 끄고 10개 시드의 표본분산을 계산합니다. E6은 두 경계의 유효 행 수를 반영한 평균입니다.
- E7은 정방향과 역방향을 따로 추정합니다. 단방향은 독립 관찰점 5개, 왕복은 9 × 7 격자 63개를 씁니다. 60프레임 간격만 480번에서 끝나므로 공통 480번 오차도 제공합니다.
- Set 1 최종 합성은 SIFT V3, 비율 0.75, 임곗값 3px, 쌍당 500회 고정, 중앙 인덱스 51, 역방향 양선형 보간과 혼합 폭 50px입니다. 4.3절의 적응형 반복 비교는 V0에서 두 쌍의 반복 합을 10개 시드로 평균한 별도 실험입니다. Set 2는 E9의 기본 V0 결과를 유지했습니다.

### 수치 다시 계산하기

```sh
.venv/bin/python report_numbers.py --e3
.venv/bin/python report_numbers.py --e7
.venv/bin/python report_numbers.py --discussion
```

[report_numbers.py](report_numbers.py)는 표준 라이브러리만 사용합니다. 전체 수치와 근거는 [report_numbers.csv](output/report_numbers.csv)에 있습니다. 원고 없이도 모든 실험과 검산을 실행할 수 있습니다.

원본 Word 문서가 있다면 아래 명령에서 문서 경로를 바꾸면 됩니다. 10개 표의 수치 209개와 본문 수치 66개를 대조합니다. 본문은 당시 문장 구조를 기준으로 비교하므로 원고를 수정했다면 먼저 `--body`를 빼고 실행하세요. 비교 CSV는 기존 파일을 덮어쓰지 않도록 새 이름으로 저장합니다.

```sh
.venv/bin/python report_numbers.py --docx "/path/to/final.docx" --body --csv comparison.csv
```

`--verify`는 파일 바이트와 반올림 전 값도 엄격히 대조합니다. 운영체제, 영상 디코더나 선형대수 라이브러리가 다르면 같은 표시값에서도 해시가 바뀔 수 있습니다. 그 경우 `output/report_numbers.csv`와 해당 실험의 세부 파일을 함께 비교하세요. 다른 조건으로 시험하려면 `./run.sh --e3 --seed 1`처럼 추가 인자를 전달합니다. 기본 측정만 `scratch/experiments/`에 저장되며 제출용 결과는 그대로 유지됩니다.

## 참고 자료와 도구

- 강의 자료 Lecture 3, 6, 7과 과제에서 제공한 [extract_frames.py](extract_frames.py), [test_pairs.py](test_pairs.py)를 사용했습니다. 제공된 복사본 생성과 정답 판정 함수를 호출하며 해당 파일의 자체 시험용 특징점 검출기는 실행하지 않습니다.
- D. G. Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), 2004, 5–6절. 기술자 개선과 제거 비교의 근거입니다.
- R. Hartley와 A. Zisserman, [Multiple View Geometry in Computer Vision, Chapter 4](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/WebPage/chapter_4.html). 좌표 정규화, DLT와 RANSAC을 참고했습니다.
- [NumPy의 SVD 문서](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)를 참고해 4점 DLT에서 전체 오른쪽 특이벡터를 구했습니다.
- ChatGPT와 Codex를 과제 해석, 구현, 보조 관찰점 표시, 실험 검산과 재실행 절차 정리에 사용했습니다.
