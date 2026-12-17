# Robot Trajectory V22 Predict

로봇 팔 **집어서 옮기기(pick-and-place)** 에피소드의 관절 로그(CSV)만 보고
**성공/실패 판정, 0~100 성공 점수, 행동 군집**을 내는 예측 파이프라인입니다.
Real 로봇 로그와 Sim(시뮬레이션) 로그를 모두 받아, 어느 환경의 데이터인지 스스로 판별한 뒤 환경에 맞는 모델을 적용합니다.

![python](https://img.shields.io/badge/python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![model](https://img.shields.io/badge/model-L2%20Logistic%20Regression-green)
![version](https://img.shields.io/badge/pipeline-v4-lightgrey)

---

## 목차

1. [주요 기능](#주요-기능)
2. [폴더 구조](#폴더-구조)
3. [빠른 시작](#빠른-시작)
4. [파이프라인 전체 흐름](#파이프라인-전체-흐름)
5. [입력 데이터 형식](#입력-데이터-형식)
6. [특징 19개](#특징-19개)
7. [모델과 점수 계산](#모델과-점수-계산)
8. [출력 형식](#출력-형식)
9. [재학습](#재학습)
10. [설계 원칙과 한계](#설계-원칙과-한계)

---

## 주요 기능

| 기능 | 설명 |
|---|---|
| **도메인 자동 판별** | 손가락 `명령 − 실제 상태` 차이와 기록 간격으로 Real / Sim을 구분하고 `확정 / 추정 / 불확실`로 신뢰도를 표시 |
| **작업 팔 자동 감지** | 손가락 명령이 더 크게 닫히는 팔을 작업 팔로 보고, 오른팔이면 왼팔 기준으로 거울 반전 |
| **형식 통일** | 1차(Real)·2차(Sim) CSV 열 이름 차이, BOM, CRLF, 열 순서, 모르는 열을 모두 흡수 |
| **성공/실패 + 점수** | 규제(L2) 로지스틱 회귀의 로그오즈를 `0~100` 점수로 바꾸고, 점수에 크게 기여한 특징 3개를 설명으로 표시 |
| **Sim 전용 2특성 모델** | Sim은 운반 중 평균 속도와 손목 pitch 중앙값 2개만 쓰는 작은 로지스틱 모델(JSON)로 판정 |
| **행동 군집** | 환경별 PCA + K-Means 군집 이름과 근거, 학습 분포에서 멀리 떨어진 에피소드 경고 |
| **안전장치** | 학습 범위 밖 특징은 잘라서(clip) 쓰고 경고, 파일 하나가 깨져도 전체 실행은 멈추지 않음 |

## 폴더 구조

```
Robot_Trajectory_V22_Predict/
├── predict.py                  # 데모 실행 파일: 폴더 안 CSV 전부 판정 (학습 없음)
├── common.py                   # 공통 전처리: 읽기 → 이름 통일 → 작업 팔 → 재표본화 → 구간 → 특징
├── sim_logistic.py             # Sim 2특성 로지스틱 모델의 저장 형식 검증과 계산
├── train.py                    # v4 학습·평가, 보고서(report_v4.md)와 군집 표 생성
├── tools/
│   └── train_sim_logistic.py   # Sim 2특성 모델 재학습 스크립트
├── models_v4.joblib            # 학습된 v4 번들 (Real 모델, 군집, 설정값)
├── models_sim_logistic.json    # 학습된 Sim 2특성 모델 (사람이 읽을 수 있는 JSON)
└── requirements.txt            # 학습 당시 환경 버전
```

## 빠른 시작

```bash
# 1. 환경 준비 (학습 환경: Python 3.14.7)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. 예측 실행: 폴더 안의 *.csv 를 하위 폴더까지 전부 처리
python predict.py <CSV_폴더> --out results/predictions.csv
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `folder` | (필수) | 에피소드 CSV가 들어 있는 폴더 |
| `--out` | `results/predictions.csv` | 결과 CSV 경로 (UTF-8 BOM, 엑셀에서 바로 열림) |
| `--model` | `models_v4.joblib` | v4 모델 번들 |
| `--sim-model` | `models_sim_logistic.json` | Sim 2특성 로지스틱 모델 |
| `--legacy-sim` | 꺼짐 | Sim 2특성 모델 대신 v4 번들 안의 기존 Sim 분기 사용 |

> `models_v4.joblib`은 scikit-learn 버전이 다르면 열리지 않거나 경고가 날 수 있습니다. `requirements.txt` 버전을 그대로 쓰는 것을 권장합니다.

## 파이프라인 전체 흐름

```mermaid
flowchart TD
    A[에피소드 CSV] --> B[읽기 · 열 이름 통일<br/>1차 형식 → 2차 형식]
    B --> C[작업 팔 감지<br/>오른팔이면 거울 반전]
    C --> D[도메인 단서 계산<br/>재표본화 전 원본 값]
    D --> E[30 Hz 재표본화]
    E --> F[구간 나누기<br/>다가가기 / 쥔 채 운반]
    F --> G{쥐기 명령 있음?}
    G -- 없음 --> H[규칙상 실패 · 0점]
    G -- 있음 --> I[특징 19개 추출]
    I --> J{도메인}
    J -- Real --> K[Real L2 로지스틱<br/>Clipper → StandardScaler → LR]
    J -- Sim --> L[Sim 2특성 L2 로지스틱<br/>놓기 전 운반 구간 원본 로그]
    K --> M["로그오즈 L → 점수 = clip(50 + k·L, 0, 100)"]
    L --> M
    M --> N[군집 배정<br/>PCA + K-Means]
    N --> O[results/predictions.csv]
```

### 단계별 설명

1. **읽기·이름 통일**: 열 이름으로만 읽으므로 열 순서와 추가 메타 열은 상관없습니다. 1차(Real) 형식 이름은 2차(Sim) 형식으로 바꿉니다.
   - 예: `state.l_hand_index` → `observation.state.left_index`, `thumb_y` → `thumb_aux`, `thumb_p` → `thumb`
2. **작업 팔 감지**: 왼팔·오른팔 중 손가락 명령 평균의 최댓값이 큰 쪽이 작업 팔입니다. 오른팔이면 좌우 열을 바꾸고 roll·yaw 관절(`sh_r`, `sh_y`, `wr_y`, `wr_r`)의 부호를 뒤집어 왼팔 기준으로 맞춥니다.
3. **도메인 단서** (재표본화 전):
   - 기록 간격 중앙값 `dt`: `0.06초`보다 짧으면 Real 쪽
   - 쥔 동안 손가락 `명령 − 실제` 평균 차이 `gap`: `0.3`보다 크면 Sim 쪽 (학습 데이터에서 Real ≤ 0.003, Sim ≥ 0.70)
   - 두 단서가 같으면 `확정`, 엇갈리면 손가락 차이를 따르고 `추정`, 둘 다 없으면 `불확실`
4. **30 Hz 재표본화**: timestamp 기준 선형 보간. 프레임 수로 재는 특징이 기록 간격에 영향받지 않게 합니다.
5. **구간 나누기**: 손가락 명령 평균이 `1.2`를 넘는 가장 긴 구간이 쥔 구간(운반)입니다. 1.5초보다 짧게 끊긴 구간은 하나로 합칩니다. 그 앞은 다가가기 구간입니다.
6. **특징 추출**: 아래 19개 특징을 계산합니다.

## 입력 데이터 형식

한 파일 = 한 에피소드입니다. 필요한 열은 다음과 같습니다 (작업 팔 쪽만 있으면 됩니다).

| 종류 | 열 이름 (2차 형식 기준, 왼팔 예) |
|---|---|
| 시간 | `timestamp` |
| 팔 관절 상태 7개 | `observation.state.l_{sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r}` |
| 팔 관절 명령 7개 | `action.l_{sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r}` |
| 손 상태 6개 | `observation.state.left_{index, middle, ring, pinky, thumb, thumb_aux}` |
| 손 명령 6개 | `action.left_{index, middle, ring, pinky, thumb, thumb_aux}` |

처리할 수 없는 파일(빈 파일, 필요한 열 없음, 1초 미만 등)은 결과의 `error` 열에 사유가 기록되고 나머지 파일은 계속 처리됩니다.

## 특징 19개

| 구분 | 특징 | 의미 |
|---|---|---|
| 시간 | `dur_approach`, `dur_carry` | 다가가는 시간, 옮기는 시간 |
| 손 | `grip_close_frames`, `grip_open_frames` | 쥐는 데 / 펴는 데 걸린 프레임 (10%→90% 전이) |
| 손 | `thumb_max` | 엄지 최대 각도 (기본 학습에서는 제외) |
| 다가가기 | `speed_mean_approach`, `speed_max_approach` | 관절 공간 평균·최고 속도 |
| 다가가기 | `jerk_mean_approach`, `path_approach`, `track_err_approach` | 저크, 이동량, 명령 추종 오차 |
| 운반 | `speed_mean_carry`, `speed_max_carry` | 관절 공간 평균·최고 속도 |
| 운반 | `jerk_mean_carry`, `path_carry`, `track_err_carry` | 저크, 이동량, 명령 추종 오차 |
| 놓기 | `speed_at_release` | 놓는 순간 앞뒤 5프레임 평균 팔 속도 |
| 손목 | `wr_y_range_carry`, `wr_p_range_carry`, `wr_r_range_carry` | 운반 중 손목 yaw·pitch·roll 변화폭 |

## 모델과 점수 계산

### Real 모델

- `Clipper`(학습 범위로 자르기) → `StandardScaler` → `LogisticRegression(L2)`
- 규제 강도 `C ∈ {0.01, 0.03, 0.1, 0.3, 1.0}`는 안쪽 5-fold log-loss로 선택
- 타이밍 특징 4개는 **시간 분할 2종**(ep1–32 → 33–48, ep17–48 → 1–16)에서 모두 나을 때만 유지 (결과를 보기 전에 정한 규칙)
- 평가: 시간 분할, 반복 층화 5-fold × 시드 5, LOOCV, 라벨 섞기(permutation) 검정, GaussianNB 비교

### Sim 모델 (`models_sim_logistic.json`)

놓기 직전까지의 운반 구간 **원본** 관절 로그로 2개 특징만 계산합니다.

| 특징 | 설명 | 표준화 계수 |
|---|---|---|
| `speed_mean_carry` | 운반 중 평균 관절 속도 (이동량 / 시간) | +0.090 |
| `wr_p_med_carry` | 운반 중 손목 pitch 중앙값 | −0.315 |

- `StandardScaler` + `LogisticRegression(C=0.1)`, 기준 확률 0.5
- 학습: Sim 43개 에피소드 (최종 라벨 기준 성공 16 / 실패 27)
- 모델을 JSON으로 저장하고, 로드할 때 특징 이름·파라미터 개수·유한값·범위를 검증합니다.

### 점수

```
L      = 로지스틱 회귀의 로그오즈 (특징별 기여의 합 + 절편)
score  = clip(50 + k · L, 0, 100)
prob   = 1 / (1 + exp(-L))
```

- Real: `k`는 학습 OOF 로그오즈 95% 분위가 ±40점이 되도록 정함 (경계 50점은 그대로)
- Sim: `k = 20`
- 신뢰도: `|prob − 0.5| ≥ 0.3` 높음, `≥ 0.15` 보통, 그 외 낮음. Sim은 최대 `보통`, 도메인이 `확정`이 아니면 `낮음`
- `score_detail`에는 점수에 가장 크게 기여한 특징 3개를 `특징 이름 +점수` 형태로 보여줍니다.

### 군집

환경별로 19개 특징 → 결측 중앙값 대체 → z-score(±3 자름) → PCA(분산 80%, 2~6차원) → K-Means(n_init 200, seed 0).
`k = 2..5` 중 크기 ≥ 5, 부분표본 ARI ≥ 0.6, K-Means–Ward ARI ≥ 0.5, 그룹 ARI < 0.5, 이름 구별 조건을 모두 통과한 가장 큰 `k`를 씁니다.
통과한 `k`가 없으면 `구조 약함` 표시가 붙고, 학습 분포의 95% 거리보다 멀면 `cluster_far = True`가 됩니다.

## 출력 형식

`results/predictions.csv`의 열:

| 열 | 내용 |
|---|---|
| `file` | 파일 이름 |
| `domain`, `domain_confidence`, `domain_reason` | 판별한 환경(real/sim), 확정·추정·불확실, 판별 근거 |
| `arm` | 작업 팔 (left/right) |
| `pred` | 성공 / 실패 |
| `prob_success` | 성공 확률 |
| `score` | 0~100 성공 점수 |
| `confidence` | 높음 / 보통 / 낮음 / 규칙 |
| `reason`, `score_detail` | 사용한 모델, 점수 기여 상위 3개 특징 |
| `cluster_name`, `cluster_evidence`, `cluster_far`, `cluster_note` | 군집 이름과 근거, 분포 밖 여부, 메모 |
| `warning` | 학습 범위 밖이라 잘린 특징 |
| `error` | 처리 실패 사유 |

콘솔 출력 예:

```
file  domain  domain_confidence  pred  score  confidence  cluster_name  cluster_far  error
...   (파일마다 한 줄)

N개 파일 → results/predictions.csv  (오류 M개)
```

## 재학습

학습 데이터(CSV)는 용량·배포 문제로 저장소에 포함하지 않았습니다. `train.py`는 다음 위치를 기대합니다.

```
<상위 폴더>/
├── data/
│   ├── raw/{success,fail}/*.csv                                           # Real
│   └── sim_raw/26_2_machinelearning_2nd_data/data/{success,fail}/*.csv    # Sim
└── Robot_Trajectory_V22_Predict/   (이 저장소)
```

```bash
# v4 전체 학습·평가 → models_v4.joblib, report_v4.md, results/cluster_*.csv, features_v4.csv
python train.py --labels final        # 최종 라벨 (sim ep21 성공 → 실패 수정 반영)
python train.py --labels original     # 원래 라벨로 비교

# Sim 2특성 모델만 다시 학습 → models_sim_logistic.json
python tools/train_sim_logistic.py <labels.csv와 episode_*.csv가 든 ZIP 또는 폴더>
```

## 설계 원칙과 한계

- **결과를 보기 전에 규칙을 고정**: 특징 후보, 통과 기준(AUC ≥ 0.6, 색 분할 AUC ≥ 0.55 등), 확률 표시 규칙(Brier ≤ 0.25)을 먼저 정하고 평가했습니다.
- **누수 방지**: 하이퍼파라미터 선택과 특징 선택은 모두 fold 안(nested)에서 합니다.
- **작은 데이터에 맞춘 단순한 모델**: 에피소드 수가 수십 개 수준이라(Sim 43개) 규제 로지스틱 회귀를 쓰고, 복잡한 모델 대신 해석 가능한 기여도를 제공합니다.
- **한계**: 오른팔 거울 반전은 대칭을 가정한 것으로 URDF로 확인하지 않았습니다. Sim 모델은 43개로 학습해 신뢰도를 최대 `보통`으로 제한했습니다.
