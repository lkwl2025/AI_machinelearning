# 기말 프로젝트: 영상 기반 운동 동작 인식 (스쿼트 · 런지 · 점핑잭)

AI & Machine Learning · 20233528 이기욱 · 1분반

카메라 한 대로 찍은 영상에서 MediaPipe BlazePose 3D 관절 좌표를 뽑고, 1초(30프레임) 구간마다
**스쿼트 / 런지 / 점핑잭**을 분류한다. 최종 모델은 **시점 정규화 + MLP + 직접 촬영 데이터 추가 +
좌우 반전 증강(E4)** 이다.

## 1. 결과 요약

테스트는 학습·검증에 한 번도 쓰지 않은 사람 2명(p1, p4)의 직접 촬영 영상 18편(905구간)이다.

| 실험 | 바꾼 것 | 테스트 구간 정확도 | 테스트 영상 정확도 |
|---|---|---|---|
| E0 | 제공 베이스라인 MLP, 원본 좌표 | 78.3% | 77.8% |
| E1 | 입력: 시점 정규화 | 91.3% (seed 3회 88.8 ± 2.8) | 94.4% |
| E2 | 모델: 1D-CNN / GRU | 85.2% / 70.4% | 88.9% / 72.2% |
| E3 | 데이터: 직접 촬영 p2·p3 학습 추가 | 89.5 ± 1.2% (seed 3회) | 96.3% |
| **E4 (최종)** | 학습: 좌우 반전 증강 | **90.2 ± 1.4%** (seed 3회) | **98.1%** |

- 사람 한 명씩 빼는 교차검증(LOSO): 87.1 ± 12.0% → 반전 증강 후 89.7 ± 10.3%
- 가장 많이 헷갈린 쌍은 **런지 → 점핑잭**이고, 오른쪽을 보고 찍은 사람(p2, p4)의 측면·대각선 런지에 몰려 있다.
- 그림: `results/figures/` (실험 비교, 시점별 정확도, 혼동 행렬, LOSO 히트맵, 실패 클립 타임라인)
- 실험별 상세: `results/<실험>/` (metrics.json, 혼동 행렬, 학습 곡선, 영상별 예측 per_video.csv), 요약표 `results/experiments.csv`

## 2. 환경

```bash
conda create -n ai_ml_final python=3.10 -y
conda activate ai_ml_final
pip install -r requirements.txt
```

Python 3.10, macOS (Apple M1 Pro)에서 작업했고, Linux(Python 3.10, CPU)에서도 아래 명령 그대로 재현을 확인했다.
mediapipe는 0.10.21로 고정해야 한다(1.x에서 `mp.solutions`가 제거됨, 부록 참고).

## 3. 재실행 순서

원본 영상은 개인정보·저작권 때문에 올리지 않았고 **키포인트(npz)만** 올렸다. 그래서 재현은 p2부터 바로 된다.

| 단계 | 스크립트 | 하는 일 | 필요한 것 |
|---|---|---|---|
| p1 | `p1_create_raw_keypoints.py` | 영상 → MediaPipe 3D 키포인트(npz) | 원본 영상 (레포에 없음) |
| p1_2 | `p1_2_post_processing.py` | 후처리 비교(3차 과제). 학습 입력에는 쓰지 않음 | 키포인트 |
| p2 | `p2_create_dataset.py` | 30프레임 구간(stride 15)으로 자르고 **영상·사람 단위**로 분할 | 키포인트 |
| p3 | `p3_train.py` | 학습·평가, 결과 저장 | p2 결과 |
| p4 | `p4_demo.py` | 처음 보는 영상에 예측을 그려 MP4로 저장 | 영상 + 모델 |
| p5, p6 | `p5_analyze.py`, `p6_report_figures.py` | 시점·사람별 표, 보고서 그림 | p3 결과 |

### 학습 명령 (레포 루트에서)

```bash
# 최종 모델 E4: 테스트 = p1, p4 / 학습 = 유튜브 + 직접 촬영 p2, p3 / 좌우 반전 증강
python scripts/p2_create_dataset.py --test-subjects p1 p4 --include-self
python scripts/p3_train.py --tag E4_mirror_s42 --model mlp --feature norm --mirror --seed 42

# 베이스라인 E0: 학습 = 유튜브만, 원본 좌표
python scripts/p2_create_dataset.py --test-subjects p1 p4
python scripts/p3_train.py --tag E0_baseline_test --model mlp --feature raw

# 보고서의 모든 실험(E0~E4, seed 반복, LOSO)과 그림을 한 번에 (CPU 약 10분)
bash scripts/run_all.sh
```

결과는 `results/<tag>/`, 모델은 `checkpoints/<tag>.pth`에 저장된다.

**재현 시 참고:** seed를 고정해도 컴퓨터·PyTorch 버전에 따라 1회 실행 값은 몇 %p 달라진다.
맥(M1)에서 E4 seed 42/1/2는 88.6 / 91.0 / 90.9%, Linux CPU에서는 92.6 / 86.7 / 90.8%였다
(평균 90.2 ± 1.4% vs 90.0 ± 2.4%). 그래서 보고서는 1회 값이 아니라 seed 3회 평균 ± 표준편차로 비교한다.

### 데모 실행

```bash
# 원본 영상으로 (MediaPipe 실행 후 예측, 약 1분)
python scripts/p4_demo.py --video 내영상.mp4 --true lunge

# 이미 뽑아 둔 키포인트 재사용 (data/self_keypoints에 같은 이름이 있을 때)
python scripts/p4_demo.py --video data/self_train_videos/lunge/p4_lunge_side.MOV --use-saved --true lunge
```

`results/demo/<영상이름>_demo.mp4`가 만들어진다. 화면에는 관절, 예측 라벨, 세 클래스의 확신도 막대,
맞음(초록)·틀림(빨강) 테두리, 영상 전체의 구간별 예측 띠가 표시된다. `--true`를 빼면 테두리는 회색이다.
기본 모델은 `checkpoints/E4_final.pth`(= E4_mirror_s42)이다.

## 4. 데이터

| 구분 | 사람 | 영상 | 역할 |
|---|---|---|---|
| 유튜브 | 15명 내외 | 클래스당 5편, 총 15편 (`data/raw_keypoints/`) | 학습 4편 + 검증 1편 (클래스마다) |
| 직접 촬영 p2, p3 | 친구 2명 (장소 2곳) | 1인 9편 (3동작 × 정면·측면·대각선) | 학습 |
| 직접 촬영 p1, p4 | 본인, 친구 1명 (장소 2곳) | 1인 9편 | **테스트 전용** |

- 유튜브 출처(URL, 사용 구간, 검출률): `data/sources.csv`
- 직접 촬영 키포인트: `data/self_keypoints/<클래스>/p<N>_<클래스>_<front|side|diag>.npz`
- 1080p 30fps, 카메라 높이 약 1m, 거리 2.5~3m. 사람·장소·촬영 세션이 학습과 테스트에서 겹치지 않는다.

## 5. 폴더 구조

```
scripts/        p1 ~ p6, common.py(구간 자르기·시점 정규화·좌우 반전), models.py(MLP/CNN/GRU), run_all.sh
data/           raw_keypoints/(유튜브), self_keypoints/(직접 촬영), sources.csv
checkpoints/    실험별 학습된 모델 (.pth), E4_final.pth = 최종 모델
results/        실험별 결과, experiments.csv, figures/
report/         3차 과제 그림
utils/          수업 제공 3D 뷰어
```

레포에 올리지 않은 것: 원본·데모 영상(`data/raw_videos/`, `data/self_train_videos/`, `*.mp4`, `*.mov`),
다시 만들 수 있는 산출물(`data/dataset/`, `data/processed/`, `data/unity_demo/`), 수업 예제 MNIST.

---

# 부록: Assignment 3 (3D Motion Data Post-Processing)

데이터 준비 단계에 해당하는 3차 과제 기록이다. 후처리 순서를 왜 그렇게 잡았는지,
그 결과가 어땠는지가 들어 있어 남겨 둔다.

AI & Machine Learning · 20233528 이기욱 · 1분반

영상에서 MediaPipe BlazePose로 3D 모션 데이터를 추출하고, 데이터의 문제를 찾아
후처리로 개선한 뒤 전후를 비교한다. 기말 프로젝트(Video-based Human Action
Recognition)의 데이터 준비 단계에 해당한다.

---

## 1. 환경 설치

```bash
conda create -n ai_ml_final python=3.10 -y
conda activate ai_ml_final
pip install "mediapipe==0.10.21" "opencv-python==4.11.0.86" "numpy<2" \
            pytubefix pandas matplotlib scipy tqdm viser
```

### mediapipe 버전을 반드시 0.10.21로 고정할 것

mediapipe 1.0부터 legacy Solutions API(`mp.solutions.pose`)가 **제거됐다.**
제공된 코드 전체가 이 API를 쓰므로 1.x에서는 다음 에러로 실행이 중단된다.

```
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

`numpy<2`는 mediapipe 0.10.x가 numpy 1.x 기준으로 빌드되어 있기 때문이다.
PyTorch는 이번 과제에 필요 없어 제외했다 (기말에서 `pip install torch`로 추가).

실행 환경: macOS (Apple M1 Pro), Python 3.10

---

## 2. 실행 순서

```bash
cd scripts

# ① 영상 -> 3D 키포인트 추출 (클래스 폴더에 저장)
python p1_create_raw_keypoints.py --class-name squat \
       --url "https://youtube.com/shorts/-5LhNSMBrEs"
python p1_create_raw_keypoints.py --class-name lunge \
       --url "https://youtube.com/shorts/RR12_IShaOI"

# ② 문제 진단 — 그림 5장 + 정량 지표
python a3_diagnose.py -i ../data/raw_keypoints/squat/<name>.npz -l RAW \
                      -o ../report/squat_raw

# ③ 후처리 — 8개 preset 전부 생성
python p1_2_post_processing.py --preset all

# ④ 전후 비교표 + 막대그래프
python a3_compare.py

# ⑤ 전후 3D 동시 재생 (http://localhost:8080)
python p1_2_post_processing.py --preset ours --visualize <name>

# ⑥ Unity용 before/after CSV 생성
python a3_export_unity.py

```

리포지토리에는 `data/raw_keypoints`(①의 결과)까지만 올라가 있다.
②~⑥의 산출물은 위 명령으로 재생성된다.

### Unity 시각화

`AI_ML_Unity_Final/UnityProject`(수업 제공 프로젝트)를 **Unity 2021.3.22f1**로 연다.
다른 버전은 에디터 스크립트에서 컴파일 에러가 날 수 있다.

1. `Assets/Scenes/BlazePose` 열기
2. Hierarchy에서 `World` 선택
3. **▶ Play를 먼저 누른다** (Play 상태에서만 CSV를 불러온다)
4. `CSV Loader: Load CSV File Directory` → `data/unity_demo` 선택
5. `Select CSV Data`에 인덱스 입력 → `Import CSV`
6. `reset & play animation`

---

## 3. 파일 구성

| 경로 | 내용 |
|---|---|
| `scripts/p1_create_raw_keypoints.py` | **수정** — 키포인트 추출 |
| `scripts/p1_2_post_processing.py` | **수정** — 후처리, preset 8종 |
| `scripts/a3_motion.py` | **신규** — 입출력 / 품질 지표 / 필터 (numpy만 사용) |
| `scripts/a3_diagnose.py` | **신규** — 문제 진단 그림과 지표 |
| `scripts/a3_compare.py` | **신규** — preset 비교표와 막대그래프 |
| `scripts/a3_export_unity.py` | **신규** — Unity용 before/after CSV |
| `scripts/*_ORIGINAL_backup.py` | 수업 제공 원본 (비교용, 미수정) |
| `scripts/p2~p4_*.py` | 수업 제공 원본 (기말에서 사용) |
| `utils/viser_test.py` | 수업 제공 3D 뷰어 |
| `data/raw_keypoints/` | 클래스별 키포인트 (`squat/`, `lunge/`) |
| `report/` | 그림, `comparison.md` |

### p1_create_raw_keypoints.py 변경점

1. **검출 실패 프레임 보존** — 원본은 `pose_world_landmarks`가 없는 프레임을 건너뛰어
   시간축에 구멍이 생겨도 드러나지 않는다. NaN으로 자리를 남긴다.
2. **이미지 좌표 동시 저장 + 프레임 이탈 집계** — 월드 좌표는 골반 기준이라 관절이 화면
   밖으로 나가도 값이 정상으로 보이고 검출률도 100 %로 찍힌다. 정규화 이미지 좌표(0~1)를
   `image_xy`로 함께 저장하고, 범위를 벗어난 관절 비율을 `out_of_frame_rate`로 기록한다.
   이 지표로 런지 후보 5편을 걸러 이탈률 0.0 %인 영상을 골랐다.
3. **메타데이터 저장** — fps / 전체·검출 프레임 수 / 해상도 / 출처 URL을 `_meta.json`에 기록.
4. **영상마다 Pose 인스턴스 재생성** — 원본은 전역 인스턴스를 재사용해 앞 영상의
   추적 상태가 다음 영상 첫 프레임에 영향을 준다.
5. **최고 해상도 스트림 선택** — 원본의 `.first()`는 해상도를 보지 않는다.
6. `--class-name`, `--no-smooth-landmarks`, `--drop-undetected` 등 실험용 옵션 추가.

---

## 4. 후처리 파이프라인

```
RAW (T,33,3) -> ① 결측 보간 -> ② 메디안 필터(k=5)
             -> ③ Savitzky-Golay(w=9, poly=2) -> ④ 높이 보정(제공) -> PROCESSED
```

**순서가 핵심이다.** ④ 높이 보정은 두 발 중 낮은 쪽 y를 전신 33개 관절에서 빼는
연산인데, 발이 전체에서 뼈 길이 변동이 가장 큰 관절이다. 평활화 없이 ④를 먼저
적용하면 가장 불안정한 관절의 노이즈가 전신에 복사된다.

preset `ours_noheight`는 ④만 제외한 대조군으로, 높이 보정의 기여를 분리해 본다.

---

## 5. 결과 요약

사용한 영상: 스쿼트 `Bodyweight_Squats` 254프레임 / 런지 `Lunge_Form_Guide` 954프레임,
둘 다 1080×1920 · 30 fps.

| 지표 | 스쿼트 RAW | provided | ours | 런지 RAW | provided | ours |
|---|---|---|---|---|---|---|
| 지터 (평균 가속도) | 7.16 | 8.85 (+24 %) | **2.19 (−69 %)** | 14.95 | 18.18 (+22 %) | **5.21 (−65 %)** |
| 가속도 상위 5 % | 20.29 | 23.20 | 5.61 | 44.63 | 52.12 | 17.52 |
| 발 y 최솟값 | −0.8432 | 0.0000 | 0.0000 | −0.8727 | 0.0000 | 0.0000 |
| 프레임 수 | 254 | 254 | 254 | 954 | **952** | 954 |

- 제공된 후처리는 발을 지면에 붙이는 목적은 달성하지만 **지터를 악화시킨다.**
- 순서를 바꾼 제안 방법은 두 목적을 모두 달성하며, **서로 다른 두 영상에서 재현됐다.**
- 런지의 검출 실패 2프레임에서 `provided`는 954 → 952로 시간축이 줄어든다. 제안 방법은
  NaN으로 보존한 뒤 보간해 954를 유지한다.
- **검출 성공률만으로는 데이터 품질을 판단할 수 없다.** 두 영상 모두 검출률이 100 %에
  가깝지만 `visibility<0.5` 비율은 7.0 % vs 11.4 %다. 처음 고른 런지 영상은 검출률
  100 %였는데도 뒤쪽 발이 97.8 % 프레임에서 화면 밖이었다 (변경점 2 참고).

전체 8개 preset 비교는 `report/comparison.md` 참고.

---

## 6. 한계

- 정답 모션 캡처 데이터가 없어 지터·뼈 길이 변동 같은 **대리 지표**로 품질을 판단했다.
- 가림 구간에서 좌표 자체가 틀린 경우는 평활화로 교정되지 않는다.
- 월드 좌표의 축은 사람이 아니라 카메라 기준이다. 런지 영상은 한 편 안에서도 532프레임을
  기점으로 측면에서 정면으로 카메라가 바뀌는데, 어깨선으로 추정한 촬영각이 76.1° → 9.3°로
  떨어지면서 같은 사람의 같은 동작인데 발목 간 거리의 z축 성분이 0.246 → 0.606으로 2.5배가
  된다. 이런 데이터로 학습하면 모델이 동작 대신 시점을 학습할 수 있어, 기말에서는 골반·어깨
  방향 기준의 시점 정규화가 선결 과제다 (측면 529프레임만 쓰면 스쿼트와 시점이 통일된다).
- 높이 보정은 전역 이동(global translation)을 복원하지 않으며, 프레임마다 발을 0으로
  맞추므로 점프 같은 수직 이동은 복원이 불가능해진다.
- one-Euro 필터가 지터 수치는 더 낮았으나 파라미터 탐색은 하지 않았다.
- 후처리가 분류 정확도를 실제로 높이는지는 기말 프로젝트에서 동일 조건 학습으로 검증한다.
