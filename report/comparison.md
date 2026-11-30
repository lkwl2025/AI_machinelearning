# 후처리 전후 비교

## Bodyweight_Squats

| 지표 | RAW (후처리 전) | provided | interp | interp_median | ma | savgol | one_euro | ours_noheight | ours |
|---|---|---|---|---|---|---|---|---|---|
| 프레임 수 | 254 | 254 | 254 | 254 | 254 | 254 | 254 | 254 | 254 |
| 결측 프레임 | 0 | **0** | **0** | **0** | **0** | **0** | **0** | **0** | **0** |
| 지터(평균 가속도) | 7.16 | 8.85 | 8.85 | 7.17 | 2.2 | 2.51 | **1.66** | 1.82 | 2.19 |
| 가속도 상위5% | 20.29 | 23.2 | 23.2 | 19.85 | 5.43 | 6.3 | **4.62** | 4.66 | 5.61 |
| 뼈길이 변동계수 | 0.0593 | 0.0593 | 0.0593 | 0.059 | 0.058 | 0.0588 | **0.0555** | 0.0585 | 0.0585 |
| 발 y 최솟값 | -0.8432 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.8428 | 0.0 |
| 발 y 표준편차 | 0.1797 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1796 | 0.0 |
| 평균 속도(동작 크기) | 0.2693 | 0.3555 | 0.3555 | 0.325 | 0.3001 | 0.31 | 0.2803 | 0.2228 | 0.3037 |

적용 단계

| preset | 단계 |
|---|---|
| provided | drop_missing → height_correction |
| interp | interpolate → height_correction |
| interp_median | interpolate → median(k=5) → height_correction |
| ma | interpolate → moving_average({'k': 5}) → height_correction |
| savgol | interpolate → savgol({'window': 9, 'poly': 2}) → height_correction |
| one_euro | interpolate → one_euro({'min_cutoff': 1.0, 'beta': 0.3}) → height_correction |
| ours_noheight | interpolate → median(k=5) → savgol({'window': 9, 'poly': 2}) |
| ours | interpolate → median(k=5) → savgol({'window': 9, 'poly': 2}) → height_correction |

![compare](compare_Bodyweight_Squats.png)


## Lunge_Form_Guide

| 지표 | RAW (후처리 전) | provided | interp | interp_median | ma | savgol | one_euro | ours_noheight | ours |
|---|---|---|---|---|---|---|---|---|---|
| 프레임 수 | 954 | 952 | 954 | 954 | 954 | 954 | 954 | 954 | 954 |
| 결측 프레임 | 2 | **0** | **0** | **0** | **0** | **0** | **0** | **0** | **0** |
| 지터(평균 가속도) | 14.95 | 18.18 | 17.7 | 12.77 | 4.97 | 6.0 | **4.13** | 4.2 | 5.21 |
| 가속도 상위5% | 44.63 | 52.12 | 52.68 | 40.21 | 15.73 | 19.3 | **12.61** | 15.12 | 17.52 |
| 뼈길이 변동계수 | 0.1267 | **0.1269** | 0.1297 | 0.1294 | 0.1295 | 0.1301 | 0.1316 | 0.1305 | 0.1305 |
| 발 y 최솟값 | -0.8727 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.8709 | 0.0 |
| 발 y 표준편차 | 0.1038 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.105 | 0.0 |
| 평균 속도(동작 크기) | 0.4096 | 0.5193 | 0.5185 | 0.4142 | 0.3747 | 0.4171 | 0.3141 | 0.3223 | 0.3995 |

적용 단계

| preset | 단계 |
|---|---|
| provided | drop_missing → height_correction |
| interp | interpolate → height_correction |
| interp_median | interpolate → median(k=5) → height_correction |
| ma | interpolate → moving_average({'k': 5}) → height_correction |
| savgol | interpolate → savgol({'window': 9, 'poly': 2}) → height_correction |
| one_euro | interpolate → one_euro({'min_cutoff': 1.0, 'beta': 0.3}) → height_correction |
| ours_noheight | interpolate → median(k=5) → savgol({'window': 9, 'poly': 2}) |
| ours | interpolate → median(k=5) → savgol({'window': 9, 'poly': 2}) → height_correction |

![compare](compare_Lunge_Form_Guide.png)
