Test set: 548 held-out images (never used for checkpoint selection).

| config | seeds | mAP50-95 | mAP50 | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | 3 | 16.3 ± 0.1 | 29.3 ± 0.3 | 16.8 ± 0.5 | 8.5 ± 0.1 | 2.9 ± 0.1 | 50.5 ± 0.1 | 18.8 ± 0.8 | 14.7 ± 0.4 | 7.9 ± 1.0 | 4.2 ± 0.8 | 24.2 ± 1.1 | 14.4 ± 0.4 |
| abl_a4_yolo11n_1280 | 3 | 20.5 ± 0.5 | 35.9 ± 0.6 | 22.4 ± 0.3 | 12.5 ± 0.1 | 6.4 ± 0.4 | 55.2 ± 0.2 | 23.4 ± 0.6 | 18.4 ± 1.8 | 10.6 ± 0.1 | 6.0 ± 0.3 | 30.6 ± 1.7 | 19.1 ± 0.4 |
| confirm_yolo26s_baseline | 2 | 25.0 ± 0.1 | 42.3 ± 0.4 | 29.4 ± 0.0 | 15.9 ± 0.5 | 10.3 ± 0.4 | 59.2 ± 0.4 | 28.3 ± 0.2 | 23.5 ± 0.4 | 15.9 ± 0.3 | 7.2 ± 2.2 | 37.8 ± 1.7 | 23.1 ± 0.6 |
| abl_a5_yolo11n_sliced | 3 | 18.9 ± 0.1 | 33.5 ± 0.2 | 20.7 ± 0.6 | 10.5 ± 0.4 | 5.0 ± 0.5 | 54.2 ± 0.3 | 23.7 ± 0.8 | 16.1 ± 0.3 | 8.5 ± 0.6 | 4.8 ± 0.9 | 29.2 ± 1.1 | 16.5 ± 0.4 |
| abl_a6_yolo11n_1280_sliced | 3 | 23.4 ± 0.5 | 40.1 ± 0.6 | 26.7 ± 0.2 | 14.8 ± 0.3 | 8.4 ± 0.7 | 58.3 ± 0.2 | 28.1 ± 0.7 | 20.6 ± 1.4 | 11.6 ± 0.4 | 6.9 ± 0.5 | 37.1 ± 1.5 | 21.3 ± 0.5 |
| confirm_yolo26s_sliced | 2 | 27.6 ± 0.1 | 46.2 ± 0.4 | 33.0 ± 0.3 | 18.2 ± 0.0 | 12.4 ± 0.3 | 61.2 ± 0.3 | 32.7 ± 0.9 | 25.5 ± 0.7 | 17.1 ± 1.1 | 8.2 ± 2.4 | 42.4 ± 0.8 | 25.5 ± 0.6 |

Values: AP (%) mean ± sample std over seeds.

Bootstrap 95% CI of AP50-95 (%), test images resampled, seeds averaged; n = replicates in which the class was present:

| config | mean | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | [15.6, 17.2] (n=1000) | [15.6, 18.2] (n=1000) | [7.8, 9.3] (n=1000) | [2.3, 3.7] (n=1000) | [48.9, 52.2] (n=1000) | [16.9, 20.9] (n=1000) | [12.2, 17.4] (n=1000) | [6.7, 9.6] (n=1000) | [2.9, 6.5] (n=1000) | [18.5, 29.9] (n=1000) | [13.4, 15.3] (n=1000) |
| abl_a4_yolo11n_1280 | [19.7, 21.5] (n=1000) | [21.1, 23.8] (n=1000) | [11.6, 13.4] (n=1000) | [5.3, 7.8] (n=1000) | [53.7, 56.8] (n=1000) | [21.2, 26.0] (n=1000) | [15.8, 21.4] (n=1000) | [9.1, 12.5] (n=1000) | [4.2, 8.5] (n=1000) | [24.6, 36.4] (n=1000) | [17.9, 20.2] (n=1000) |
| confirm_yolo26s_baseline | [24.2, 26.1] (n=1000) | [28.0, 30.9] (n=1000) | [14.8, 17.1] (n=1000) | [8.8, 12.0] (n=1000) | [57.6, 60.8] (n=1000) | [25.8, 31.1] (n=1000) | [20.2, 26.9] (n=1000) | [14.1, 18.3] (n=1000) | [5.1, 10.1] (n=1000) | [31.5, 43.8] (n=1000) | [21.9, 24.4] (n=1000) |
| abl_a5_yolo11n_sliced | [18.1, 19.9] (n=1000) | [19.5, 22.0] (n=1000) | [9.7, 11.3] (n=1000) | [4.2, 6.0] (n=1000) | [52.6, 55.9] (n=1000) | [21.3, 26.4] (n=1000) | [13.5, 18.9] (n=1000) | [7.3, 10.2] (n=1000) | [3.4, 7.1] (n=1000) | [23.4, 34.9] (n=1000) | [15.5, 17.6] (n=1000) |
| abl_a6_yolo11n_1280_sliced | [22.5, 24.4] (n=1000) | [25.5, 28.1] (n=1000) | [13.9, 15.9] (n=1000) | [7.1, 9.8] (n=1000) | [56.8, 59.9] (n=1000) | [25.6, 31.0] (n=1000) | [17.8, 23.6] (n=1000) | [10.0, 13.6] (n=1000) | [4.9, 9.6] (n=1000) | [30.5, 43.1] (n=1000) | [20.0, 22.6] (n=1000) |
| confirm_yolo26s_sliced | [26.7, 28.7] (n=1000) | [31.7, 34.4] (n=1000) | [17.1, 19.5] (n=1000) | [10.8, 14.4] (n=1000) | [59.7, 62.9] (n=1000) | [30.0, 35.6] (n=1000) | [22.4, 28.9] (n=1000) | [15.0, 19.5] (n=1000) | [6.1, 11.3] (n=1000) | [36.8, 48.3] (n=1000) | [24.2, 26.8] (n=1000) |

Paired bootstrap: abl_a6_yolo11n_1280_sliced − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +9.86 | [+9.25, +10.46] | 0.000 | 1000 |
| people | +6.26 | [+5.68, +6.87] | 0.000 | 1000 |
| bicycle | +5.49 | [+4.53, +6.45] | 0.000 | 1000 |
| car | +7.80 | [+7.33, +8.26] | 0.000 | 1000 |
| van | +9.38 | [+7.95, +10.92] | 0.000 | 1000 |
| truck | +5.91 | [+4.44, +7.50] | 0.000 | 1000 |
| tricycle | +3.72 | [+2.51, +4.95] | 0.000 | 1000 |
| awning-tricycle | +2.67 | [+1.18, +4.39] | 0.000 | 1000 |
| bus | +12.92 | [+9.74, +15.99] | 0.000 | 1000 |
| motor | +6.92 | [+6.23, +7.66] | 0.000 | 1000 |
| mean | +7.09 | [+6.59, +7.63] | 0.000 | 1000 |

Paired bootstrap: abl_a6_yolo11n_1280_sliced − abl_a4_yolo11n_1280 (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +4.33 | [+3.92, +4.74] | 0.000 | 1000 |
| people | +2.32 | [+1.86, +2.80] | 0.000 | 1000 |
| bicycle | +1.94 | [+1.40, +2.55] | 0.000 | 1000 |
| car | +3.08 | [+2.80, +3.38] | 0.000 | 1000 |
| van | +4.70 | [+3.93, +5.47] | 0.000 | 1000 |
| truck | +2.15 | [+1.20, +3.25] | 0.000 | 1000 |
| tricycle | +0.96 | [+0.34, +1.67] | 0.003 | 1000 |
| awning-tricycle | +0.82 | [+0.11, +1.80] | 0.010 | 1000 |
| bus | +6.55 | [+4.51, +8.51] | 0.000 | 1000 |
| motor | +2.24 | [+1.71, +2.88] | 0.000 | 1000 |
| mean | +2.91 | [+2.58, +3.27] | 0.000 | 1000 |

Paired bootstrap: confirm_yolo26s_sliced − confirm_yolo26s_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +3.64 | [+3.22, +4.05] | 0.000 | 1000 |
| people | +2.30 | [+1.87, +2.80] | 0.000 | 1000 |
| bicycle | +2.12 | [+1.54, +2.74] | 0.000 | 1000 |
| car | +2.01 | [+1.78, +2.25] | 0.000 | 1000 |
| van | +4.40 | [+3.62, +5.15] | 0.000 | 1000 |
| truck | +2.08 | [+1.17, +3.06] | 0.000 | 1000 |
| tricycle | +1.17 | [+0.46, +1.96] | 0.000 | 1000 |
| awning-tricycle | +1.05 | [+0.40, +1.82] | 0.003 | 1000 |
| bus | +4.58 | [+3.22, +6.13] | 0.000 | 1000 |
| motor | +2.35 | [+1.87, +2.93] | 0.000 | 1000 |
| mean | +2.57 | [+2.31, +2.89] | 0.000 | 1000 |

Sources: /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_metrics_abl_a5_yolo11n_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_metrics_abl_a5_yolo11n_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_metrics_abl_a5_yolo11n_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed0/test_metrics_abl_a6_yolo11n_1280_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed1/test_metrics_abl_a6_yolo11n_1280_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed2/test_metrics_abl_a6_yolo11n_1280_sliced.json, /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed0/test_metrics_confirm_yolo26s_sliced.json, /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed1/test_metrics_confirm_yolo26s_sliced.json
