Test set: 548 held-out images (never used for checkpoint selection).

| config | seeds | mAP50-95 | mAP50 | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | 3 | 16.3 ± 0.1 | 29.3 ± 0.3 | 16.8 ± 0.5 | 8.5 ± 0.1 | 2.9 ± 0.1 | 50.5 ± 0.1 | 18.8 ± 0.8 | 14.7 ± 0.4 | 7.9 ± 1.0 | 4.2 ± 0.8 | 24.2 ± 1.1 | 14.4 ± 0.4 |
| abl_a1_yolo11n_classbalanced | 3 | 16.4 ± 0.1 | 29.4 ± 0.1 | 17.0 ± 0.3 | 8.3 ± 0.1 | 3.2 ± 0.1 | 50.5 ± 0.3 | 19.2 ± 0.5 | 15.4 ± 0.8 | 8.1 ± 0.9 | 3.2 ± 1.0 | 24.6 ± 1.8 | 14.3 ± 0.5 |
| abl_a2_yolo11n_rfs | 3 | 16.5 ± 0.2 | 29.5 ± 0.3 | 16.9 ± 0.1 | 8.4 ± 0.2 | 3.2 ± 0.2 | 50.7 ± 0.2 | 19.0 ± 0.8 | 15.7 ± 0.6 | 7.6 ± 0.8 | 4.5 ± 1.2 | 24.5 ± 1.8 | 14.4 ± 0.3 |
| abl_a4_yolo11n_1280 | 3 | 20.5 ± 0.5 | 35.9 ± 0.6 | 22.4 ± 0.3 | 12.5 ± 0.1 | 6.4 ± 0.4 | 55.2 ± 0.2 | 23.4 ± 0.6 | 18.4 ± 1.8 | 10.6 ± 0.1 | 6.0 ± 0.3 | 30.6 ± 1.7 | 19.1 ± 0.4 |
| abl_a3_yolo11n_copypaste | 3 | 16.5 ± 0.1 | 29.6 ± 0.3 | 16.9 ± 0.2 | 8.3 ± 0.4 | 3.1 ± 0.0 | 50.7 ± 0.2 | 19.2 ± 0.4 | 15.2 ± 0.7 | 8.0 ± 0.3 | 4.1 ± 0.7 | 24.7 ± 1.0 | 14.5 ± 0.2 |
| abl_a5_yolo11n_sliced | 3 | 18.9 ± 0.1 | 33.5 ± 0.2 | 20.7 ± 0.6 | 10.5 ± 0.4 | 5.0 ± 0.5 | 54.2 ± 0.3 | 23.7 ± 0.8 | 16.1 ± 0.3 | 8.5 ± 0.6 | 4.8 ± 0.9 | 29.2 ± 1.1 | 16.5 ± 0.4 |

Values: AP (%) mean ± sample std over seeds.

Bootstrap 95% CI of AP50-95 (%), test images resampled, seeds averaged; n = replicates in which the class was present:

| config | mean | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | [15.6, 17.2] (n=1000) | [15.6, 18.2] (n=1000) | [7.8, 9.3] (n=1000) | [2.3, 3.7] (n=1000) | [48.9, 52.2] (n=1000) | [16.9, 20.9] (n=1000) | [12.2, 17.4] (n=1000) | [6.7, 9.6] (n=1000) | [2.9, 6.5] (n=1000) | [18.5, 29.9] (n=1000) | [13.4, 15.3] (n=1000) |
| abl_a1_yolo11n_classbalanced | [15.7, 17.3] (n=1000) | [15.8, 18.3] (n=1000) | [7.6, 9.1] (n=1000) | [2.6, 4.1] (n=1000) | [48.9, 52.2] (n=1000) | [17.2, 21.5] (n=1000) | [12.9, 18.3] (n=1000) | [6.8, 9.8] (n=1000) | [2.1, 4.9] (n=1000) | [18.6, 30.5] (n=1000) | [13.3, 15.3] (n=1000) |
| abl_a2_yolo11n_rfs | [15.8, 17.3] (n=1000) | [15.7, 18.2] (n=1000) | [7.6, 9.2] (n=1000) | [2.5, 4.1] (n=1000) | [49.1, 52.4] (n=1000) | [17.1, 21.2] (n=1000) | [13.2, 18.5] (n=1000) | [6.3, 9.2] (n=1000) | [3.1, 6.7] (n=1000) | [18.7, 29.9] (n=1000) | [13.4, 15.4] (n=1000) |
| abl_a4_yolo11n_1280 | [19.7, 21.5] (n=1000) | [21.1, 23.8] (n=1000) | [11.6, 13.4] (n=1000) | [5.3, 7.8] (n=1000) | [53.7, 56.8] (n=1000) | [21.2, 26.0] (n=1000) | [15.8, 21.4] (n=1000) | [9.1, 12.5] (n=1000) | [4.2, 8.5] (n=1000) | [24.6, 36.4] (n=1000) | [17.9, 20.2] (n=1000) |
| abl_a3_yolo11n_copypaste | [15.7, 17.4] (n=1000) | [15.7, 18.3] (n=1000) | [7.6, 9.1] (n=1000) | [2.4, 4.1] (n=1000) | [49.1, 52.4] (n=1000) | [17.3, 21.5] (n=1000) | [12.8, 17.8] (n=1000) | [6.7, 9.8] (n=1000) | [2.8, 6.4] (n=1000) | [18.8, 30.7] (n=1000) | [13.5, 15.5] (n=1000) |
| abl_a5_yolo11n_sliced | [18.1, 19.9] (n=1000) | [19.5, 22.0] (n=1000) | [9.7, 11.3] (n=1000) | [4.2, 6.0] (n=1000) | [52.6, 55.9] (n=1000) | [21.3, 26.4] (n=1000) | [13.5, 18.9] (n=1000) | [7.3, 10.2] (n=1000) | [3.4, 7.1] (n=1000) | [23.4, 34.9] (n=1000) | [15.5, 17.6] (n=1000) |

Paired bootstrap: abl_a1_yolo11n_classbalanced − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +0.15 | [-0.03, +0.36] | 0.055 | 1000 |
| people | -0.22 | [-0.41, -0.02] | 0.989 | 1000 |
| bicycle | +0.35 | [+0.06, +0.66] | 0.009 | 1000 |
| car | +0.02 | [-0.14, +0.16] | 0.388 | 1000 |
| van | +0.44 | [-0.13, +1.00] | 0.067 | 1000 |
| truck | +0.72 | [-0.08, +1.57] | 0.045 | 1000 |
| tricycle | +0.19 | [-0.54, +0.86] | 0.313 | 1000 |
| awning-tricycle | -0.95 | [-1.99, -0.03] | 0.976 | 1000 |
| bus | +0.36 | [-1.29, +2.08] | 0.353 | 1000 |
| motor | -0.11 | [-0.38, +0.18] | 0.793 | 1000 |
| mean | +0.09 | [-0.16, +0.33] | 0.237 | 1000 |

Paired bootstrap: abl_a2_yolo11n_rfs − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +0.09 | [-0.11, +0.29] | 0.193 | 1000 |
| people | -0.14 | [-0.37, +0.11] | 0.866 | 1000 |
| bicycle | +0.28 | [-0.08, +0.63] | 0.067 | 1000 |
| car | +0.18 | [+0.02, +0.35] | 0.011 | 1000 |
| van | +0.21 | [-0.47, +0.87] | 0.269 | 1000 |
| truck | +0.98 | [+0.05, +1.84] | 0.019 | 1000 |
| tricycle | -0.27 | [-1.02, +0.39] | 0.802 | 1000 |
| awning-tricycle | +0.31 | [-0.49, +1.14] | 0.229 | 1000 |
| bus | +0.25 | [-1.39, +1.96] | 0.392 | 1000 |
| motor | +0.03 | [-0.27, +0.32] | 0.413 | 1000 |
| mean | +0.19 | [-0.08, +0.43] | 0.082 | 1000 |

Paired bootstrap: abl_a3_yolo11n_copypaste − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +0.08 | [-0.16, +0.32] | 0.237 | 1000 |
| people | -0.22 | [-0.44, +0.00] | 0.970 | 1000 |
| bicycle | +0.19 | [-0.18, +0.56] | 0.177 | 1000 |
| car | +0.18 | [+0.02, +0.37] | 0.016 | 1000 |
| van | +0.46 | [-0.17, +1.14] | 0.078 | 1000 |
| truck | +0.51 | [-0.44, +1.58] | 0.162 | 1000 |
| tricycle | +0.13 | [-0.56, +0.74] | 0.397 | 1000 |
| awning-tricycle | -0.04 | [-0.81, +0.66] | 0.578 | 1000 |
| bus | +0.50 | [-1.26, +2.40] | 0.292 | 1000 |
| motor | +0.11 | [-0.19, +0.39] | 0.241 | 1000 |
| mean | +0.19 | [-0.08, +0.47] | 0.089 | 1000 |

Paired bootstrap: abl_a4_yolo11n_1280 − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +5.54 | [+5.17, +5.96] | 0.000 | 1000 |
| people | +3.94 | [+3.51, +4.36] | 0.000 | 1000 |
| bicycle | +3.55 | [+2.76, +4.35] | 0.000 | 1000 |
| car | +4.71 | [+4.35, +5.04] | 0.000 | 1000 |
| van | +4.67 | [+3.62, +5.78] | 0.000 | 1000 |
| truck | +3.75 | [+2.23, +5.24] | 0.000 | 1000 |
| tricycle | +2.75 | [+1.66, +3.75] | 0.000 | 1000 |
| awning-tricycle | +1.84 | [+0.54, +3.13] | 0.002 | 1000 |
| bus | +6.37 | [+3.87, +9.00] | 0.000 | 1000 |
| motor | +4.68 | [+4.15, +5.17] | 0.000 | 1000 |
| mean | +4.18 | [+3.79, +4.59] | 0.000 | 1000 |

Paired bootstrap: abl_a5_yolo11n_sliced − abl_a0_yolo11n_baseline (AP50-95, pp):

| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |
|---|---|---|---|---|
| pedestrian | +3.84 | [+3.42, +4.25] | 0.000 | 1000 |
| people | +1.94 | [+1.56, +2.34] | 0.000 | 1000 |
| bicycle | +2.09 | [+1.57, +2.66] | 0.000 | 1000 |
| car | +3.76 | [+3.43, +4.10] | 0.000 | 1000 |
| van | +4.92 | [+4.01, +5.99] | 0.000 | 1000 |
| truck | +1.45 | [+0.53, +2.49] | 0.000 | 1000 |
| tricycle | +0.62 | [-0.03, +1.28] | 0.031 | 1000 |
| awning-tricycle | +0.61 | [-0.15, +1.43] | 0.054 | 1000 |
| bus | +5.00 | [+3.42, +6.64] | 0.000 | 1000 |
| motor | +2.15 | [+1.65, +2.67] | 0.000 | 1000 |
| mean | +2.64 | [+2.36, +2.96] | 0.000 | 1000 |

Sources: /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a1_yolo11n_classbalanced_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a1_yolo11n_classbalanced_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a1_yolo11n_classbalanced_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a2_yolo11n_rfs_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a2_yolo11n_rfs_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a2_yolo11n_rfs_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a3_yolo11n_copypaste_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a3_yolo11n_copypaste_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a3_yolo11n_copypaste_seed2/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_metrics_abl_a5_yolo11n_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_metrics_abl_a5_yolo11n_sliced.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_metrics_abl_a5_yolo11n_sliced.json
