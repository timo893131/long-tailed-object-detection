Test set: 548 held-out images (never used for checkpoint selection).

| config | seeds | mAP50-95 | mAP50 | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | 3 | 16.3 ± 0.1 | 29.3 ± 0.3 | 16.8 ± 0.5 | 8.5 ± 0.1 | 2.9 ± 0.1 | 50.5 ± 0.1 | 18.8 ± 0.8 | 14.7 ± 0.4 | 7.9 ± 1.0 | 4.2 ± 0.8 | 24.2 ± 1.1 | 14.4 ± 0.4 |

Values: AP (%) mean ± sample std over seeds.

Bootstrap 95% CI of AP50-95 (%), test images resampled, seeds averaged; n = replicates in which the class was present:

| config | mean | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | [15.6, 17.2] (n=1000) | [15.6, 18.2] (n=1000) | [7.8, 9.3] (n=1000) | [2.3, 3.7] (n=1000) | [48.9, 52.2] (n=1000) | [16.9, 20.9] (n=1000) | [12.2, 17.4] (n=1000) | [6.7, 9.6] (n=1000) | [2.9, 6.5] (n=1000) | [18.5, 29.9] (n=1000) | [13.4, 15.3] (n=1000) |

Sources: /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_metrics.json, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_metrics.json
