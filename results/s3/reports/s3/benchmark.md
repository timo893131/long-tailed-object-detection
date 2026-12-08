Hardware: Tesla T4; torch 2.11.0+cu130, CUDA 13.0, ultralytics 8.4.228. Batch 1, 548 test frames decoded in memory, end-to-end predict() (pre-process + forward + post-process/NMS). 'actual' is the precision the predictor really ran in.

| config | precision (actual) | imgsz | mean ms | p50 ms | p90 ms | FPS | weights |
|---|---|---|---|---|---|---|---|
| abl_a0_yolo11n_baseline | fp16 (fp16) | 960 | 12.9 | 12.9 | 13.7 | 77.4 | trained run abl_a0_yolo11n_baseline_seed0 |
| abl_a0_yolo11n_baseline | fp32 (fp32) | 960 | 11.2 | 11.3 | 11.8 | 89.5 | trained run abl_a0_yolo11n_baseline_seed0 |
| abl_a4_yolo11n_1280 | fp16 (fp16) | 1280 | 14.5 | 14.4 | 15.2 | 68.9 | trained run abl_a4_yolo11n_1280_seed0 |
| abl_a4_yolo11n_1280 | fp32 (fp32) | 1280 | 15.6 | 15.5 | 16.0 | 64.3 | trained run abl_a4_yolo11n_1280_seed0 |
| abl_a5_yolo11n_sliced | fp16 (fp16) | 960 | 44.4 | 45.5 | 49.5 | 22.5 | trained run abl_a0_yolo11n_baseline_seed0 |
| abl_a5_yolo11n_sliced | fp32 (fp32) | 960 | 40.3 | 41.3 | 45.6 | 24.8 | trained run abl_a0_yolo11n_baseline_seed0 |
| abl_a6_yolo11n_1280_sliced | fp16 (fp16) | 1280 | 53.4 | 54.1 | 59.2 | 18.7 | trained run abl_a4_yolo11n_1280_seed0 |
| abl_a6_yolo11n_1280_sliced | fp32 (fp32) | 1280 | 62.4 | 62.5 | 70.0 | 16.0 | trained run abl_a4_yolo11n_1280_seed0 |
| confirm_yolo26s_baseline | fp16 (fp16) | 1280 | 15.9 | 15.8 | 16.5 | 63.1 | trained run confirm_yolo26s_baseline_seed0 |
| confirm_yolo26s_baseline | fp32 (fp32) | 1280 | 34.6 | 34.8 | 35.6 | 28.9 | trained run confirm_yolo26s_baseline_seed0 |
| confirm_yolo26s_sliced | fp16 (fp16) | 1280 | 60.9 | 61.4 | 66.2 | 16.4 | trained run confirm_yolo26s_baseline_seed0 |
| confirm_yolo26s_sliced | fp32 (fp32) | 1280 | 126.7 | 129.3 | 134.9 | 7.9 | trained run confirm_yolo26s_baseline_seed0 |
| rtdetr_l_architecture | fp16 (fp16) | 960 | 57.2 | 56.9 | 58.4 | 17.5 | latency only: published weights, not trained on this dataset |
| rtdetr_l_architecture | fp32 (fp32) | 960 | 131.1 | 131.0 | 132.9 | 7.6 | latency only: published weights, not trained on this dataset |

Source: benchmark.json (same folder)
