## Diagnostics: abl_a0_yolo11n_baseline

### Box size distribution (train split, original pixels)

| class | instances | small (<32²) | medium | large (≥96²) | median √area px |
|---|---|---|---|---|---|
| pedestrian | 11500 | 9631 | 1823 | 46 | 17.5 |
| people | 4060 | 3585 | 460 | 15 | 16.0 |
| bicycle | 1567 | 1130 | 413 | 24 | 23.7 |
| car | 23155 | 10869 | 10359 | 1927 | 33.9 |
| van | 3982 | 1712 | 1871 | 399 | 36.7 |
| truck | 2019 | 583 | 1100 | 336 | 46.9 |
| tricycle | 621 | 268 | 331 | 22 | 36.0 |
| awning-tricycle | 414 | 183 | 207 | 24 | 34.7 |
| bus | 956 | 256 | 543 | 157 | 49.5 |
| motor | 4450 | 3308 | 1085 | 57 | 22.7 |

### AP50-95 by object size (test set, %, mean ± std over seeds; n = GT count)

| class | small | medium | large |
|---|---|---|---|
| pedestrian | 13.4 ± 0.4 (n=7746) | 39.1 ± 1.2 (n=1075) | 59.9 ± 3.4 (n=23) |
| people | 7.7 ± 0.2 (n=4631) | 17.3 ± 0.3 (n=489) | 25.1 ± 7.4 (n=5) |
| bicycle | 1.8 ± 0.2 (n=1053) | 8.6 ± 0.9 (n=231) | 6.6 ± 5.1 (n=3) |
| car | 30.9 ± 0.1 (n=6910) | 66.1 ± 0.1 (n=6375) | 81.7 ± 0.6 (n=779) |
| van | 3.8 ± 0.5 (n=937) | 31.3 ± 1.8 (n=923) | 39.9 ± 1.3 (n=115) |
| truck | 4.4 ± 0.5 (n=289) | 16.7 ± 1.0 (n=374) | 41.2 ± 1.1 (n=87) |
| tricycle | 5.3 ± 0.4 (n=621) | 12.0 ± 2.0 (n=412) | 23.5 ± 10.5 (n=12) |
| awning-tricycle | 2.3 ± 0.5 (n=305) | 6.8 ± 1.6 (n=222) | 39.0 ± 3.3 (n=5) |
| bus | 4.1 ± 1.0 (n=116) | 34.0 ± 1.9 (n=103) | 65.8 ± 2.1 (n=32) |
| motor | 12.4 ± 0.5 (n=3978) | 23.5 ± 0.6 (n=901) | 14.9 ± 1.5 (n=7) |

### Error breakdown (TIDE-style, test set; counts at conf ≥ 0.25)

| error | ΔAP50 if fixed (pp) | count |
|---|---|---|
| classification | 24.8 ± 0.8 | 3302 ± 121 |
| localization | 5.4 ± 0.0 | 1923 ± 132 |
| both | 0.9 ± 0.0 | 762 ± 42 |
| duplicate | 0.1 ± 0.0 | 147 ± 32 |
| background | 2.4 ± 0.0 | 2230 ± 99 |
| missed | 5.2 ± 0.2 | 5040 ± 151 |

Classification confusions per seed (GT → predicted): {"van->car": 751, "awning-tricycle->tricycle": 46, "van->truck": 43, "motor->people": 34, "bicycle->motor": 136, "car->van": 389, "people->motor": 107, "people->pedestrian": 309, "motor->awning-tricycle": 6, "motor->tricycle": 46, "people->awning-tricycle": 3, "people->tricycle": 5, "pedestrian->people": 301, "pedestrian->motor": 71, "awning-tricycle->car": 97, "pedestrian->bicycle": 37, "awning-tricycle->motor": 14, "motor->bicycle": 114, "tricycle->motor": 98, "motor->pedestrian": 86, "bicycle->pedestrian": 29, "car->motor": 14, "tricycle->pedestrian": 6, "tricycle->awning-tricycle": 47, "car->truck": 27, "truck->car": 132, "tricycle->bicycle": 6, "truck->van": 83, "people->bicycle": 9, "bicycle->people": 5, "pedestrian->tricycle": 2, "car->bus": 2, "truck->bus": 16, "tricycle->car": 92, "car->pedestrian": 12, "awning-tricycle->van": 18, "bus->truck": 30, "motor->car": 13, "tricycle->van": 8, "car->awning-tricycle": 14, "tricycle->truck": 6, "awning-tricycle->truck": 7, "bus->awning-tricycle": 1, "bus->tricycle": 1, "van->awning-tricycle": 6, "tricycle->people": 4, "truck->awning-tricycle": 10, "car->tricycle": 12, "pedestrian->car": 11, "pedestrian->van": 2, "bicycle->car": 3, "bus->van": 24, "bus->car": 15, "truck->tricycle": 6, "van->tricycle": 1, "car->people": 2, "bicycle->tricycle": 2, "awning-tricycle->bicycle": 1, "van->bus": 2, "awning-tricycle->people": 2}; {"van->truck": 54, "van->car": 786, "car->van": 262, "car->awning-tricycle": 17, "people->motor": 115, "people->pedestrian": 296, "tricycle->car": 63, "motor->awning-tricycle": 4, "pedestrian->bicycle": 27, "people->tricycle": 2, "bicycle->motor": 129, "motor->pedestrian": 64, "tricycle->motor": 120, "pedestrian->people": 265, "car->truck": 41, "awning-tricycle->motor": 25, "bicycle->pedestrian": 17, "motor->bicycle": 126, "motor->car": 10, "pedestrian->motor": 68, "car->motor": 13, "tricycle->truck": 13, "awning-tricycle->van": 12, "awning-tricycle->truck": 5, "truck->car": 128, "truck->van": 51, "motor->people": 18, "bicycle->people": 2, "pedestrian->tricycle": 3, "car->bus": 5, "truck->bus": 16, "people->bicycle": 9, "awning-tricycle->car": 74, "awning-tricycle->tricycle": 64, "pedestrian->car": 12, "tricycle->awning-tricycle": 41, "tricycle->bicycle": 3, "car->pedestrian": 10, "bus->truck": 31, "motor->tricycle": 34, "truck->tricycle": 11, "truck->awning-tricycle": 15, "tricycle->van": 4, "bus->car": 25, "bus->tricycle": 1, "van->awning-tricycle": 11, "car->tricycle": 32, "bicycle->car": 3, "bus->van": 13, "van->bus": 1, "truck->motor": 1, "van->tricycle": 3, "car->people": 1, "tricycle->pedestrian": 5, "bicycle->tricycle": 2}; {"van->truck": 37, "van->car": 721, "car->tricycle": 115, "awning-tricycle->tricycle": 96, "people->pedestrian": 422, "motor->pedestrian": 133, "awning-tricycle->motor": 18, "car->van": 271, "car->awning-tricycle": 24, "people->motor": 72, "motor->tricycle": 95, "motor->awning-tricycle": 1, "tricycle->awning-tricycle": 45, "motor->people": 39, "pedestrian->people": 319, "awning-tricycle->car": 62, "awning-tricycle->van": 14, "motor->bicycle": 63, "tricycle->motor": 95, "car->people": 3, "bicycle->motor": 109, "car->motor": 8, "tricycle->van": 4, "bicycle->pedestrian": 39, "awning-tricycle->pedestrian": 1, "awning-tricycle->truck": 5, "truck->car": 119, "pedestrian->motor": 48, "truck->van": 56, "people->bicycle": 9, "bicycle->people": 6, "truck->bus": 12, "pedestrian->bicycle": 17, "car->truck": 39, "pedestrian->car": 11, "people->tricycle": 6, "car->pedestrian": 11, "awning-tricycle->bicycle": 1, "bus->truck": 30, "motor->car": 9, "tricycle->car": 46, "tricycle->truck": 6, "truck->tricycle": 22, "bus->tricycle": 1, "van->awning-tricycle": 9, "van->tricycle": 16, "tricycle->people": 4, "truck->awning-tricycle": 19, "car->bus": 1, "bicycle->car": 3, "bus->van": 16, "bus->car": 15, "tricycle->bicycle": 5, "bicycle->tricycle": 7, "tricycle->pedestrian": 10, "van->bus": 1, "pedestrian->van": 1, "pedestrian->tricycle": 1}

Sources: /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_predictions.csv, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_predictions.csv, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_predictions.csv

## Diagnostics: abl_a4_yolo11n_1280

### Box size distribution (train split, original pixels)

| class | instances | small (<32²) | medium | large (≥96²) | median √area px |
|---|---|---|---|---|---|
| pedestrian | 11500 | 9631 | 1823 | 46 | 17.5 |
| people | 4060 | 3585 | 460 | 15 | 16.0 |
| bicycle | 1567 | 1130 | 413 | 24 | 23.7 |
| car | 23155 | 10869 | 10359 | 1927 | 33.9 |
| van | 3982 | 1712 | 1871 | 399 | 36.7 |
| truck | 2019 | 583 | 1100 | 336 | 46.9 |
| tricycle | 621 | 268 | 331 | 22 | 36.0 |
| awning-tricycle | 414 | 183 | 207 | 24 | 34.7 |
| bus | 956 | 256 | 543 | 157 | 49.5 |
| motor | 4450 | 3308 | 1085 | 57 | 22.7 |

### AP50-95 by object size (test set, %, mean ± std over seeds; n = GT count)

| class | small | medium | large |
|---|---|---|---|
| pedestrian | 19.0 ± 0.2 (n=7746) | 44.3 ± 0.8 (n=1075) | 59.0 ± 7.2 (n=23) |
| people | 11.6 ± 0.3 (n=4631) | 21.8 ± 1.0 (n=489) | 34.2 ± 16.2 (n=5) |
| bicycle | 3.9 ± 0.3 (n=1053) | 18.1 ± 1.1 (n=231) | 8.2 ± 10.3 (n=3) |
| car | 37.2 ± 0.2 (n=6910) | 69.6 ± 0.2 (n=6375) | 82.1 ± 0.8 (n=779) |
| van | 8.3 ± 0.1 (n=937) | 36.9 ± 1.2 (n=923) | 42.3 ± 2.3 (n=115) |
| truck | 7.6 ± 0.4 (n=289) | 21.9 ± 2.8 (n=374) | 41.6 ± 2.2 (n=87) |
| tricycle | 7.4 ± 0.2 (n=621) | 15.3 ± 0.3 (n=412) | 35.4 ± 2.8 (n=12) |
| awning-tricycle | 5.0 ± 0.5 (n=305) | 8.0 ± 1.2 (n=222) | 21.6 ± 10.0 (n=5) |
| bus | 9.4 ± 0.3 (n=116) | 42.0 ± 3.2 (n=103) | 70.8 ± 4.6 (n=32) |
| motor | 16.7 ± 0.4 (n=3978) | 29.6 ± 0.4 (n=901) | 7.8 ± 1.4 (n=7) |

### Error breakdown (TIDE-style, test set; counts at conf ≥ 0.25)

| error | ΔAP50 if fixed (pp) | count |
|---|---|---|
| classification | 23.8 ± 0.9 | 3734 ± 165 |
| localization | 4.7 ± 0.1 | 1942 ± 35 |
| both | 1.0 ± 0.0 | 825 ± 37 |
| duplicate | 0.1 ± 0.0 | 156 ± 12 |
| background | 2.9 ± 0.0 | 2717 ± 138 |
| missed | 4.8 ± 0.0 | 3642 ± 29 |

Classification confusions per seed (GT → predicted): {"van->truck": 55, "motor->tricycle": 58, "awning-tricycle->tricycle": 62, "bicycle->motor": 135, "car->van": 427, "people->motor": 90, "tricycle->car": 56, "pedestrian->people": 404, "people->pedestrian": 428, "motor->awning-tricycle": 4, "people->bicycle": 9, "motor->pedestrian": 77, "car->motor": 11, "car->awning-tricycle": 31, "tricycle->awning-tricycle": 71, "motor->bicycle": 191, "motor->people": 41, "car->tricycle": 26, "van->car": 720, "awning-tricycle->van": 21, "pedestrian->bicycle": 32, "awning-tricycle->motor": 20, "tricycle->motor": 119, "tricycle->people": 8, "people->tricycle": 2, "awning-tricycle->car": 69, "tricycle->truck": 9, "truck->car": 112, "bicycle->pedestrian": 14, "truck->van": 72, "pedestrian->motor": 69, "bicycle->people": 3, "motor->car": 10, "truck->bus": 20, "van->bicycle": 1, "car->truck": 50, "tricycle->bicycle": 8, "car->pedestrian": 9, "car->bus": 4, "bus->truck": 31, "truck->awning-tricycle": 20, "tricycle->van": 5, "truck->tricycle": 8, "bus->awning-tricycle": 1, "van->motor": 1, "bicycle->tricycle": 3, "pedestrian->car": 11, "pedestrian->van": 2, "bus->van": 14, "awning-tricycle->truck": 8, "bus->car": 13, "van->awning-tricycle": 8, "van->bus": 4, "van->tricycle": 3, "car->people": 3, "tricycle->pedestrian": 6, "bicycle->car": 1}; {"van->truck": 78, "motor->tricycle": 45, "car->van": 451, "bicycle->motor": 143, "awning-tricycle->motor": 20, "motor->people": 66, "people->motor": 106, "people->pedestrian": 453, "van->car": 728, "car->tricycle": 51, "tricycle->awning-tricycle": 69, "motor->bicycle": 197, "pedestrian->people": 392, "motor->pedestrian": 92, "car->truck": 57, "pedestrian->motor": 64, "awning-tricycle->van": 21, "pedestrian->bicycle": 35, "tricycle->motor": 116, "car->motor": 9, "tricycle->people": 4, "awning-tricycle->car": 72, "truck->car": 118, "tricycle->car": 65, "truck->van": 87, "people->tricycle": 4, "bicycle->people": 2, "pedestrian->tricycle": 1, "car->bus": 3, "truck->bus": 23, "bicycle->pedestrian": 22, "tricycle->pedestrian": 8, "tricycle->bicycle": 5, "car->pedestrian": 7, "awning-tricycle->truck": 6, "awning-tricycle->tricycle": 75, "bus->truck": 37, "bus->car": 12, "truck->awning-tricycle": 23, "bus->van": 19, "van->bus": 9, "tricycle->van": 5, "car->awning-tricycle": 31, "tricycle->truck": 9, "truck->tricycle": 13, "bus->tricycle": 1, "motor->car": 7, "van->tricycle": 7, "van->awning-tricycle": 13, "people->bicycle": 12, "pedestrian->car": 12, "awning-tricycle->bicycle": 1, "car->people": 2, "pedestrian->bus": 1, "bicycle->car": 2, "awning-tricycle->people": 1, "bicycle->tricycle": 2, "truck->motor": 1, "van->pedestrian": 1}; {"van->truck": 53, "van->car": 737, "bicycle->motor": 155, "awning-tricycle->tricycle": 57, "awning-tricycle->motor": 27, "car->van": 353, "people->motor": 99, "pedestrian->people": 390, "people->pedestrian": 451, "tricycle->car": 68, "motor->tricycle": 40, "bicycle->pedestrian": 16, "motor->awning-tricycle": 2, "motor->bicycle": 150, "motor->pedestrian": 70, "pedestrian->motor": 72, "awning-tricycle->van": 19, "tricycle->motor": 134, "motor->people": 55, "car->motor": 8, "tricycle->awning-tricycle": 58, "tricycle->people": 5, "pedestrian->bicycle": 27, "awning-tricycle->car": 72, "tricycle->truck": 9, "truck->car": 115, "truck->van": 76, "motor->car": 12, "truck->bus": 15, "car->truck": 34, "tricycle->bicycle": 7, "van->bus": 5, "car->pedestrian": 10, "awning-tricycle->truck": 3, "car->bus": 4, "bus->truck": 33, "pedestrian->tricycle": 1, "bus->car": 21, "truck->tricycle": 9, "car->tricycle": 25, "people->tricycle": 3, "car->awning-tricycle": 13, "van->tricycle": 5, "van->awning-tricycle": 4, "pedestrian->car": 11, "truck->awning-tricycle": 22, "people->bicycle": 7, "tricycle->van": 2, "bus->van": 15, "bicycle->people": 2, "car->people": 1, "tricycle->pedestrian": 7, "pedestrian->van": 1, "pedestrian->bus": 1, "bicycle->car": 1, "awning-tricycle->people": 1, "bicycle->tricycle": 2}

Sources: /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed0/test_predictions.csv, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed1/test_predictions.csv, /kaggle/working/ltod_outputs/runs/abl_a4_yolo11n_1280_seed2/test_predictions.csv

## Diagnostics: abl_a5_yolo11n_sliced

### Box size distribution (train split, original pixels)

| class | instances | small (<32²) | medium | large (≥96²) | median √area px |
|---|---|---|---|---|---|
| pedestrian | 11500 | 9631 | 1823 | 46 | 17.5 |
| people | 4060 | 3585 | 460 | 15 | 16.0 |
| bicycle | 1567 | 1130 | 413 | 24 | 23.7 |
| car | 23155 | 10869 | 10359 | 1927 | 33.9 |
| van | 3982 | 1712 | 1871 | 399 | 36.7 |
| truck | 2019 | 583 | 1100 | 336 | 46.9 |
| tricycle | 621 | 268 | 331 | 22 | 36.0 |
| awning-tricycle | 414 | 183 | 207 | 24 | 34.7 |
| bus | 956 | 256 | 543 | 157 | 49.5 |
| motor | 4450 | 3308 | 1085 | 57 | 22.7 |

### AP50-95 by object size (test set, %, mean ± std over seeds; n = GT count)

| class | small | medium | large |
|---|---|---|---|
| pedestrian | 17.5 ± 0.5 (n=7746) | 41.4 ± 1.1 (n=1075) | 56.3 ± 5.7 (n=23) |
| people | 9.7 ± 0.5 (n=4631) | 18.8 ± 0.4 (n=489) | 24.0 ± 1.9 (n=5) |
| bicycle | 3.3 ± 0.5 (n=1053) | 13.4 ± 0.6 (n=231) | 5.2 ± 2.9 (n=3) |
| car | 36.0 ± 0.2 (n=6910) | 68.8 ± 0.2 (n=6375) | 82.0 ± 0.5 (n=779) |
| van | 7.6 ± 0.8 (n=937) | 38.0 ± 1.7 (n=923) | 40.6 ± 3.7 (n=115) |
| truck | 6.2 ± 0.5 (n=289) | 19.2 ± 0.5 (n=374) | 37.9 ± 1.9 (n=87) |
| tricycle | 5.2 ± 0.2 (n=621) | 13.3 ± 1.3 (n=412) | 24.3 ± 8.8 (n=12) |
| awning-tricycle | 3.4 ± 0.3 (n=305) | 6.9 ± 1.9 (n=222) | 33.3 ± 12.1 (n=5) |
| bus | 8.9 ± 2.2 (n=116) | 40.7 ± 1.3 (n=103) | 65.2 ± 1.4 (n=32) |
| motor | 14.6 ± 0.3 (n=3978) | 25.4 ± 1.1 (n=901) | 14.8 ± 2.0 (n=7) |

### Error breakdown (TIDE-style, test set; counts at conf ≥ 0.25)

| error | ΔAP50 if fixed (pp) | count |
|---|---|---|
| classification | 22.7 ± 0.6 | 5397 ± 157 |
| localization | 4.6 ± 0.1 | 3093 ± 204 |
| both | 1.0 ± 0.0 | 1367 ± 50 |
| duplicate | 0.2 ± 0.0 | 647 ± 73 |
| background | 2.8 ± 0.1 | 4336 ± 125 |
| missed | 4.4 ± 0.1 | 3704 ± 168 |

Classification confusions per seed (GT → predicted): {"van->truck": 90, "truck->van": 136, "car->van": 810, "van->car": 893, "bicycle->motor": 211, "awning-tricycle->tricycle": 72, "motor->people": 79, "motor->tricycle": 105, "motor->bicycle": 283, "awning-tricycle->van": 31, "people->pedestrian": 471, "people->motor": 179, "people->bicycle": 30, "motor->car": 20, "tricycle->bicycle": 14, "pedestrian->people": 552, "car->truck": 68, "awning-tricycle->car": 113, "motor->awning-tricycle": 9, "motor->pedestrian": 130, "car->motor": 20, "people->awning-tricycle": 3, "tricycle->car": 112, "pedestrian->motor": 179, "car->tricycle": 35, "awning-tricycle->truck": 14, "tricycle->awning-tricycle": 85, "awning-tricycle->motor": 24, "pedestrian->bicycle": 85, "bicycle->pedestrian": 39, "tricycle->motor": 129, "tricycle->pedestrian": 7, "tricycle->truck": 9, "truck->car": 151, "pedestrian->tricycle": 9, "people->tricycle": 8, "bicycle->people": 12, "car->bus": 4, "truck->bus": 20, "pedestrian->car": 15, "car->pedestrian": 14, "bus->truck": 53, "tricycle->van": 10, "car->awning-tricycle": 37, "bus->awning-tricycle": 1, "bus->tricycle": 1, "van->awning-tricycle": 16, "tricycle->people": 8, "truck->awning-tricycle": 25, "pedestrian->van": 2, "van->tricycle": 5, "truck->tricycle": 10, "bus->van": 42, "bicycle->car": 3, "bus->car": 26, "bicycle->tricycle": 4, "van->bus": 5, "motor->van": 1, "car->people": 3, "awning-tricycle->bicycle": 1, "awning-tricycle->people": 2, "tricycle->bus": 1}; {"van->truck": 128, "car->van": 536, "truck->van": 80, "motor->bicycle": 310, "bicycle->motor": 205, "motor->tricycle": 75, "awning-tricycle->tricycle": 96, "people->pedestrian": 465, "motor->people": 51, "van->car": 946, "awning-tricycle->motor": 32, "awning-tricycle->bicycle": 1, "pedestrian->motor": 178, "people->motor": 211, "car->awning-tricycle": 46, "car->bus": 8, "car->truck": 131, "tricycle->bicycle": 9, "tricycle->car": 78, "motor->car": 16, "pedestrian->bicycle": 79, "motor->awning-tricycle": 6, "pedestrian->people": 491, "motor->pedestrian": 96, "people->bicycle": 29, "people->tricycle": 4, "awning-tricycle->truck": 14, "tricycle->awning-tricycle": 68, "tricycle->motor": 163, "awning-tricycle->car": 83, "awning-tricycle->van": 27, "bicycle->pedestrian": 30, "car->motor": 16, "tricycle->truck": 20, "truck->car": 155, "bicycle->people": 5, "pedestrian->tricycle": 4, "truck->bus": 28, "pedestrian->car": 13, "car->pedestrian": 10, "car->tricycle": 74, "bus->truck": 44, "truck->tricycle": 18, "truck->awning-tricycle": 24, "tricycle->van": 10, "bus->car": 34, "bus->tricycle": 1, "van->awning-tricycle": 20, "van->tricycle": 10, "bicycle->car": 3, "bus->van": 19, "van->bus": 6, "truck->motor": 1, "motor->van": 2, "car->people": 1, "tricycle->pedestrian": 6, "pedestrian->truck": 1, "bicycle->tricycle": 4, "tricycle->people": 1}; {"van->truck": 90, "truck->van": 81, "awning-tricycle->tricycle": 131, "van->car": 885, "bicycle->motor": 178, "motor->tricycle": 200, "people->motor": 129, "car->tricycle": 254, "car->van": 494, "car->awning-tricycle": 61, "motor->bicycle": 185, "people->pedestrian": 626, "motor->people": 81, "motor->pedestrian": 183, "awning-tricycle->motor": 26, "tricycle->bicycle": 10, "pedestrian->people": 573, "car->truck": 106, "tricycle->awning-tricycle": 78, "motor->awning-tricycle": 1, "pedestrian->bicycle": 55, "awning-tricycle->van": 20, "pedestrian->motor": 114, "awning-tricycle->car": 71, "car->bus": 8, "bicycle->pedestrian": 53, "tricycle->motor": 133, "car->people": 3, "car->motor": 15, "people->tricycle": 14, "tricycle->van": 6, "awning-tricycle->pedestrian": 2, "awning-tricycle->truck": 11, "truck->car": 134, "people->bicycle": 22, "pedestrian->awning-tricycle": 1, "people->awning-tricycle": 2, "pedestrian->tricycle": 6, "bicycle->people": 10, "truck->bus": 18, "pedestrian->car": 14, "car->pedestrian": 12, "motor->car": 12, "awning-tricycle->bicycle": 1, "bus->truck": 42, "tricycle->car": 63, "tricycle->truck": 7, "truck->tricycle": 32, "bus->tricycle": 1, "van->awning-tricycle": 31, "van->tricycle": 30, "tricycle->people": 5, "truck->awning-tricycle": 37, "tricycle->pedestrian": 12, "bus->van": 25, "bicycle->car": 3, "bus->car": 23, "bicycle->tricycle": 15, "van->bus": 6, "bus->awning-tricycle": 1, "pedestrian->van": 1, "tricycle->bus": 1}

Sources: /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed0/test_predictions_abl_a5_yolo11n_sliced.csv, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed1/test_predictions_abl_a5_yolo11n_sliced.csv, /kaggle/working/ltod_outputs/runs/abl_a0_yolo11n_baseline_seed2/test_predictions_abl_a5_yolo11n_sliced.csv
