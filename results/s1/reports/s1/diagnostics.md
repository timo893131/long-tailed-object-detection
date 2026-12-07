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
