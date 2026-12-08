## Diagnostics: confirm_yolo26s_baseline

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
| pedestrian | 26.0 ± 0.0 (n=7746) | 50.2 ± 0.1 (n=1075) | 69.7 ± 0.3 (n=23) |
| people | 14.6 ± 0.5 (n=4631) | 28.7 ± 0.1 (n=489) | 48.1 ± 2.9 (n=5) |
| bicycle | 6.8 ± 0.7 (n=1053) | 25.5 ± 0.9 (n=231) | 28.3 ± 2.4 (n=3) |
| car | 42.6 ± 0.4 (n=6910) | 72.0 ± 0.2 (n=6375) | 82.9 ± 0.1 (n=779) |
| van | 12.6 ± 0.4 (n=937) | 42.1 ± 0.4 (n=923) | 46.2 ± 4.4 (n=115) |
| truck | 11.3 ± 1.2 (n=289) | 25.4 ± 0.8 (n=374) | 53.9 ± 2.4 (n=87) |
| tricycle | 12.4 ± 1.2 (n=621) | 21.3 ± 1.0 (n=412) | 29.4 ± 2.7 (n=12) |
| awning-tricycle | 5.7 ± 2.2 (n=305) | 9.8 ± 2.1 (n=222) | 10.4 ± 7.2 (n=5) |
| bus | 17.7 ± 1.7 (n=116) | 47.4 ± 1.4 (n=103) | 76.7 ± 0.9 (n=32) |
| motor | 20.7 ± 0.5 (n=3978) | 33.9 ± 0.8 (n=901) | 28.0 ± 18.1 (n=7) |

### Error breakdown (TIDE-style, test set; counts at conf ≥ 0.25)

| error | ΔAP50 if fixed (pp) | count |
|---|---|---|
| classification | 23.8 ± 0.7 | 3746 ± 96 |
| localization | 4.4 ± 0.1 | 1640 ± 13 |
| both | 0.9 ± 0.0 | 736 ± 42 |
| duplicate | 0.0 ± 0.0 | 76 ± 3 |
| background | 3.1 ± 0.1 | 3000 ± 220 |
| missed | 4.5 ± 0.1 | 3076 ± 21 |

Classification confusions per seed (GT → predicted): {"van->truck": 76, "awning-tricycle->motor": 20, "motor->tricycle": 64, "car->van": 433, "van->car": 632, "bicycle->motor": 173, "awning-tricycle->tricycle": 87, "people->pedestrian": 535, "motor->people": 44, "people->motor": 88, "pedestrian->people": 396, "tricycle->bicycle": 10, "motor->pedestrian": 91, "car->motor": 11, "tricycle->awning-tricycle": 71, "awning-tricycle->car": 55, "pedestrian->bicycle": 26, "pedestrian->motor": 67, "motor->bicycle": 188, "tricycle->motor": 109, "bicycle->people": 6, "tricycle->car": 59, "tricycle->pedestrian": 8, "bicycle->pedestrian": 26, "tricycle->truck": 9, "truck->car": 88, "truck->van": 67, "people->bicycle": 15, "car->bus": 4, "car->truck": 71, "pedestrian->tricycle": 1, "tricycle->people": 7, "motor->car": 7, "car->pedestrian": 10, "awning-tricycle->van": 23, "bus->truck": 48, "motor->awning-tricycle": 4, "bus->car": 7, "bus->van": 22, "truck->awning-tricycle": 14, "truck->tricycle": 17, "car->awning-tricycle": 14, "bus->tricycle": 1, "bus->awning-tricycle": 1, "van->awning-tricycle": 13, "car->tricycle": 32, "van->motor": 1, "people->tricycle": 2, "tricycle->van": 6, "van->tricycle": 9, "pedestrian->car": 10, "awning-tricycle->truck": 9, "truck->bus": 8, "car->bicycle": 3, "motor->van": 1, "car->people": 3, "van->bus": 3, "pedestrian->van": 1, "bicycle->car": 1, "awning-tricycle->people": 1, "bicycle->tricycle": 6}; {"van->truck": 80, "awning-tricycle->motor": 26, "car->van": 356, "pedestrian->people": 388, "awning-tricycle->tricycle": 113, "bicycle->motor": 191, "motor->tricycle": 47, "car->truck": 87, "motor->awning-tricycle": 4, "people->pedestrian": 582, "people->motor": 96, "car->tricycle": 42, "tricycle->bicycle": 11, "tricycle->awning-tricycle": 54, "motor->bicycle": 139, "van->car": 635, "pedestrian->motor": 68, "awning-tricycle->van": 22, "tricycle->motor": 111, "car->motor": 11, "motor->pedestrian": 73, "tricycle->truck": 13, "tricycle->pedestrian": 10, "motor->people": 37, "awning-tricycle->car": 55, "pedestrian->bicycle": 13, "truck->car": 81, "truck->van": 47, "people->bicycle": 9, "bicycle->people": 3, "bicycle->pedestrian": 19, "tricycle->car": 53, "motor->car": 9, "car->pedestrian": 9, "car->bus": 3, "bus->truck": 40, "truck->tricycle": 22, "bus->van": 13, "bus->car": 5, "awning-tricycle->truck": 12, "car->awning-tricycle": 11, "bus->tricycle": 1, "people->tricycle": 3, "van->awning-tricycle": 9, "van->tricycle": 10, "truck->bus": 7, "truck->motor": 1, "tricycle->van": 6, "truck->awning-tricycle": 10, "bicycle->awning-tricycle": 1, "pedestrian->car": 11, "bicycle->tricycle": 5, "car->people": 3, "people->car": 2, "pedestrian->van": 2, "van->bus": 2, "bicycle->car": 2, "awning-tricycle->people": 1, "car->bicycle": 2}

Sources: /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed0/test_predictions.csv, /kaggle/working/ltod_outputs/runs/confirm_yolo26s_baseline_seed1/test_predictions.csv
