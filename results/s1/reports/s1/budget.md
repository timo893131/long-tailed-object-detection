| config | runs | epochs | s/epoch (measured) | projected GPU h |
|---|---|---|---|---|
| abl_a0_yolo11n_baseline | 15 | 60 | 19.1 | 4.8 |
| abl_a4_yolo11n_1280 | 3 | 60 | 33.7 | 1.7 |
| confirm_yolo26s_baseline | 4 | 60 | 76.3 | 5.1 |

Projected total: 11.6 GPU h. Projection = pilot seconds/epoch x epochs x runs; excludes evaluation and Colab queueing.
Source: runs/*_pilot/results.csv
