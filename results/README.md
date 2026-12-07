# results/

每個階段（Kaggle kernel 或 Colab）輸出的 `s*_results.zip` 解壓在這裡（例如 `results/s1/`），裡面只有數字、清單和統計圖：
沒有模型權重，也沒有資料集影像（`run_plan.py` 的 package 步驟用白名單打包）。

README 的結果表一律用這裡的檔案重新產生，並自動標上來源路徑：

```bash
python -m src.analysis.readme_tables --results results
```

`tests/analysis/test_readme_tables.py` 會檢查 README 和這裡的結果檔是否一致。

`local/split_visdrone_report.json`：在本機用 `python -m src.data.split --config configs/data/split_visdrone.yaml`
產生的切分報告（只有設定、數量與類別統計，沒有影像或路徑），README「資料集」一節的類別數量來自這裡。
