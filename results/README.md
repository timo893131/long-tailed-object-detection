# results/

Colab 每個階段回傳的 `s*_results.zip` 解壓在這裡（例如 `results/s1/`），裡面只有數字、清單和統計圖：
沒有模型權重，也沒有資料集影像（`run_plan.py` 的 package 步驟用白名單打包）。

README 的結果表一律用這裡的檔案重新產生，並自動標上來源路徑：

```bash
python -m src.analysis.readme_tables --results results
```

`tests/analysis/test_readme_tables.py` 會檢查 README 和這裡的結果檔是否一致。
