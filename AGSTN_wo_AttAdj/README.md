# AGSTN without Attention adjustment

此消融版本移除 Attention layer，將 CNN-based 與 LSTM-based 分支的輸出相加取平均，直接作為最終預測：

```text
A, P → MultiGraphGCN → Temporal Conv1d → Global Average Pool → c_hat
X    → LSTM → Linear                                      → r_hat
ŷ = (c_hat + r_hat) / 2
```

`AttentionAdjust` 模組及其參數已移除。CNN 與 LSTM 保留原有計算，輸入介面維持 `model(X, A, P)`，輸出形狀為 `(B, N, 1)`。`--lstm-hidden-dim` 仍可設定 LSTM hidden size。

資料前處理、原始量綱、時間切分、最佳 validation checkpoint 選擇，以及回歸／排序指標皆沿用完整版本。此套件的訓練與評估入口使用本資料夾內的模型。

從專案根目錄執行訓練：

```powershell
python AGSTN_wo_AttAdj/train.py --measurement pm25 --delta 1
python AGSTN_wo_AttAdj/train.py --measurement so2 --delta 5
```

預設使用三個因果 IMF；`--no-imf` 可額外停用 IMF。與完整模型比較時，請使用相同的資料、IMF 設定、時間切分、seed 與訓練參數。

快速檢查一個 epoch：

```powershell
python AGSTN_wo_AttAdj/train.py --epochs 1 --device cpu --debug
```

結果預設寫入 `AGSTN_wo_AttAdj/outputs/training/<實驗資料夾>/`，包含 `best.pt`、設定、訓練曲線、指標與測試集預測。設定、指標與曲線皆標示 `AGSTN_wo_AttAdj`。

重新評估既有的無 Attention checkpoint，或重畫曲線：

```powershell
python AGSTN_wo_AttAdj/evaluate.py --run-dir "AGSTN_wo_AttAdj/outputs/training/實驗資料夾"
python -m AGSTN_wo_AttAdj.plotting --run-dir "AGSTN_wo_AttAdj/outputs/training/實驗資料夾"
```

也支援 `python -m AGSTN_wo_AttAdj.train` 與 `python -m AGSTN_wo_AttAdj.evaluate`。完整模型的 checkpoint 含 Attention 參數，請使用本版本重新訓練後再評估。

執行平均融合數值、雙分支梯度、形狀與訓練／評估驗證：

```powershell
python -m unittest discover -s AGSTN_wo_AttAdj/tests -v
```
