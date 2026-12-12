# AGSTN without LSTM

此消融版本移除完整 AGSTN 的 LSTM 分支，直接以 CNN-based 分支的輸出經 Attention adjustment 得到預測：

```text
A, P → MultiGraphGCN → Temporal Conv1d → Global Average Pool → c_hat
X    → Linear(tau, 1, bias=False) → sigmoid                → gate
ŷ = gate × c_hat
```

CNN 輸出不再做雙分支平均，也不除以 2。`X` 仍供 Attention 計算門控。輸入介面維持 `model(X, A, P)`，輸出為 `(B, N, 1)`。

GCN、CNN、Attention 的計算、資料前處理、原始量綱、時間切分、最佳 validation checkpoint 選擇，以及回歸／排序指標皆沿用完整版本。此套件的訓練與評估入口使用本資料夾內的模型。模型與 CLI 已移除 `lstm_hidden_dim`／`--lstm-hidden-dim`。

從專案根目錄執行訓練：

```powershell
python AGSTN_wo_LSTM/train.py --measurement pm25 --delta 1
python AGSTN_wo_LSTM/train.py --measurement so2 --delta 5
```

預設使用三個因果 IMF；`--no-imf` 可額外停用 IMF。與完整模型比較時，請使用相同的資料、IMF 設定、時間切分、seed 與訓練參數。

快速檢查一個 epoch：

```powershell
python AGSTN_wo_LSTM/train.py --epochs 1 --device cpu --debug
```

結果預設寫入 `AGSTN_wo_LSTM/outputs/training/<實驗資料夾>/`，包含 `best.pt`、設定、訓練曲線、指標與測試集預測。設定、指標與曲線皆標示 `AGSTN_wo_LSTM`。

重新評估既有的無 LSTM checkpoint，或重畫曲線：

```powershell
python AGSTN_wo_LSTM/evaluate.py --run-dir "AGSTN_wo_LSTM/outputs/training/實驗資料夾"
python -m AGSTN_wo_LSTM.plotting --run-dir "AGSTN_wo_LSTM/outputs/training/實驗資料夾"
```

也支援 `python -m AGSTN_wo_LSTM.train` 與 `python -m AGSTN_wo_LSTM.evaluate`。完整模型的 checkpoint 含 LSTM 參數，請使用本版本重新訓練後再評估。

執行數值、梯度、形狀與訓練／評估驗證：

```powershell
python -m unittest discover -s AGSTN_wo_LSTM/tests -v
```
