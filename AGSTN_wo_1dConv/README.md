# AGSTN without temporal Conv1d

此消融版本移除原 CNN-based 分支的 Conv1d，直接將 STC embedding 的每個 row 沿時間軸取平均，得到每站一個值，再與 LSTM 分支融合並做 Attention adjustment：

```text
A, P → MultiGraphGCN → H (B,N,tau) → row mean → c_hat (B,N,1)
X    → LSTM → Linear                        → r_hat (B,N,1)
X_ens = (c_hat + r_hat) / 2
ŷ = sigmoid(Linear(X)) × X_ens
```

核心運算為 `H.mean(dim=-1, keepdim=True)`，單筆樣本即為 `N × 1`，不同測站及 batch 各自取平均。沿用 `CNNBranch` 類別名稱與 `cnn_branch` 屬性作為原分支的介面，內部僅包含 GCN 與 row average。

LSTM、Attention、資料前處理、原始量綱、時間切分、最佳 validation checkpoint 選擇，以及回歸／排序指標皆沿用完整版本。此套件的訓練與評估入口使用本資料夾內的模型。

模型及 CLI 已移除 `cnn_kernel_size`／`--cnn-kernel-size`；`tau` 只需為正整數，使用的資料檔也必須對應相同的歷史長度。`--gcn-hidden-dim` 與 `--lstm-hidden-dim` 仍可設定兩分支的 hidden size。

從專案根目錄執行訓練：

```powershell
python AGSTN_wo_1dConv/train.py --measurement pm25 --delta 1
python AGSTN_wo_1dConv/train.py --measurement so2 --delta 5
```

預設使用三個因果 IMF；`--no-imf` 可額外停用 IMF。與完整模型比較時，請使用相同的資料、IMF 設定、時間切分、seed 與訓練參數。

快速檢查一個 epoch：

```powershell
python AGSTN_wo_1dConv/train.py --epochs 1 --device cpu --debug
```

結果預設寫入 `AGSTN_wo_1dConv/outputs/training/<實驗資料夾>/`，包含 `best.pt`、設定、訓練曲線、指標與測試集預測。設定、指標與曲線皆標示 `AGSTN_wo_1dConv`。

重新評估既有的無 Conv1d checkpoint，或重畫曲線：

```powershell
python AGSTN_wo_1dConv/evaluate.py --run-dir "AGSTN_wo_1dConv/outputs/training/實驗資料夾"
python -m AGSTN_wo_1dConv.plotting --run-dir "AGSTN_wo_1dConv/outputs/training/實驗資料夾"
```

也支援 `python -m AGSTN_wo_1dConv.train` 與 `python -m AGSTN_wo_1dConv.evaluate`。完整模型的 checkpoint 含卷積參數，請使用本版本重新訓練後再評估。

執行 row average 數值、融合與 Attention、梯度、形狀及訓練／評估驗證：

```powershell
python -m unittest discover -s AGSTN_wo_1dConv/tests -v
```
