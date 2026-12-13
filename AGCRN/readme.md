# AGCRN 空氣品質預測

使用 AGCRN 預測六個測站的 PM2.5 或 SO₂。`train.py` 與 `evaluate.py` 的操作方式參考
`AGSTN_custom`，使用相同的原始 X/Y 樣本與依標籤時間的切分；模型自行學習圖結構，無須 IMF 檔案。

## 訓練

在專案根目錄執行，每次選一個測項及預測提前量：

```powershell
python AGCRN/train.py --measurement pm25 --delta 1
python AGCRN/train.py --measurement pm25 --delta 5
python AGCRN/train.py --measurement so2 --delta 1
python AGCRN/train.py --measurement so2 --delta 5
```

亦可用 `python -m AGCRN.train`。預設 `--measurement pm25 --delta 1 --tau 6`，程式會讀取：

```text
DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_<measurement>_tau6_delta<delta>.npz
```

`delta=1`／`delta=5` 分別表示輸入結束後第 1／5 小時的**單點預測**。對視窗起點 `s`：

```python
X = values[:, s:s + tau]                  # (N,tau)
Y = values[:, s + tau + delta - 1, None]  # (N,1)
```

模型的輸出步數固定為 1，無須另設 `--horizon` 或 `--single`。不同測項、delta 各自訓練模型。
可用 `--samples-dir` 改資料目錄，或用 `--xy-path` 指定相同格式的 NPZ；測項、tau、delta 仍須與檔內資訊一致。

預設依 `target_indices` 排序，切成 70% train、10% validation、20% test，再只對 train shuffle。
四個正式資料檔與 `AGSTN_custom` 的樣本切分逐筆相同：

| delta | train | validation | test |
| --- | --- | --- | --- |
| 1 | 6127 | 875 | 1752 |
| 5 | 6125 | 875 | 1750 |

可用 `--train-ratio`、`--val-ratio` 調整比例；測試集使用剩餘樣本。

## 正規化與訓練參數

預設 `--normalizer std`，按測站計算訓練 X 歷史時間點的平均值與標準差。同一歷史時間點只計算一次，
validation、test 與標籤不參與擬合。X 轉為 `(B,tau,N,1)` 後送入 AGCRN；模型輸出會轉回原始濃度，
再與原始 Y 計算 loss 和指標。scaler 一併存入 `best.pt`，獨立評估直接還原，不重新擬合。

預設使用 MAE loss，Adam learning rate 0.003，batch size 64，最多 100 epochs；
每 5 epochs 將 learning rate 乘 0.7，validation MAE 連續 15 epochs 未改善便停止。
`--loss mse` 可改為 MSE loss 與 validation MSE 選模；`--min-delta` 控制最小改善幅度。
`--normalizer none` 可使用原始輸入量綱，例如搭配與 AGSTN_custom 相同的 MSE 設定：

```powershell
python AGCRN/train.py --measurement pm25 --delta 1 --normalizer none --loss mse --learning-rate 0.001
```

模型大小由 `--rnn-units 64 --num-layers 2 --embed-dim 10 --cheb-k 2` 控制。
`--device auto` 自動選 CUDA／CPU，亦可指定 `--device cpu`、`cuda` 或 `cuda:0`。

快速驗證一個 epoch，可另存至 smoke 目錄：

```powershell
python AGCRN/train.py --measurement pm25 --delta 5 --epochs 1 --debug --output-dir AGCRN/outputs/smoke
```

## 實驗輸出與獨立評估

每次訓練建立新的資料夾（時間採台灣 UTC+8），預設位於：

```text
AGCRN/outputs/training/<measurement>_delta<delta>_tau<tau>_<timestamp>/
    best.pt                   # 最佳 validation checkpoint、模型設定與 scaler
    config.json               # 解析後的參數、環境、資料路徑與 SHA-256
    split_indices.npz         # 原始樣本列號、時間軸與站序
    split_manifest.json       # 各 split 樣本數與標籤時間邊界
    history.csv               # 每個完成 epoch 的 loss、誤差與 learning rate
    training_curves.png       # 原始量綱的 train/validation MSE 與最佳 checkpoint
    metrics.json              # 最佳權重的 test 結果與逐站誤差
    test_predictions.npz      # (S,N,1) 預測／標籤、測站與時間 metadata
    test_predictions.csv
    test_ranking_metrics.csv
```

`best.pt` 只由 validation loss 決定，訓練結束後才用最佳權重做 test。
曲線標示實際保存的最佳 epoch；即使用 MAE 選模，曲線中的誤差仍統一顯示 MSE。
`metrics.json` 包含 MSE、MAE、RMSE、NDCG、NDCG@5 與 P@5，排序定義與 `AGSTN_custom` 相同，
按各目標時間比較測站，再對時間取平均。

獨立評估只需指定含 `best.pt` 及 `split_indices.npz` 的資料夾：

```powershell
python AGCRN/evaluate.py --run-dir "AGCRN/outputs/training/<實驗資料夾>"
python -m AGCRN.evaluate --run-dir "AGCRN/outputs/training/<實驗資料夾>" --device cpu --batch-size 128
```

測項、delta、tau、模型大小及 scaler 都從 checkpoint 還原，沿用原本 test split。
評估會核對 X/Y 與 split 檔的 SHA-256；搬移專案後可用 `--samples-dir` 或 `--xy-path` 指向內容相同的資料。
結果另存於該實驗的 `evaluations/test_<timestamp>_<device>/`，也可用 `--output-dir` 改輸出根目錄。

## 環境與測試

新入口使用 Python 3.10+、PyTorch、NumPy 與 Matplotlib。本機驗證環境為 Python 3.10、
PyTorch 2.2.2、NumPy 1.26.4、Matplotlib 3.8.3。

```powershell
python -m pip install -r AGCRN/requirements.txt
python -m unittest discover -s AGCRN/tests -v
```

測試涵蓋測項／delta 標籤、非等長軸順序、訓練集 scaler、常數測站、checkpoint 還原、
小 batch 誤差加權、早停、資料版本核對，以及從其他工作目錄直接執行兩個入口。

## 原始程式

保留 `model/Run.py`、`lib/` 與原本的 PEMS 設定，仍可用舊入口讀取 NPZ／NPY／CSV 原始序列。
該入口的 `.pth` 與新 `train.py` 的 `best.pt` 為不同格式；新工作流程請使用上述兩個入口。

原始模型：[Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting](https://arxiv.org/pdf/2007.02842.pdf)，NeurIPS 2020。
原始 PEMS 資料來源為 [ASTGCN](https://github.com/Davidham3/ASTGCN/tree/master/data)。



