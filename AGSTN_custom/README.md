# AGSTN 模型與單一樣本資料處理

第一版依 [AGSTN_module.md](AGSTN_module.md) 建立 PyTorch 模型。依本次確認，預設 `k=3`，依原有順序取前三個 IMF；不足三個的分量在末尾補零。`X`、IMF 與 `Y` 使用原始量綱，不做 Z-score、Min-Max 或其他資料標準化。圖的 degree 對稱正規化仍保留。

目前包含模型、前處理、Dataset／DataLoader、訓練／評估入口及驗收測試。只保留逐視窗因果快取 `imf_samples_pm25_tau6_k3.npz` 與 `imf_samples_so2_tau6_k3.npz`；年度 IMF 與舊 k=4 快取已移除。載入器會檢查因果標記、來源 SHA-256、測站／時間順序與窗口對齊。

## 檔案與入口總覽

以下只列出 `AGSTN_custom` 中需要人工使用或閱讀的檔案；`__pycache__/` 與 `outputs/` 是 Python 快取或執行後產生的結果，不是程式入口。

| 檔案 | 用途 | 使用方式 |
| --- | --- | --- |
| `__init__.py` | 匯出兩個 NumPy 前處理函數 | `from AGSTN_custom import build_adjacency_matrices, build_feature_tensor` |
| `preprocessing.py` | 由單一樣本建立 `A_norm` 與 `P` | Python API，見「NumPy 前處理函數」 |
| `model.py` | GCN、CNN、LSTM、Attention 與 AGSTN | `from AGSTN_custom.model import AGSTN` |
| `dataset.py` | 讀取 X/Y、對齊 IMF、時間切分、建立 PyTorch Dataset | Python API，見「Dataset 與資料載入」 |
| `train.py` | 訓練、early stopping、checkpoint、test 指標與曲線 | `python AGSTN_custom/train.py --help` |
| `evaluate.py` | 載入既有 `best.pt`，使用原 test split 做獨立測試 | `python AGSTN_custom/evaluate.py --help` |
| `plotting.py` | 由 `history.csv` 補畫訓練曲線 | `python -m AGSTN_custom.plotting --help` |
| `ranking_metrics.py` | 計算／輸出 NDCG、NDCG@5、P@5 | Python API，見「排序指標 API」 |
| `requirements.txt` | NumPy、PyTorch、Matplotlib 版本需求 | `python -m pip install -r AGSTN_custom/requirements.txt` |
| `tests/test_preprocessing.py` | 前處理 shape、數值與記憶體契約測試 | `python -m unittest AGSTN_custom.tests.test_preprocessing -v` |
| `tests/test_model.py` | 模型各層 forward、backward、CUDA 與實際樣本測試 | `python -m unittest AGSTN_custom.tests.test_model -v` |
| `tests/test_training.py` | Dataset、時間切分、訓練 CLI、無 IMF 開關與曲線測試 | `python -m unittest AGSTN_custom.tests.test_training -v` |
| `tests/test_evaluation.py` | checkpoint 還原、資料雜湊與純推論測試 | `python -m unittest AGSTN_custom.tests.test_evaluation -v` |
| `tests/test_plotting.py` | 訓練曲線輸入與輸出測試 | `python -m unittest AGSTN_custom.tests.test_plotting -v` |
| `tests/test_ranking_metrics.py` | NDCG、NDCG@5、P@5 及同分規則測試 | `python -m unittest AGSTN_custom.tests.test_ranking_metrics -v` |
| `tests/test_causal_model.py` | 因果 IMF 快取來源、重建與未來擾動不變性測試 | `python -m unittest AGSTN_custom.tests.test_causal_model -v` |
| `AGSTN_module.md` | AGSTN 三分支模型的設計規格 | 閱讀文件，不直接執行 |
| `AGSTN_函數需求.md` | 前處理函數的需求與輸入輸出契約 | 閱讀文件，不直接執行 |
| `module.md` | 簡要模型數學說明 | 閱讀文件，不直接執行 |

## 執行前準備

所有下列指令都假設目前工作目錄是專案根目錄 `DPM_STD_期末`。若從其他目錄執行，請把 `AGSTN_custom/...` 換成完整路徑。

```powershell
python -m pip install -r AGSTN_custom/requirements.txt
```

目前正式樣本預設位於 `DataPreprocess/data/air_quality/samples/`，檔名格式如下：

```text
air_quality_tensor_2025_pm25_tau6_delta1.npz
air_quality_tensor_2025_pm25_tau6_delta5.npz
air_quality_tensor_2025_so2_tau6_delta1.npz
air_quality_tensor_2025_so2_tau6_delta5.npz
imf_samples_pm25_tau6_k3.npz
imf_samples_so2_tau6_k3.npz
```

X/Y NPZ 的 `X` 形狀是 `(S,N,tau)`、`Y` 形狀是 `(S,N,1)`；IMF NPZ 的 `samples` 形狀是 `(S,N,k,tau)`。載入器會依 `input_start_indices` 對齊 X/Y 與 IMF，不直接假設兩個檔案的列號相同。

## 開始訓練

從專案根目錄執行，預設訓練 PM2.5、delta=1：

```powershell
python -m pip install -r AGSTN_custom/requirements.txt
python AGSTN_custom/train.py
```

每次指令訓練一個測項與提前量。`--measurement` 可選 `pm25`、`so2`，現有資料的 `--delta` 可選 1、5。例如 SO2 提前 5 小時的實驗：

```powershell
python AGSTN_custom/train.py --measurement so2 --delta 5
```

預設使用原始量綱、tau=6、k=3、batch size=32、MSE、Adam、learning rate=0.001，每 5 epochs 將 LR 乘 0.7，最多 200 epochs。validation MSE 連續 10 epochs 未改善時早停。依標籤時間切分 70%／10%／20%，只有 train 會 shuffle；選定最佳 validation checkpoint 後，才使用 test 評估一次。MAE／RMSE 直接在原始量綱計算。

快速跑一個 epoch 並印出資料形狀：

```powershell
python AGSTN_custom/train.py --epochs 1 --debug
```

### IMF 開關與訓練參數

預設使用因果 IMF。使用 IMF 時，`P` 的最後一軸依序是
`[X^t, IMF_0^t, ..., IMF_(k-1)^t]`；例如 k=3 時為 4 個特徵。不使用 IMF 時，
`P` 只保留 `X^t`，形狀為 `(B,tau,N,1)`，GCN 第一層的 `in_features` 也會自動設為 1。
鄰接矩陣 `A_norm`、LSTM 與 attention 仍由原始 `X` 建立或使用。

```powershell
# 使用三個 IMF（預設值）
python AGSTN_custom/train.py --measurement pm25 --delta 1 --use-imf --num-imfs 3

# 無 IMF 對照組；不需要 imf_samples_*.npz
python AGSTN_custom/train.py --measurement pm25 --delta 1 --no-imf

# --num-imfs 0 是 --no-imf 的等價寫法
python AGSTN_custom/train.py --measurement pm25 --delta 1 --num-imfs 0
```

`--no-imf` 優先於 `--num-imfs`；例如同時寫 `--no-imf --num-imfs 3` 時，實際模型仍使用 k=0。
訓練後的 `config.json` 與 `best.pt` 會保存解析後的 `num_imfs`，所以 `evaluate.py` 不會誤載入 IMF。

主要訓練參數如下；完整且與目前版本一致的清單可用 `python AGSTN_custom/train.py --help` 查看。

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `--measurement` | `pm25` | `pm25` 或 `so2` |
| `--delta` | `1` | 預測提前量；正式樣本為 1 或 5 |
| `--tau` | `6` | 歷史窗口長度，必須與 X/Y 檔案相同 |
| `--num-imfs`, `--k` | `3` | 使用 IMF 時的分量數 |
| `--use-imf` / `--no-imf` | 使用 | 是否使用 IMF；`--no-imf` 使 k=0 |
| `--samples-dir` | `DataPreprocess/data/air_quality/samples` | 自動尋找 X/Y 與 IMF 的資料夾 |
| `--xy-path` | 自動 | 覆寫 X/Y NPZ 路徑 |
| `--imf-path` | 自動 | 覆寫因果 IMF NPZ 路徑；無 IMF 時不使用 |
| `--gcn-hidden-dim` | `N` | GCN 第一層 hidden size |
| `--lstm-hidden-dim` | `N` | LSTM hidden size |
| `--cnn-kernel-size` | `3` | 時間卷積 kernel，必須不大於 tau |
| `--epochs` / `--patience` | `200` / `10` | 最大 epoch 與 validation 未改善的早停耐心 |
| `--batch-size` | `32` | DataLoader batch size |
| `--learning-rate`, `--lr` | `0.001` | Adam 初始 learning rate |
| `--lr-step-size` / `--lr-gamma` | `5` / `0.7` | StepLR 更新週期與倍率 |
| `--train-ratio` / `--val-ratio` | `0.7` / `0.1` | 依 target time 的 train／validation 比例；剩餘為 test |
| `--seed` | `42` | Python、NumPy、PyTorch 與 DataLoader seed |
| `--device` | `auto` | `auto`、`cpu` 或 `cuda` |
| `--num-workers` / `--num-threads` | `0` / `1` | DataLoader worker 與 PyTorch CPU 執行緒 |
| `--grad-clip` | 無 | 指定時裁切 gradient norm |
| `--output-dir` | `AGSTN_custom/outputs/training` | 訓練結果根目錄 |
| `--debug` | 關閉 | 印出 batch shape、檢查 autograd 與缺少 gradient |

若需要在另一個 Python 程式中啟動訓練，可使用同一套 parser 與入口；`run_training` 會回傳包含 `run_dir`、最佳 epoch 與 test 指標的字典：

```python
from AGSTN_custom.train import build_parser, run_training

args = build_parser().parse_args([
    "--measurement", "pm25", "--delta", "1", "--no-imf",
    "--epochs", "2", "--device", "cpu",
])
metrics = run_training(args)
print(metrics["run_dir"], metrics["test_mae"])
```

預設自動選擇 CUDA，沒有 GPU 時使用 CPU。人工單步除錯可加 `--device cpu --num-workers 0`。也支援 `python -m AGSTN_custom.train`，或從其他工作目錄以完整 train.py 路徑啟動。

`--samples-dir` 可指定資料夾，`--xy-path`／`--imf-path` 可個別指定檔案；仍會檢查測項、tau、delta、k 與來源。模型大小可用 `--gcn-hidden-dim`、`--lstm-hidden-dim`、`--cnn-kernel-size` 調整。其他參數包含 `--epochs`、`--batch-size`、`--lr`、`--patience`、`--seed` 與 `--output-dir`；完整說明見 `python AGSTN_custom/train.py --help`。

每次訓練會在 `AGSTN_custom/outputs/training/` 下建立含測項、提前量及台灣時間的獨立資料夾：

| 輸出 | 內容 |
| --- | --- |
| `config.json` | 所有參數、模型設定、資料來源雜湊、版本與資料尺度 |
| `split_manifest.json`、`split_indices.npz` | 三組樣本數、目標時間邊界、原始列號及時間索引 |
| `history.csv` | 逐 epoch 的 train/validation MSE、validation MAE/RMSE、LR、gradient norm 與時間 |
| `training_curves.png` | Train／validation MSE；畫到實際停止的 epoch，以紅色星號、虛線與文字標示最佳 checkpoint |
| `best.pt` | 最佳 validation checkpoint，含模型、optimizer、scheduler 與設定 |
| `metrics.json` | 最佳 epoch、整體及逐站 test MAE／RMSE，以及 test NDCG、NDCG@5、P@5 與計算定義 |
| `test_predictions.npz` | `(S_test,N,1)` 的 y_pred/y_true、測站與目標時間索引 |
| `test_predictions.csv` | 每個目標時間、測站的標籤與預測，便於人工核對 |
| `test_ranking_metrics.csv` | 每個目標時間的 NDCG、NDCG@5、P@5 與真實／預測 Top-5 站號 |

曲線包含最佳 checkpoint 之後等待 patience 的所有 epoch，直到 early stopping；若跑滿最大 epochs，則畫到最後一個 epoch。最佳標記使用真正保存的 `best_epoch`，與 `best.pt` 一致。`metrics.json` 同時記錄 `stopped_epoch`、`early_stopped` 與圖檔名稱。

已完成的訓練可以直接補畫：

```powershell
python -m AGSTN_custom.plotting --run-dir "AGSTN_custom/outputs/training/實驗資料夾"
```

也可在 Python 中呼叫 `plot_training_curves(history, best_epoch, output_path, early_stopped=True)`；`history` 可傳入 epoch 字典列表或 `history.csv` 路徑。函數位於 `plotting.py`，附有中文註解。

若要由既有訓練資料夾讀取 `config.json`、`metrics.json` 與 `history.csv` 並覆寫曲線，可使用：

```python
from AGSTN_custom.plotting import plot_run_directory

output_path = plot_run_directory("AGSTN_custom/outputs/training/實驗資料夾")
print(output_path)
```

`plotting.py` 使用非互動式 Matplotlib backend，只輸出 PNG，不會開啟視窗。`plot_training_curves` 只畫已完成的 epoch，並以 `best_epoch` 標出真正保存的 `best.pt`；因此可補畫曲線而不必重新訓練或重新讀取 test set。

重新載入模型時，先用 checkpoint 的 `model_kwargs` 建模，再載入 `model_state_dict`：

```python
import torch
from AGSTN_custom.model import AGSTN

checkpoint = torch.load("實驗資料夾/best.pt", map_location="cpu", weights_only=True)
model = AGSTN(**checkpoint["model_kwargs"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

## 獨立測試 test set

`evaluate.py` 會讀取訓練資料夾的 `best.pt`，從 checkpoint 還原測項、模型大小、tau、k 與資料來源，再使用 `split_indices.npz` 中原本的 test 樣本。訓練比例與模型參數不用重新指定。

```powershell
python AGSTN_custom/evaluate.py --run-dir "AGSTN_custom/outputs/training/實驗資料夾"
```

預設自動選擇 GPU，batch size 沿用該次訓練。人工除錯可使用：

```powershell
python AGSTN_custom/evaluate.py --run-dir "AGSTN_custom/outputs/training/實驗資料夾" --device cpu --debug
```

也支援 `python -m AGSTN_custom.evaluate`。可用 `--batch-size`、`--num-workers`、`--num-threads` 調整評估環境；完整選項見 `--help`。程式使用 `eval()` 與 `inference_mode()`，直接以原始量綱計算誤差。

| 參數 | 用途 |
| --- | --- |
| `--run-dir` | 必填；包含 `best.pt`、`config.json` 與 `split_indices.npz` 的訓練資料夾 |
| `--device` | `auto`、`cpu` 或 `cuda` |
| `--batch-size` | 覆寫 checkpoint 中的 batch size；不指定則沿用訓練設定 |
| `--num-workers` / `--num-threads` | 評估時的 DataLoader worker 與 PyTorch CPU 執行緒 |
| `--samples-dir` | 資料搬移後，從此資料夾尋找 checkpoint 記錄的同名 X/Y／IMF 檔 |
| `--xy-path` / `--imf-path` | 個別覆寫資料檔路徑；內容 SHA-256 必須與 checkpoint 一致 |
| `--output-dir` | 覆寫 `run-dir/evaluations` 的輸出根目錄 |
| `--debug` | 印出 test 第一個 batch 的形狀 |

也可在 Python 中呼叫 `run_evaluation(args)`；一般情況建議使用 CLI，因為它會先由 `build_parser()` 驗證完整參數。

每次測試會在該訓練資料夾的 `evaluations/test_<台灣時間>_<device>/` 建立獨立結果：

| 檔案 | 內容 |
| --- | --- |
| `metrics.json` | 整體 MSE／MAE／RMSE、逐站 MAE／RMSE、NDCG、NDCG@5、P@5、checkpoint epoch 與目標時間範圍 |
| `test_predictions.npz`、`test_predictions.csv` | 每筆測試資料的預測、標籤、站序與真實時間索引 |
| `test_ranking_metrics.csv` | 逐時間點排序分數與真實／預測 Top-5 測站 |
| `test_indices.npz` | 此次使用的原始 test 列號與 target_indices |
| `evaluation_config.json` | 評估參數、模型設定、資料來源、切分檔雜湊與套件版本 |

原訓練資料夾中的權重與指標保留。`--output-dir` 可改變評估輸出根目錄。若專案或資料搬家，可用 `--samples-dir`，或個別指定 `--xy-path`／`--imf-path`；程式仍會核對來源 SHA-256、站序、時間索引與 checkpoint 的切分邊界，確保使用相同版本的 test set。

## 消融實驗：三個 AGSTN_wo_* 版本

三個消融版本各有獨立的模型、訓練與評估入口，使用相同的原始量綱資料、因果 IMF、時間切分與指標計算方式。依上方「執行前準備」安裝套件並準備資料後，即可從專案根目錄執行。

令 `c_hat` 為完整 CNN-based 分支的輸出（GCN → Conv1d → 全域平均）、`r_hat` 為 LSTM-based 分支輸出、`a(X) = sigmoid(Linear(X))` 為 Attention 門控，`H` 為形狀 `(B,N,tau)` 的 STC embedding：

| 版本 | 模型差異與最終輸出 | 詳細說明 |
| --- | --- | --- |
| `AGSTN_custom` | 完整模型：`a(X) × ((c_hat + r_hat) / 2)` | 本文件 |
| `AGSTN_wo_LSTM` | 移除 LSTM，直接以 Attention 調整 CNN 輸出：`a(X) × c_hat`，不再除以 2 | [無 LSTM README](../AGSTN_wo_LSTM/README.md) |
| `AGSTN_wo_AttAdj` | 移除 Attention layer，兩分支相加取平均：`(c_hat + r_hat) / 2` | [無 Attention README](../AGSTN_wo_AttAdj/README.md) |
| `AGSTN_wo_1dConv` | 移除 Conv1d，以 `H.mean(dim=-1, keepdim=True)` 取代原 CNN 分支輸出，再與 LSTM 平均並做 Attention adjustment | [無 Conv1d README](../AGSTN_wo_1dConv/README.md) |

所有版本的最終輸出皆為 `(B,N,1)`。無 Conv1d 版本對 STC embedding 的每個測站 row 沿時間軸取平均，圖分支的輸出也是 `(B,N,1)`，單筆樣本即為 `N × 1`。

### 訓練三個版本

下列指令依序執行 PM2.5、提前 1 小時的三個消融實驗：

```powershell
python AGSTN_wo_LSTM/train.py --measurement pm25 --delta 1 --seed 42
python AGSTN_wo_AttAdj/train.py --measurement pm25 --delta 1 --seed 42
python AGSTN_wo_1dConv/train.py --measurement pm25 --delta 1 --seed 42
```

`--measurement` 可改為 `so2`，`--delta` 可改為 `5`。三個版本預設均為 tau=6、k=3、batch size=32、最多 200 epochs，並使用相同的 early stopping 與學習率設定。`--no-imf` 可額外停用 IMF；若目的是單獨比較模型元件，完整模型與各消融版本應使用相同的資料、IMF 設定、時間切分、seed 與訓練參數。

快速確認資料流時，可在各訓練指令後加上 `--epochs 1 --device cpu --debug`。完整 CLI 參數可將指令改為 `python AGSTN_wo_LSTM/train.py --help`，其他兩個版本替換對應資料夾名稱即可。

各版本的模型參數差異如下；`--gcn-hidden-dim` 皆保留：

| 參數 | `AGSTN_wo_LSTM` | `AGSTN_wo_AttAdj` | `AGSTN_wo_1dConv` |
| --- | --- | --- | --- |
| `--lstm-hidden-dim` | 已移除 | 保留 | 保留 |
| `--cnn-kernel-size` | 保留，須不大於 tau | 保留，須不大於 tau | 已移除；tau 只需為正整數 |

### 輸出、重新評估與訓練曲線

三個版本分別將結果寫入各自的 `AGSTN_wo_*/outputs/training/<實驗資料夾>/`。輸出格式與完整模型一致，包含 `best.pt`、`config.json`、時間切分、訓練曲線、回歸／排序指標與測試集預測。設定及指標中的 `model_variant` 與曲線標題會標示消融版本。各版本的 `outputs/` 與 Python 快取依 Git 忽略規則保留在本機。

重新評估時，將下列 `實驗資料夾` 替換成該次訓練產生的資料夾名稱。評估入口會載入對應版本的模型與 checkpoint，並使用原本保存的 test split：

```powershell
python AGSTN_wo_LSTM/evaluate.py --run-dir "AGSTN_wo_LSTM/outputs/training/實驗資料夾"
python AGSTN_wo_AttAdj/evaluate.py --run-dir "AGSTN_wo_AttAdj/outputs/training/實驗資料夾"
python AGSTN_wo_1dConv/evaluate.py --run-dir "AGSTN_wo_1dConv/outputs/training/實驗資料夾"
```

各版本需使用自己訓練得到的 checkpoint，並搭配相同版本的評估入口。`--device cpu`、`--batch-size`、`--samples-dir` 等評估環境選項與完整模型相同。

補畫訓練曲線：

```powershell
python -m AGSTN_wo_LSTM.plotting --run-dir "AGSTN_wo_LSTM/outputs/training/實驗資料夾"
python -m AGSTN_wo_AttAdj.plotting --run-dir "AGSTN_wo_AttAdj/outputs/training/實驗資料夾"
python -m AGSTN_wo_1dConv.plotting --run-dir "AGSTN_wo_1dConv/outputs/training/實驗資料夾"
```

訓練及評估也支援模組形式，例如 `python -m AGSTN_wo_1dConv.train` 與 `python -m AGSTN_wo_1dConv.evaluate --run-dir "實驗資料夾路徑"`。

### 消融版本驗證

```powershell
python -m unittest discover -s AGSTN_wo_LSTM/tests -v
python -m unittest discover -s AGSTN_wo_AttAdj/tests -v
python -m unittest discover -s AGSTN_wo_1dConv/tests -v
```

測試包含各版本的數值／融合公式、形狀與梯度，以及有／無 IMF 的訓練、checkpoint 儲存與重新評估流程；無 Conv1d 版本另外涵蓋短歷史窗口與每個 STC row 的平均值。

## Test set 的 NDCG 與 P@5

[論文第 5.1 節](https://doi.org/10.1145/3635140) 將每個未來時間點的測站依感測值由大到小排序，以辨識高值測站；該評估段落沒有列出 NDCG 的 gain、截斷與同分公式。本專案依本次確認，明確採用以下定義，並由訓練結束時的 test 評估與 `evaluate.py` 共用 `ranking_metrics.py`。

每個 test 目標時間各是一個 query，所有測站是該 query 的 items。令 `pred_order` 為預測值遞減排序的站序、`true_order` 為真實值遞減排序的站序：

- **P@5**：`|set(pred_order[:5]) ∩ set(true_order[:5])| / 5`。
- **NDCG**：使用全部 N 站，`DCG = sum(y_true[pred_order[i]] / log2(i+2))`，除以真實值遞減排列得到的 `IDCG`。gain 為真實感測值本身（線性 gain），不使用 `2**relevance-1`。
- **NDCG@5**：同樣的 DCG／IDCG，只累計前 5 個位置。

三項指標先逐時間點計算，再對所有 test 目標時間等權平均；不是將所有測站與時間攤平成一個清單。分數皆為越高越好。排序 cutoff=5 與 IMF `num_imfs=3` 是不同參數。

同分與邊界規則：NDCG 對完全相同預測分數的群組採平均 gain，跨越第 5 名的同分群組也整組納入平均。P@5 則用資料原本的測站順序打破同分，以穩定排序選出恰好 5 站。真實 relevance 必須是非負原始值；全零真實值的 IDCG=0，該時間點 NDCG 定義為 0 並保留在時間平均中。站數少於 5 時，P@5 與 NDCG@5 記為 JSON `null`／終端 `N/A`，不改標成 P@N。

`metrics.json` 中對應欄位為 `test_ndcg`、`test_ndcg_at_5`、`test_p_at_5`，`ranking_definitions` 保存上述定義、零 relevance 時間點數、站數與 P@5 基準。`test_ranking_metrics.csv` 保存逐時間點分數及 Top-5 站號，可以人工重算平均。已訓練的模型直接重跑 `evaluate.py` 即可取得新指標。

目前只有 6 個測站，兩個 Top-5 集合至少重疊 4 站，所以 P@5 理論最低為 0.8，隨機選 5 站的期望值為 5/6（約 0.8333）。此站數下的 P@5 分辨能力有限，應連同 NDCG 與誤差指標解讀。

### 排序指標 API

若要在訓練流程以外檢查一批預測，可直接使用 `ranking_metrics.py`：

```python
from pathlib import Path
import numpy as np

from AGSTN_custom.ranking_metrics import (
    compute_ranking_metrics, format_ranking_metrics, save_ranking_metrics,
)

# y_true、y_pred 可為 (S,N) 或 (S,N,1)，且真實值必須為非負原始量綱。
y_true = np.array([[1.0, 3.0, 2.0], [4.0, 1.0, 2.0]], dtype=np.float32)
y_pred = np.array([[1.5, 2.5, 2.0], [3.5, 1.5, 2.0]], dtype=np.float32)
result = compute_ranking_metrics(y_true, y_pred, top_k=2)
print(result["ndcg"], result["ndcg_at_k"], result["precision_at_k"])

# 需要輸出逐時間點 CSV 時，額外提供原始 sample／target 索引與時間。
summary = save_ranking_metrics(
    Path("ranking_output"), y_true, y_pred, top_k=2,
    sample_indices=np.array([10, 11]), target_indices=np.array([100, 101]),
    target_timestamps=np.array(["2025-01-01T00:00:00+08:00", "2025-01-01T01:00:00+08:00"]),
    station_ids=np.array(["47", "50", "51"]),
)
print(format_ranking_metrics(summary))
```

`compute_ranking_metrics` 回傳平均值、逐 query 分數、真實／預測 Top-k 欄索引與零 relevance 計數；`save_ranking_metrics` 會建立 `test_ranking_metrics.csv`，並回傳可直接合併到 `metrics.json` 的摘要。這裡的 `top_k` 是排序截斷數，與模型的 `num_imfs` 無關。

## 人工除錯位置

所有 Python 檔案（含測試）都有用途與流程註解。建議依序設斷點：

1. `dataset.load_samples`：檢查 X/Y、IMF metadata 與窗口起點的配對結果。
2. `dataset.AGSTNDataset.__init__`：檢查單樣本建圖與特徵，再核對快取的 `X`、`A_norm`、`P`、`Y`。
3. `train.run_epoch`：檢查 batch、device、prediction、loss 與 gradient norm。
4. `model.AGSTN.forward`：依序查看 `c_hat`、`r_hat`、`X_ens`、`X_hat`；各子模組已標註中間 shape。
5. `evaluate.load_saved_splits`／`evaluate.run_evaluation`：確認原本的 test 切分、checkpoint 版本與純推論輸出。
6. `ranking_metrics.compute_ranking_metrics`：核對每個時間點的排序、同分群組、DCG／IDCG 與 Top-5 交集。

`--debug` 會印出各 split 第一個 batch 的形狀，並啟用 autograd 異常追蹤及 grad=None 檢查。ReLU 可能使部分梯度為零，這與梯度不存在或 NaN/Inf 是不同情況。原始 X 的上游補值因果性仍須獨立確認。

## Dataset 與資料載入

`dataset.py` 提供三個主要介面。它只讀取與驗證資料，不會修改 NPZ 或重新產生 IMF。

```python
from pathlib import Path

from AGSTN_custom.dataset import AGSTNDataset, load_samples, split_by_target_time

samples = Path("DataPreprocess/data/air_quality/samples")
xy_path = samples / "air_quality_tensor_2025_pm25_tau6_delta1.npz"
imf_path = samples / "imf_samples_pm25_tau6_k3.npz"

# 有 IMF：num_imfs 必須與 IMF NPZ 的 k 完全相同。
data = load_samples(
    xy_path, imf_path, num_imfs=3,
    expected_measurement="PM2.5", expected_tau=6, expected_delta=1,
)

# 無 IMF：imf_path 必須傳 None，P 會自動變成最後一軸 1。
raw_only = load_samples(xy_path, None, num_imfs=0)

splits = split_by_target_time(data, train_ratio=0.7, val_ratio=0.1)
train_dataset = AGSTNDataset(data, splits["train"])
X, A_norm, P, Y = train_dataset[0]
print(X.shape, A_norm.shape, P.shape, Y.shape)
# torch.Size([N, 6]), torch.Size([6, N, N]),
# torch.Size([6, N, 4]), torch.Size([N, 1])
```

`load_samples` 會驗證 `tau`、`delta`、測項、站序、時間戳、窗口索引、因果 IMF metadata、來源 SHA-256、zero padding 與 IMF 加 residue 的重建誤差。回傳的 `SampleBundle` 主要欄位如下：

| 欄位 | 形狀／內容 |
| --- | --- |
| `X_raw` | `(S,N,tau)`，原始量綱的歷史觀測 |
| `Y` | `(S,N,1)`，固定 delta 的標籤 |
| `imfs` | `(S,N,k,tau)`；k=0 時為空 IMF 軸 |
| `imf_mask` | `(S,N,k)`，補零 IMF 的有效分量遮罩 |
| `input_start_indices`、`target_indices` | 完整時間軸中的索引 |
| `station_ids`、`station_names`、`timestamps` | 測站與時間 metadata |
| `provenance` | X/Y、IMF 路徑與 SHA-256、EEMD 設定 |

`split_by_target_time` 先依 `target_indices` 排序，再切出互斥且按時間遞增的 train／validation／test；只有之後交給 DataLoader 時，train split 才會 shuffle。`AGSTNDataset` 會預先建立 `A_norm`、`P`、`X` 與 `Y`，每次 `__getitem__` 回傳 `(X, A_norm, P, Y)`。

## 模型輸入輸出

```python
from AGSTN_custom.model import AGSTN

model = AGSTN(num_nodes=6, tau=6)  # num_imfs=3，GCN/LSTM hidden size 預設為 N
Y_hat = model(X, A_norm, P)
```

| 張量 | Shape | 第一版資料含義 |
| --- | --- | --- |
| `X` | `(B, N, tau)` | 原始觀測值，供 LSTM 與 attention 使用 |
| `A_norm` | `(B, tau, N, N)` | 由原始量綱的觀測值建圖；模型直接使用 |
| `P` | `(B, tau, N, k+1)` | `[原始觀測值, IMF_0, ..., IMF_(k-1)]`；k=0 時為 `(B,tau,N,1)`，只含 `X^t` |
| `Y_hat`、外部 loss 的 `Y` | `(B, N, 1)` | 固定提前量 `delta` 的單點預測／標籤 |

所有輸入預設為有限的 `torch.float32`，與模型放在同一 device。`X` 必須等於 `P[..., 0].transpose(1, 2)`。模型不接收 `IMF_all` 或 `Y`，也不在 forward 中讀檔、分解 IMF、補值或標準化。IMF 補零須在前處理函數呼叫前完成。`delta` 由所配對的標籤決定，不改變輸出 shape；不同測項與提前量各自訓練模型。

## 模型模組

六個模組位於 `model.py`，可分別 import、執行與檢查：

| 模組 | 介面與處理 |
| --- | --- |
| `GCNBlock(in_features, hidden_dim)` | `forward(A, P) -> (B,N,1)`；兩層無 bias 的 `ReLU(Linear(A @ features))` |
| `MultiGraphGCN(num_nodes, tau, num_imfs=3, hidden_dim=None)` | `forward(A, P) -> (B,N,tau)`；各時間位置以 `ModuleList` 註冊獨立 GCN |
| `CNNBranch(num_nodes, tau, num_imfs=3, gcn_hidden_dim=None, cnn_kernel_size=3)` | `forward(A, P) -> (B,N,1)`；每站沿時間做共享 Conv1d，再取全域平均 |
| `LSTMBranch(num_nodes, hidden_dim=None)` | `forward(X) -> (B,N,1)`；所有測站共同輸入 LSTM，取最後時間步後接 Linear |
| `AttentionAdjust(tau)` | `forward(X, X_ens) -> (B,N,1)`；`sigmoid(Linear(X)) * X_ens`，Linear 無 bias |
| `AGSTN(num_nodes, tau, num_imfs=3, gcn_hidden_dim=None, lstm_hidden_dim=None, cnn_kernel_size=3)` | `forward(X, A, P) -> (B,N,1)`；兩分支取平均後進行 attention 調整 |

CNN 的 `tau >= cnn_kernel_size`，預設 kernel 為 3。GCN hidden size 與 LSTM hidden size 預設各為 `N`。支援 `B=1`、`N=1`、`k=0` 及非連續張量，不移除 batch／node 軸。模型檢查輸入形狀、有限值、dtype 與 device；不重新加入 self-loop 或改寫圖。

需要觀察 attention 時，可呼叫 `model.attention_adjust.weights(X)` 取得 `(B,N,1)` 門控。其餘中間值可使用 PyTorch forward hooks 查看。

以下示範單一樣本手動增加 batch 維度；未使用 DataLoader，也未對資料縮放：

```python
import numpy as np
import torch

from AGSTN_custom import build_adjacency_matrices, build_feature_tensor
from AGSTN_custom.model import AGSTN

X_raw = np.arange(12, dtype=np.float32).reshape(2, 6)
station_imfs = [np.ones((2, 6), dtype=np.float32), np.empty((0, 6), dtype=np.float32)]
IMF_all = np.zeros((2, 3, 6), dtype=np.float32)
for i, components in enumerate(station_imfs):
    count = min(3, len(components))
    IMF_all[i, :count] = components[:count]

A = torch.from_numpy(build_adjacency_matrices(X_raw)).unsqueeze(0)
P = torch.from_numpy(build_feature_tensor(IMF_all, X_raw)).unsqueeze(0)
X = P[..., 0].transpose(1, 2).contiguous()
model = AGSTN(num_nodes=2, tau=6)
Y_hat = model(X, A, P)  # (1, 2, 1)
```

安裝依賴的指令見下方。模型已使用本機的 PyTorch 2.2.2、NumPy 1.26.4 環境驗證；NumPy 版本限制在 2 以下以配合此 PyTorch 環境的 NumPy 張量轉換。

## NumPy 前處理函數

依照 [AGSTN_函數需求.md](AGSTN_函數需求.md) 實作兩個 NumPy 函數。

| 函數 | 輸入 | 輸出 |
| --- | --- | --- |
| `build_adjacency_matrices(X)` | `X: (N, tau)` | `(tau, N, N)` |
| `build_feature_tensor(IMF_all, X)` | `IMF_all: (N, k, tau)`、`X: (N, tau)` | `(tau, N, k+1)` |

兩個函數都以單一樣本為單位。輸入必須是有限整數或實浮點數的 `np.ndarray`，測站與時間軸不得為空；支援非連續、唯讀輸入及 `N=1`、`tau=1`。特徵函數也接受 `k=0`。無效輸入或轉換後的非有限值皆拋出帶有參數名稱與原因的 `ValueError`。

輸出固定為可寫入、C-contiguous 的新 `np.float32` 陣列，不修改或共享輸入的可變記憶體。鄰接矩陣各時間步的資料也可獨立修改。

## 使用方式

在專案根目錄執行：

```powershell
python -m pip install -r AGSTN_custom/requirements.txt
```

```python
import numpy as np

from AGSTN_custom import build_adjacency_matrices, build_feature_tensor

X = np.array([[10, 20], [30, 40]], dtype=np.float64)
IMF_all = np.array([[[1, 2]], [[3, 4]]], dtype=np.float64)

A_tilde_s = build_adjacency_matrices(X)  # (2, 2, 2)
P = build_feature_tensor(IMF_all, X)     # (2, 2, 2)

np.testing.assert_array_equal(P[0], [[10, 1], [30, 3]])
np.testing.assert_array_equal(P[1], [[20, 2], [40, 4]])

# 僅使用原始觀測值的基準案例。
P_raw = build_feature_tensor(np.empty((2, 0, 2), dtype=np.float32), X)
assert P_raw.shape == (2, 2, 1)
```

建圖先以 `float64` 逐列縮放再計算 cosine similarity，負權重截為零，自環權重設為 1，最後進行對稱 degree 正規化。正規化後的對角線與列總和通常不等於 1。

特徵順序固定為 `[原始觀測值, IMF_0, ..., IMF_(k-1)]`，保留原有 IMF 順序與末尾補零。

## 上游資料交接

呼叫端負責檔案讀取、測站／時間對齊、因果 IMF、資料切分、缺值處理、標準化與 Batch 組裝。建圖的 `X` 使用原始單位；模型特徵的標準化由上游依訓練集統計量處理。`Y` 不傳入這兩個函數。

正式預測的 IMF 須由每個樣本當下已知的歷史產生，目前僅保留已驗證的逐視窗因果快取。這兩個函數僅接收 ndarray，來源與時間語意須由上游驗證；詳細條件見需求文件。

## 測試

因果 IMF 整合測試可單獨執行：

```powershell
python -m unittest AGSTN_custom.tests.test_causal_model -v
```

此測試核對兩個 `tau6_k3` 快取的來源 SHA-256、所有窗口與兩種 delta 的對齊、補零遮罩及 IMF 加 residual 的重建誤差；並抽樣獨立重算 EEMD，檢查未來擾動／追加時的歷史特徵不變性。模型測試保持原始量綱，對 PM2.5／SO2、delta=1／5 各取橫跨資料時間軸的 32 筆樣本，在 CPU 與可用的 CUDA 上執行 forward、MSE、backward、一次 Adam step 及單筆 batch 檢查。這是數值與介面測試，loss 不作為正式預測效能指標；原始 X 的補值因果性仍須獨立確認。

使用 Python 內建 `unittest`，不需額外測試套件。在專案根目錄執行：

```powershell
python -m unittest discover -s AGSTN_custom/tests -v
```

測試涵蓋前處理數值案例、極端值、軸順序、記憶體獨立性，以及模型各層 shape、GCN 參數獨立性、手算 GCN／CNN／attention／平均融合、反向傳播、optimizer step、小資料過擬合與 CUDA。也會以現有 PM2.5／SO2、`delta=1／5` 的首尾樣本及三個因果 IMF 特徵 執行模型介面驗證；這不代表已完成正式預測訓練或因果性驗收。
