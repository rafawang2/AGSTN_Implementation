# AGSTN Implementation

以環境部 **AQX_P_15 逐時空氣品質資料**實作 AGSTN（Attention-adjusted Graph Spatio-temporal Networks），預測各測站未來的 SO2 與 PM2.5。資料依序經過 **DataPreprocess 前處理 → GenerateIMF 逐視窗 EEMD → AGSTN_custom 訓練與測試**。

GitHub 儲存庫：[rafawang2/AGSTN_Implementation](https://github.com/rafawang2/AGSTN_Implementation)。

## 專案結構

| 資料夾 | 用途 | 詳細說明 |
| --- | --- | --- |
| `DataPreprocess/` | AQX_P_15 下載、reshape、缺值／異常值修復、觀測 tensor 與滑動視窗建立 | [前處理 README](DataPreprocess/readme.md) |
| `GenerateIMF/` | 對每個滑動視窗、每個測站獨立執行 EEMD，建立 IMF 特徵 | [EEMD README](GenerateIMF/README.md) |
| `AGSTN_custom/` | 自訂 PyTorch 模型、Dataset、訓練、checkpoint 與測試 | [模型 README](AGSTN_custom/README.md) |
| `AGSTN_code/` | 原始參考實作 | [參考實作 README](AGSTN_code/README.md) |
| `Paper/` | 論文、翻譯、報告與簡報 | [報告](Paper/report.md) |

以下指令均從專案根目錄執行；資料夾的實際名稱為 `DataPreprocess`，在區分大小寫的系統上也請使用此拼法。

## 資料處理流程

```mermaid
flowchart TD
    A["AQX_P_15 月資料 + AQX_P_07 測站資訊"] --> B["DataPreprocess：reshape 成逐站、逐小時資料"]
    C["官方年度測站 CSV"] --> D["優先回補官方有效觀測"]
    B --> D
    D --> E["異常偵測 → 短缺口線性插值／長缺口 IDW"]
    E --> F["品質評估與缺值檢查"]
    F --> G["原始量綱觀測 tensor：SO2／PM2.5"]
    G --> H["滑動視窗 X、單點標籤 Y"]
    H --> I["GenerateIMF：每個 X、每站獨立 EEMD"]
    H --> J["AGSTN_custom：依視窗索引配對 X／IMF／Y"]
    I --> J
    J --> K["按標籤時間切分 train／validation／test"]
    K --> L["訓練 → 最佳 validation checkpoint → test 評估"]
```

### 1. DataPreprocess：AQX_P_15 → 觀測 tensor → 滑動視窗

主要入口為 `DataPreprocess/scripts/run_preprocess.py`，依序執行下列步驟：

1. **Reshape**：讀取 AQX_P_15 月 CSV。來源每列是一個「測站 × 測項 × 日期」，含 `MonitorValue00`～`MonitorValue23` 共 24 個小時欄位。程式依測站 ID 合併 AQX_P_07 的縣市與座標，依設定選站，只保留 SO2、PM2.5，再轉成每個測站每小時一列，寫入 `DataPreprocess/data/monthly_output/`。
2. **結構與數量檢查**：檢查測站、測項、逐時資料列與重複鍵。結構錯誤會停止流程；缺少的測站／小時列會列入報表，交給官方回補步驟處理。
3. **官方觀測回補**：使用官方年度測站 CSV 優先補回缺失資料，保留月資料中既有的有效數字。官方檔中的無效註記、負濃度與非有限值不作為有效補值來源。
4. **缺值與異常值修復**：空白、非數字與無限值視為缺值；負濃度及符合 MAD robust z、相鄰增量／倍數與持續時間條件的孤立尖峰標記為異常。異常先設成缺值，再與相鄰缺值合併計算缺口長度。預設 **≤ 3 小時**的短缺口使用同站前後有效觀測做線性插值，**> 3 小時**的長缺口使用同時刻其他所選測站的有效原始觀測，依距離做 IDW。補出的數值不會再作為其他補值的來源。修復月資料寫入 `DataPreprocess/data/monthly_output_linear_idw/`。
5. **評估與建立 tensor**：輸出資料品質、修補紀錄及剩餘缺值報表，再從修復後的月資料建立 tensor。流程使用 `--require-complete`；仍有缺值便停止，需先檢查修補報表。短缺口缺少插值端點、長缺口沒有可用鄰站時，都可能保留缺值。
6. **建立 sliding window**：使用最終 tensor 產生各測項、各預測提前量的 `(X, Y)`，每次前移一個小時。

這裡的「原始資料 tensor」指**已完成缺值／異常值修復、保留原始量綱、尚未做 EEMD 的觀測資料**。它與未清理的 AQX_P_15 原始 CSV 是不同階段的產物。

預設使用 2025 年、高雄六站：美濃（47）、鳳山（50）、大寮（51）、林園（52）、楠梓（53）、小港（58）。站序按 ID 排列；可在 [DataPreprocess/config.json](DataPreprocess/config.json) 調整選站與修補參數。

### 使用 AQX_P_07 中的全部高雄市測站

`AQX_P_07` 雖然包含全台測站，但本專案仍以 `county: "高雄市"` 限制處理範圍。AQX_P_07 中屬於高雄市的完整 12 個測站如下：

```json
[
  "47", "48", "49", "50", "51", "52",
  "53", "54", "56", "57", "58", "71"
]
```

對應測站為：美濃、橋頭、仁武、鳳山、大寮、林園、楠梓、左營、前金、前鎮、小港、復興。預設設定只使用其中 6 站；若要使用高雄市全部 12 站，將 `DataPreprocess/config.json` 改為：

```json
{
  "station_ids": ["47", "48", "49", "50", "51", "52", "53", "54", "56", "57", "58", "71"],
  "county": "高雄市",
  "max_gap_hours": 3,
  "idw_power": 2.0,
  "outlier_robust_z_threshold": 10.0,
  "outlier_min_delta": {"SO2": 5.0, "PM2.5": 20.0},
  "outlier_min_ratio": 2.5
}
```

保留 `county: "高雄市"` 可讓程式檢查測站是否真的屬於高雄市；不能將全台 80 個 AQX_P_07 ID 直接放入此設定，否則 reshape 會因縣市不符而停止。使用 12 站時，合併觀測 tensor 的形狀為 `(2, 12, 8760)`，滑動視窗的 `X` 為 `(S, 12, tau)`，模型的 `num_nodes` 會自動使用 12。執行方式不變：

```powershell
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json
python -m GenerateIMF.make_causal_imf_samples
```

**Tensor 輸出**位於 `DataPreprocess/data/air_quality/processed/`，數值欄位為 `values`：

| 檔名 | 形狀 | 軸順序 |
| --- | --- | --- |
| `air_quality_tensor_2025.npz` | `(2, N, T)` | 測項、測站、時間；測項依序為 SO2、PM2.5 |
| `air_quality_tensor_2025_so2.npz` | `(N, T)` | 測站、時間 |
| `air_quality_tensor_2025_pm25.npz` | `(N, T)` | 測站、時間 |

預設 `N=6`、`T=8760`。NPZ 亦保留測站與時間資訊。

**滑動視窗設定**位於 [DataPreprocess/sliding_window_config.json](DataPreprocess/sliding_window_config.json)，預設歷史長度 `tau=6`、預測提前量 `delta=[1,5]`。對從 0 開始的視窗起點 `s`：

```python
X = values[:, s:s + tau]                              # (N, tau)
Y = values[:, s + tau + delta - 1:s + tau + delta]     # (N, 1)
```

`delta=5` 表示預測輸入視窗結束後第 5 小時的**單一時間點**，每個樣本的 `Y` 都只有一個時間點。樣本數為 `S = T - tau - delta + 1`。

輸出位於 `DataPreprocess/data/air_quality/samples/`：

| 檔名 | `X` 形狀 | `Y` 形狀 |
| --- | --- | --- |
| `air_quality_tensor_2025_so2_tau6_delta1.npz` | `(8754, 6, 6)` | `(8754, 6, 1)` |
| `air_quality_tensor_2025_so2_tau6_delta5.npz` | `(8750, 6, 6)` | `(8750, 6, 1)` |
| `air_quality_tensor_2025_pm25_tau6_delta1.npz` | `(8754, 6, 6)` | `(8754, 6, 1)` |
| `air_quality_tensor_2025_pm25_tau6_delta5.npz` | `(8750, 6, 6)` | `(8750, 6, 1)` |

檔內的 `input_start_indices`、`target_indices`、`timestamps`、`station_ids` 用來保留樣本與原時間軸／測站的對應關係。

### 2. GenerateIMF：每個 sliding window → 各自的 IMF

正式資料流程的入口為 `GenerateIMF/make_causal_imf_samples.py`：

- 讀取前一步的 X/Y NPZ，只使用每筆樣本的歷史 `X`。
- 對每個 window、每個測站的 `tau` 個值**獨立執行 EEMD**；`Y` 不參與分解。
- 預設 `k=3`、`trials=20`、`noise_width=0.05`、`seed=42`。依分解順序取前三個 IMF，不足時在末尾補零，並保留分量遮罩與 residue。
- 輸出 `imf_source_mode="causal_window"`、視窗起訖索引、測站／時間資訊、EEMD 參數及來源檔 SHA-256，供模型載入時驗證。

| 輸出檔案（同樣位於 `samples/`） | `samples` 形狀 | 軸順序 |
| --- | --- | --- |
| `imf_samples_so2_tau6_k3.npz` | `(8754, 6, 3, 6)` | window、測站、IMF、時間 |
| `imf_samples_pm25_tau6_k3.npz` | `(8754, 6, 3, 6)` | window、測站、IMF、時間 |

相同歷史 `X` 在 `delta=1` 與 `delta=5` 下可共用 IMF。載入時先核對測項、`tau`、站序及完整時間軸，再依 `input_start_indices` 配對並檢查 `input_end_indices`；兩個 X/Y 資料集的樣本數不同，不能直接假設檔案列號相同。

目前模型流程採用逐視窗分解。`decompose_air_quality.py`、`plot_imfs.py` 與 `DataPreprocess/scripts/make_imf_sliding_window_samples.py` 是舊年度分解流程的參考程式，執行本 README 的流程不需要使用。

逐視窗 EEMD 只使用該視窗歷史，可避免分解階段引入未來資料；上游線性插值會使用缺口之後的觀測，因此整體實驗的補值因果性仍須另外評估。

### 3. AGSTN_custom：模型、訓練與測試

`dataset.py` 載入 X/Y 與 IMF，檢查來源資訊、站序、時間軸、視窗索引及 IMF 補零／重建條件後，建立模型需要的圖與特徵：

| 張量 | Batch 形狀 | 用途 |
| --- | --- | --- |
| `X` | `(B, N, tau)` | 原始量綱的歷史觀測 |
| `A_norm` | `(B, tau, N, N)` | 各站歷史序列的 cosine similarity 建圖，加入自環並做對稱 degree 正規化；同一視窗的圖沿時間軸複製 |
| `P` | `(B, tau, N, k+1)` | 特徵依序為原始觀測與各 IMF |
| `Y`／`Y_hat` | `(B, N, 1)` | 真實標籤／固定提前量的單點預測 |

`model.py` 以 **GCN + CNN** 擷取空間／時間特徵，以 **LSTM** 處理原始觀測序列，兩個分支的預測取平均後，再由原始 `X` 產生 attention 權重調整輸出。觀測、IMF 與標籤皆保留原始量綱，不做 Z-score 或 Min-Max；圖的 degree 正規化仍保留。

`train.py` 依標籤時間先後切分 **70% train、10% validation、20% test**，只有 train DataLoader 會 shuffle。預設使用 MSE、Adam、batch size 32、learning rate 0.001，每 5 epochs 將學習率乘 0.7，最多 200 epochs；validation MSE 連續 10 epochs 未改善便 early stopping。以最佳 validation checkpoint 進行 test 評估。

每個測項與 `delta` 各自訓練一個模型。結果寫入 `AGSTN_custom/outputs/training/<實驗資料夾>/`，包含 `best.pt`、`config.json`、`split_indices.npz`、`split_manifest.json`、`history.csv`、`training_curves.png`、`metrics.json` 及測試預測。指標包含 MSE、MAE、RMSE、NDCG、NDCG@5 與 P@5；排序定義見 [模型 README](AGSTN_custom/README.md)。

`evaluate.py` 可重新載入 `best.pt`，沿用訓練時保存的 test split 與資料版本做獨立測試，結果另存於該實驗的 `evaluations/`。

## 安裝與依序執行

使用 Python 3.10 以上，安裝三個模組的依賴：

```powershell
python -m pip install -r DataPreprocess/requirements.txt -r GenerateIMF/requirements.txt -r AGSTN_custom/requirements.txt
```

### 準備資料

原始資料與產生的資料不納入 Git，重新取得專案後需先準備：

```text
DataPreprocess/data/
├── air_quality/raw/
│   ├── aqx_p_07.csv                 # 測站 ID、縣市、座標等資訊
│   └── aqx_p_15/
│       ├── 2025_01.csv
│       ├── ...
│       └── 2025_12.csv
└── 高屏空品區_2025_官方缺值/
    └── <測站>_2025.csv              # 官方年度測站資料，可放多站
```

若需要下載 AQX_P_15 月封存資料與 AQX_P_07 測站資訊，先設定環境部 API 金鑰，再執行收集程式：

```powershell
$env:MOENV_API_KEY = "你的 API 金鑰"
python DataPreprocess/scripts/collect_moenv_air_quality.py --start-month 2025-01 --end-month 2025-12
```

官方年度 CSV 需另行放入上列資料夾，格式為 `測站,日期,測項,00,...,23`；可透過前處理入口的 `--official-dir` 指定其他位置。

### 執行前處理與 EEMD

```powershell
# 1. Reshape → 官方回補 → 異常／缺值修復 → 評估 → tensor → sliding window
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json

# 2. 對每個 window 的 X 獨立做 EEMD，預設同時處理 PM2.5 與 SO2
python -m GenerateIMF.make_causal_imf_samples
```

已有整理好的 `monthly_output/` 時，前處理可加上 `--skip-reshape`。需要取代既有 IMF 快取時，EEMD 指令可加上 `--overwrite`。調整選站、期間或視窗長度後，請重新產生下游 tensor、X/Y 與 IMF，並同步調整訓練設定。

### 訓練與測試

```powershell
# 3. 每次訓練一個測項與預測提前量
python -m AGSTN_custom.train --measurement pm25 --delta 1
python -m AGSTN_custom.train --measurement pm25 --delta 5
python -m AGSTN_custom.train --measurement so2 --delta 1
python -m AGSTN_custom.train --measurement so2 --delta 5

# 4. 用上面某次訓練的 best.pt 與原 test split 獨立測試；請替換實際路徑
python -m AGSTN_custom.evaluate --run-dir "AGSTN_custom/outputs/training/<實驗資料夾>"
```

若要快速確認訓練入口與張量形狀，可使用 `--epochs 1 --debug`。不使用 IMF 的對照實驗可使用 `--no-imf`，此時不需要 IMF NPZ。

## 版本控管

儲存庫保留程式碼、設定、測試、文件與 `Paper/` 參考資料。`.gitignore` 排除 `DataPreprocess/data/`、各模組執行輸出、圖檔輸出、模型權重、Python 快取、虛擬環境與環境變數檔；這些本機檔案仍可繼續使用。
