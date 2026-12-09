# 空氣品質資料前處理

處理環境部逐時空氣品質資料，測量指標只保留 **SO2、PM2.5**。測站由外部 JSON 參數檔選擇，不限制為六站；預設保留原有的美濃、鳳山、大寮、林園、楠梓、小港。

## 外部參數檔

預設讀取 `DataPreprocess/config.json`；主要資料處理、品質檢查和繪圖程式均支援 `--config 自訂檔案路徑`。預設路徑相對於程式位置解析，從其他目錄執行也會使用同一份設定。

```json
{
  "station_ids": ["47", "50", "51", "52", "53", "58"],
  "county": "高雄市",
  "max_gap_hours": 3,
  "idw_power": 2.0,
  "outlier_robust_z_threshold": 10.0,
  "outlier_min_delta": {"SO2": 5.0, "PM2.5": 20.0},
  "outlier_min_ratio": 2.5
}
```

| 參數 | 用途 |
| --- | --- |
| `station_ids` | 保留的測站 ID，至少一站；可以用字串或整數。站序依 ID 排序。 |
| `county` | 檢查所選測站是否屬於此縣市；設為 `null` 可跨縣市選站。 |
| `max_gap_hours` | 短期缺口上限，預設 3 小時；超過此長度的缺口使用 IDW。 |
| `idw_power` | 長期缺值 IDW 的距離次方，預設 2。 |
| `outlier_robust_z_threshold` | 各站各指標的上側 MAD robust z 異常候選門檻。 |
| `outlier_min_delta` | 孤立尖峰相對前後有效觀測的最低絕對增量，SO2 單位 ppb、PM2.5 單位 μg/m³。 |
| `outlier_min_ratio` | 孤立尖峰相對前後有效觀測的最低倍數。 |

例如只保留鳳山、大寮、小港，將 `station_ids` 改為 `["50", "51", "58"]`。更換測站後，依序重跑逐時整理、官方觀測回補、資料修補、評估，最後才建立張量；各步驟使用同一個設定檔。

### 使用 AQX_P_07 中的全部高雄市測站

`AQX_P_07` 涵蓋全台測站，但本專案的 `county` 仍限制為 `"高雄市"`。其中屬於高雄市的完整 12 個測站 ID 為：

```json
[
  "47", "48", "49", "50", "51", "52",
  "53", "54", "56", "57", "58", "71"
]
```

對應測站為：美濃、橋頭、仁武、鳳山、大寮、林園、楠梓、左營、前金、前鎮、小港、復興。預設設定只使用 6 站；若要改成高雄市全部 12 站，請將 `config.json` 設定為：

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

請保留 `county: "高雄市"`。若把 AQX_P_07 的全台 80 個 ID 放入這份設定，reshape 會因測站不屬於高雄市而停止。使用 12 站時，合併 tensor 的形狀為 `(2, 12, 8760)`、滑動視窗 `X` 為 `(S, 12, tau)`；執行方式與預設 6 站相同：

```powershell
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json
python -m GenerateIMF.make_causal_imf_samples
```

## 補值與異常處理

先執行 `backfill_official_air_quality.py`，使用 `data/高屏空品區_2025_官方缺值/` 的官方年度測站 CSV 回補 `data/monthly_output/`。程式以 AQX_P_07 中文站名對照設定中的測站 ID，只取 SO2、PM2.5；支援 UTF-8-SIG 與 CP950、`測站,日期,測項,00,…,23` 欄位及尾端空欄。

官方階段只補空白、非數字、非有限值及整筆缺失的測站／小時資料列，既有有效數字保留。官方檔的 `#`、`*`、`x`、`A` 等註記（包括附在數字旁的註記）及負濃度都不當成有效觀測。所選測站會補齊各月的完整小時列；官方也缺值的格子保留，交由下列流程處理。原本月資料中的負值仍留給異常偵測，不在官方階段替換。

**修補來源直接讀取官方回補後的 `monthly_output/`，最終張量則只從完成線性／IDW 修復的 `monthly_output_linear_idw/` 建立**，避免把尚未修復的資料誤當成最終結果。官方補回的是實測觀測，可作為後續線性插值的端點與 IDW 鄰站，並仍會接受相同的異常檢查。

1. 空白、`x`、非數字及無限值轉為缺值，SO2 與 PM2.5 的負值標記為異常。
2. 各站各指標計算 MAD robust z。只有同時高於 robust z 門檻、前後相鄰有效值的絕對增量與倍數門檻，且持續時間不超過 `max_gap_hours` 的孤立高值，才會標記為異常。MAD 為零時，仍會檢查高於固定基準的孤立尖峰；較長的高濃度事件保留。
3. 異常先設為缺值，再一起計算連續缺口長度。缺值與異常相鄰時，會視為同一個缺口。
4. **短期缺口（≤ `max_gap_hours`）**：以同站、同指標前後兩個有效觀測做時間線性插值。可跨月處理；資料起訖端缺少前後端點時保留缺值，不外推。
5. **長期缺口（> `max_gap_hours`）**：沿用跨站 IDW，使用其他所選測站在同一小時、同一指標的有效原始觀測，依 Haversine 距離的 `1 / 距離^idw_power` 加權。沒有可用鄰站時保留缺值。

兩種方法都只使用排除異常後的原始觀測，不把補出的值當成下一筆補值的端點或鄰站資料。只選一站仍可做短期插值，但長期缺口沒有其他站可供 IDW。

修補後 NPZ 包含 `values`、`original_values`、`cleaned_source_values`、`repair_mask`、`outlier_mask` 和 `repair_flags`。JSON 記錄實際設定、測站順序、時間軸及旗標定義；`repair_log.csv` 記錄每格方法、狀態、插值端點或 IDW 鄰站及權重；`outlier_replaced.csv` 保留異常原始值與處理結果。

## 安裝與執行

使用 Python 3.10 以上。以下指令皆從包含 `DataPreprocess` 的工作區根目錄執行：

```powershell
python -m pip install -r DataPreprocess/requirements.txt
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json
```

一鍵流程依序執行：**原始逐時月資料整理 → 檢查測站／測項／資料列數量 → 官方有效觀測回補 → 短期線性／長期 IDW 修復 → 清除舊評估輸出並分別產生原始／最終修復評估 → 剩餘缺值報表 → 確認零缺值後建立最終 SO2／PM2.5 tensors → 建立滑動視窗樣本**。任何結構錯誤或重複鍵會在官方回補前停止；原始資料缺少的測站／小時列會列入檢查報表並交給官方資料回補。

一鍵入口的 `--raw-dir` 可指定 `DataPreprocess/data/air_quality/raw/`，程式會自動找到其中的 `aqx_p_15/` 月資料夾；也可以直接指定 `DataPreprocess/data/air_quality/raw/aqx_p_15/`。

若 `data/monthly_output/` 已存在且只要從官方回補開始：

```powershell
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json --skip-reshape
```

也可以分步執行，順序如下：

```powershell
python DataPreprocess/scripts/reshape_moenv_air_quality.py --config DataPreprocess/config.json
python DataPreprocess/scripts/validate_monthly_output.py --config DataPreprocess/config.json
python DataPreprocess/scripts/backfill_official_air_quality.py --config DataPreprocess/config.json
python DataPreprocess/scripts/repair_air_quality.py --config DataPreprocess/config.json --monthly-source-dir DataPreprocess/data/monthly_output
python DataPreprocess/scripts/run_evaluations.py --config DataPreprocess/config.json
python DataPreprocess/scripts/make_air_quality_tensor.py --config DataPreprocess/config.json --input-dir DataPreprocess/data/monthly_output_linear_idw --input-format monthly --require-complete
```

已有原始資料及官方年度 CSV 時可直接執行上列步驟。年度 CSV 應放在 `data/高屏空品區_2025_官方缺值/`；可用 `--official-dir` 更換資料夾。月資料數量檢查報表預設寫入 `outputs/air_quality_monthly_check/`，包含每月預期／實際列數、缺少的測站／小時列、SO2／PM2.5 缺值數與狀態。需要下載月封存原始資料時，先設定 `$env:MOENV_API_KEY = "你的 API 金鑰"`，再執行：

```powershell
python DataPreprocess/scripts/collect_moenv_air_quality.py --start-month 2025-01 --end-month 2025-12
```

預設資料期間為 2025 年。最後一步會同時保留相容用的合併張量 `(2, N, 8760)`（軸依序為指標、測站、時間），並產生兩個可直接供下游使用的分測項張量：`air_quality_tensor_2025_so2.npz` 與 `air_quality_tensor_2025_pm25.npz`，其 `values` 形狀皆為 `(N, 8760)`（測站、時間）。指標順序固定為 `SO2`、`PM2.5`；`--require-complete` 會在任何缺值時停止。張量建立程式可用 `--start-date`、`--end-date` 改變期間。

## 滑動視窗樣本

`make_sliding_window_samples.py` 讀取 `make_air_quality_tensor.py` 產生的合併或分測項 NPZ，每次向前移動一個時間步，為每個測項、每個預測跨度分別建立 `(X, Y)` 樣本。

`run_preprocess.py` 會把它排在最後一步：只有前面的官方補值、線性／IDW 修復、評估與最終 tensor 建立成功後，才會建立樣本；滑動視窗的輸入會自動指向本次流程最後產生的 tensor，不會誤讀尚未修復的中間檔案。

獨立參數檔為 `DataPreprocess/sliding_window_config.json`：

```json
{
  "input": "data/air_quality/processed/air_quality_tensor_2025.npz",
  "output_dir": "data/air_quality/samples",
  "tau": 6,
  "delta": [1, 5]
}
```

| 參數 | 用途 |
| --- | --- |
| `input` | 來源 NPZ，可用合併 `(M, N, T)` 或分測項 `(N, T)` 張量。 |
| `output_dir` | 樣本 NPZ 的輸出資料夾。 |
| `tau` | 輸入的歷史時間步數，正整數，預設 `6`。 |
| `delta` | 預測輸入結束後的第幾個時間點，預設 `[1, 5]`；也可設為單一正整數，例如 `5`。 |

`input` 與 `output_dir` 的相對路徑以**參數檔所在資料夾**為基準；也可使用絕對路徑。從工作區根目錄執行：

```powershell
python DataPreprocess/scripts/make_sliding_window_samples.py
# 使用其他參數檔
python DataPreprocess/scripts/make_sliding_window_samples.py --config DataPreprocess/sliding_window_config.json
# 臨時覆寫輸入 tensor 與輸出資料夾（tau、delta 仍讀取參數檔）
python DataPreprocess/scripts/make_sliding_window_samples.py `
  --config DataPreprocess/sliding_window_config.json `
  --input DataPreprocess/data/air_quality/processed/air_quality_tensor_2025.npz `
  --output-dir DataPreprocess/data/air_quality/samples
```

一鍵流程可用下列參數調整滑動視窗步驟：

| `run_preprocess.py` 參數 | 用途 |
| --- | --- |
| `--sliding-window-config` | 指定 `tau`、`delta` 的滑動視窗參數檔。 |
| `--sliding-window-output-dir` | 覆寫滑動視窗樣本輸出資料夾。 |
| `--skip-sliding-window` | 只需要最終 tensor、不需要建立樣本時略過最後一步。 |

例如使用自訂參數檔與輸出位置：

```powershell
python DataPreprocess/scripts/run_preprocess.py `
  --config DataPreprocess/config.json `
  --sliding-window-config DataPreprocess/sliding_window_config.json `
  --sliding-window-output-dir DataPreprocess/data/air_quality/samples
```

對起點 `s`（從 0 開始），每筆樣本為 `X = values[:, s:s+tau]`、`Y = values[:, s+tau+delta-1:s+tau+delta]`。例如 `tau=6` 時，第一筆輸入涵蓋索引 `0..5`；`delta=1` 預測索引 `6`，`delta=5` 預測索引 `10`，每筆標籤皆只含一個時間點。各測項獨立處理，測站順序沿用來源檔。

每個 NPZ 包含：

| 欄位 | 形狀／內容 |
| --- | --- |
| `X` | `(S, N, tau)`，第 `i` 筆輸入為 `X[i]`。 |
| `Y` | `(S, N, 1)`，第 `i` 筆標籤為 `Y[i]`。 |
| `samples` | 形狀為 `(S,)` 的一維 object array，每個 `samples[i]` 是實際的 `(X, Y)` tuple；可直接用 `X, Y = samples[i]` 拆包，形狀分別為 `(N, tau)`、`(N, 1)`。 |
| `tau`、`delta` | 本檔使用的歷史長度與預測跨度。 |
| `input_start_indices`、`target_indices` | 各樣本在原始時間軸上的輸入起點與標籤索引。 |
| `timestamps`、`station_ids` | 原始完整時間軸與測站 ID；測站名稱、縣市及測項資訊也會保留。 |
| `source_tensor` | 來源 NPZ 的絕對路徑。 |

樣本數為 `S = T - tau - delta + 1`；時間步不足時停止並提示。原始數值的 dtype 與 NaN 保留，時間軸不壓縮。

每筆樣本的 `X`、`Y` 都是獨立的數值陣列，對某一筆 `X` 做原地處理不會更動其 `Y` 或其他樣本。也可以用 `samples[i] = (processed_X, Y)` 存回處理結果，`processed_X` 可有不同形狀。整批 `X`、`Y` 欄位另外保存產生時的原始視窗資料。

`samples` 使用 NumPy object array 儲存 tuple，讀取此欄位時需使用 `allow_pickle=True`。若僅讀取整批數值欄位 `X`、`Y`，仍可使用 `allow_pickle=False`。

目前 `T=8760`、`N=6`，預設產生四個檔案，位置為 `DataPreprocess/data/air_quality/samples/`：

| 檔名 | `X` 形狀 | `Y` 形狀 |
| --- | --- | --- |
| `air_quality_tensor_2025_so2_tau6_delta1.npz` | `(8754, 6, 6)` | `(8754, 6, 1)` |
| `air_quality_tensor_2025_so2_tau6_delta5.npz` | `(8750, 6, 6)` | `(8750, 6, 1)` |
| `air_quality_tensor_2025_pm25_tau6_delta1.npz` | `(8754, 6, 6)` | `(8754, 6, 1)` |
| `air_quality_tensor_2025_pm25_tau6_delta5.npz` | `(8750, 6, 6)` | `(8750, 6, 1)` |

讀取一筆 `(X, Y)`：

```python
import numpy as np

path = "DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_pm25_tau6_delta5.npz"
with np.load(path, allow_pickle=True) as data:
    samples = data["samples"]  # (8750,)，每個元素是 (X, Y) tuple

X, Y = samples[0]
print(X.shape)  # (6, 6)
print(Y.shape)  # (6, 1)
# 可獨立處理 X，再以 samples[0] = (processed_X, Y) 存回記憶體。
```

## IMF 滑動視窗資料集

目前只保留逐視窗因果 IMF。程式從 `air_quality_tensor_2025_{pm25,so2}_tau6_delta*.npz` 讀取 `X`，對每筆樣本、每個測站的 `tau` 個歷史值獨立執行 EEMD：

```powershell
python -m GenerateIMF.make_causal_imf_samples
```

預設 `tau=6`、`k=3`、`trials=20`、`noise_width=0.05`、`seed=42`。固定取前三個 IMF，不足在末尾補零。輸出位於 `data/air_quality/samples/`：

| 資料集 | 檔名 | `samples` 形狀 |
| --- | --- | --- |
| PM2.5 | `imf_samples_pm25_tau6_k3.npz` | `(8754, 6, 3, 6)` |
| SO2 | `imf_samples_so2_tau6_k3.npz` | `(8754, 6, 3, 6)` |

兩者的軸依序為 `(window, station, IMF, time)`，`original_imf_counts` 為 `(8754, 6)`，`imf_mask` 為 `(8754, 6, 3)`。檔內保存 `imf_source_mode="causal_window"`、`decomposition_history_steps=6`、完整測站／時間順序、視窗起訖索引、分解參數、residue 與來源樣本 SHA-256。檔名省略 causal 字樣，載入時仍必須檢查來源模式。

`delta=5` 的 8,750 筆 X 可共用此快取。先核對測項、tau、測站及完整時間戳，再以 `input_start_indices` 尋找唯一 IMF 視窗，並檢查 `input_end_indices`，不能假定任意快取的陣列列號就是時間索引：

```python
from pathlib import Path
import numpy as np

root = Path("DataPreprocess/data/air_quality/samples")
with np.load(root / "air_quality_tensor_2025_pm25_tau6_delta5.npz", allow_pickle=False) as xy, np.load(root / "imf_samples_pm25_tau6_k3.npz", allow_pickle=False) as imf:
    assert imf["imf_source_mode"].item() == "causal_window"
    assert xy["measurement_code"].item() == imf["measurement_code"].item()
    assert int(xy["tau"]) == int(imf["tau"]) == int(imf["decomposition_history_steps"])
    np.testing.assert_array_equal(xy["station_ids"], imf["station_ids"])
    np.testing.assert_array_equal(xy["timestamps"], imf["timestamps"])
    start = int(xy["input_start_indices"][0])
    matches = np.flatnonzero(imf["input_start_indices"] == start)
    assert len(matches) == 1
    j = int(matches[0])
    assert int(imf["input_end_indices"][j]) == start + int(xy["tau"]) - 1
    IMF_all = imf["samples"][j].copy()  # (6, 3, 6)
```

舊年度 IMF、年度切窗資料與舊 k=4 快取已移除。原始 X 的先前補值若使用未來觀測，仍須另行審查。分解參數可用 `--k`、`--trials`、`--workers` 調整；更多欄位見 [GenerateIMF README](../GenerateIMF/README.md)。

## 繪製 NPZ 張量

`plot_air_quality_tensor.py` 可讀取 `make_air_quality_tensor.py` 產生的 NPZ，並將每個測項繪製成一張測站時間序列圖。程式同時支援：

- 合併張量：`(measurement, station, time)`，例如 `(2, 6, 8760)`。
- 分測項張量：`(station, time)`，例如 `(6, 8760)`。

以下指令皆從工作區根目錄執行。先確認已經完成前處理並產生 NPZ：

```powershell
python DataPreprocess/scripts/run_preprocess.py --config DataPreprocess/config.json
```

### 基本用法

不指定其他選項時，會讀取預設的合併 NPZ，並為 SO2、PM2.5 各輸出一張包含所有測站的 PNG：

```powershell
python DataPreprocess/scripts/plot_air_quality_tensor.py `
  --input DataPreprocess/data/air_quality/processed/air_quality_tensor_2025.npz `
  --output-dir DataPreprocess/outputs/tensor_plots
```

也可以直接指定要繪製的 NPZ 檔名。以下範例讀取 PM2.5 分測項檔案，並只繪製 50 號測站：

```powershell
python DataPreprocess/scripts/plot_air_quality_tensor.py `
  --input DataPreprocess/data/air_quality/processed/air_quality_tensor_2025_pm25.npz `
  --measurement PM2.5 --station-id 50
```

### 參數說明

| 參數 | 說明 |
| --- | --- |
| `--input`、`-i` | 要讀取的 NPZ 路徑；可指定合併檔或 SO2／PM2.5 分測項檔。 |
| `--output-dir`、`-o` | PNG 輸出資料夾；預設為 `DataPreprocess/outputs/tensor_plots/`。 |
| `--measurement` | 指定測項，可填 `SO2`、`PM2.5`，或兩者；不指定時繪製檔案內所有測項。 |
| `--station-id` | 指定測站，可重複使用或用逗號分隔，例如 `--station-id 47,50`；不指定時繪製所有測站。 |

常用範例：

```powershell
# 只畫 SO2，繪製所有測站
python DataPreprocess/scripts/plot_air_quality_tensor.py `
  -i DataPreprocess/data/air_quality/processed/air_quality_tensor_2025.npz `
  --measurement SO2

# 只畫 PM2.5 的 47、50、58 號測站
python DataPreprocess/scripts/plot_air_quality_tensor.py `
  -i DataPreprocess/data/air_quality/processed/air_quality_tensor_2025_pm25.npz `
  --measurement PM2.5 `
  --station-id 47,50,58 `
  -o DataPreprocess/outputs/tensor_plots_pm25

# 以重複參數指定測站，效果與逗號分隔相同
python DataPreprocess/scripts/plot_air_quality_tensor.py `
  -i DataPreprocess/data/air_quality/processed/air_quality_tensor_2025_so2.npz `
  --station-id 47 --station-id 58
```

### 輸出檔案

每個測項會輸出一張 PNG，檔名格式為：

```text
<輸入 NPZ 檔名>_<測項>.png
```

例如：

```text
DataPreprocess/outputs/tensor_plots/air_quality_tensor_2025_SO2.png
DataPreprocess/outputs/tensor_plots/air_quality_tensor_2025_PM2.5.png
```

圖中的每條線代表一個測站，X 軸為 Asia/Taipei 時間，Y 軸為該測項的濃度。程式會從 NPZ 讀取測站 ID、測站名稱、時間戳記與測項名稱，不需要另外設定 8760 小時的時間軸。

### 常見問題

- `找不到 NPZ 檔案`：確認 `--input` 路徑正確，可用 `Get-ChildItem DataPreprocess/data/air_quality/processed/*.npz` 查看檔名。
- `NPZ 沒有指定測項`：確認 `--measurement` 使用 `SO2` 或 `PM2.5`，且該測項確實存在於輸入檔。
- `NPZ 沒有指定測站`：確認 `--station-id` 是輸入檔內的測站 ID；可先不指定 `--station-id` 讓程式繪製所有測站。
- 想查看所有參數時，執行 `python DataPreprocess/scripts/plot_air_quality_tensor.py --help`。

官方回補預設直接更新 `monthly_output/`，也可單獨執行時用 `--output-dir` 另存。每次執行的來源 SHA-256、回補前後統計、逐格來源與無效官方值紀錄保存在 `outputs/air_quality_official_backfill/runs/<執行時間>/`；有變更的原月 CSV 先備份到該次執行的 `monthly_before/`。`latest_run.json` 指向最近一次紀錄，重跑不會刪除先前紀錄，也不會改動已回補的有效值。官方來源 CSV 與下載的原始封存檔都不修改。

舊的直接讀取 raw 格式仍可使用 `make_air_quality_tensor.py --input-dir DataPreprocess/data/air_quality/raw/aqx_p_15 --input-format raw`，但此模式不包含官方回補與修復；正式流程請使用最後一步的 `monthly_output_linear_idw` 輸入。張量 JSON 會記錄實際輸入格式、來源檔案與 SHA-256。

原有 `repair_air_quality_idw.py` 指令保留為相容入口，也會執行新的短期線性／長期 IDW 流程。`--max-gap-hours`、`--power`、`--extreme-peak-z-threshold` 可覆寫設定檔對應數值。

修補程式預設以五個固定亂數種子遮罩原始有效觀測，評估 1–3 小時短缺口（不超過設定門檻）與 `max_gap_hours + 1` 小時長缺口，輸出 MAE、RMSE 及覆蓋率。加 `--skip-evaluation` 可略過評估。

## 輸出位置

| 路徑（相對於 `DataPreprocess`） | 內容 |
| --- | --- |
| `data/air_quality/raw/` | 下載的原始觀測與測站資料，不修改原始檔。 |
| `data/高屏空品區_2025_官方缺值/` | 優先回補缺值的官方年度 CSV，不修改來源。 |
| `data/monthly_output/` | 逐時月 CSV；官方回補步驟會更新缺值並補齊逐時資料列，欄位保留測站／位置／時間及 `so2`、`pm25`。 |
| `outputs/air_quality_monthly_check/` | 官方回補前的月資料數量／結構檢查、缺少的測站／小時列及狀態。 |
| `outputs/air_quality_official_backfill/` | 各次官方回補來源、逐格紀錄、統計及修改前的月 CSV 備份。 |
| `data/air_quality/processed/` | 最後確認零缺值後的合併張量，以及 SO2／PM2.5 各自的 `(N, 8760)` NPZ、JSON 與寬表 CSV。 |
| `data/air_quality/samples/` | 最終 tensor 產生的滑動視窗 `(X, Y)` 樣本 NPZ；每個測項與 `delta` 各一個檔案。 |
| `data/air_quality/samples/` | 各測項／delta 的 `(X, Y)` 樣本，以及各測項獨立的 IMF 視窗資料集 `(num_windows, N, k, tau)`。 |
| `data/air_quality/repaired_linear_idw/` | 新流程的修補張量、JSON 及兩項指標寬表 CSV。 |
| `data/monthly_output_linear_idw/` | 新流程修補後的逐時月 CSV，保留完整測站／小時格點。 |
| `outputs/air_quality_repair_linear_idw/` | 補值紀錄、異常紀錄、統計與遮罩評估；修復稽核檔案保留在此。 |
| `outputs/air_quality_evaluation/original/` | 官方回補後、尚未線性／IDW 修復的品質分析與圖表。 |
| `outputs/air_quality_evaluation/final_repaired/` | 最終線性／IDW 修復結果的品質分析、圖表與剩餘缺值報表。 |
| `outputs/air_quality_evaluation/comparison/` | 原始資料與最終修復結果的完整率比較表與圖。 |

目前保留短期線性插值／長期 IDW 的修補結果。舊版純 IDW 的月資料、張量、品質圖表與修補評估已刪除；既有熱力圖及含熱力圖的總覽圖片也已移除，獨立折線圖、分布圖、統計報表與測站連線地圖保留。熱力圖腳本與相關產生流程已刪除，品質檢查及月圖程式重跑時不會再產生熱力圖；新的總覽圖只彙整折線圖與分布圖。

原先五項氣象指標的張量寬表保留於 `data/air_quality/processed/legacy_meteorology/`；目前使用的張量與寬表只包含 SO2、PM2.5。重跑程式會更新或重建對應的衍生檔案。

## 品質檢查與繪圖

下列程式皆讀取同一份測站設定，且只分析 SO2 與 PM2.5。評估總入口會先刪除舊的評估輸出，再分別產生原始資料與最終修復資料的結果：

```powershell
python DataPreprocess/scripts/run_evaluations.py --config DataPreprocess/config.json
```

評估總入口的原始資料是 `data/monthly_output/`（官方回補後、尚未線性／IDW 修復），最終資料是 `data/monthly_output_linear_idw/`。若只要評估單一月份，可加 `--month 2025-01`；若要保留舊輸出，可加 `--keep-old`。個別程式仍支援 `--repaired`，預設輸出也已改到上述 `air_quality_evaluation/` 分類資料夾。

### 各繪圖與資料品質分析程式

以下程式都從工作區根目錄執行，並使用 `DataPreprocess/config.json` 的測站與縣市篩選。它們只讀取資料並產生圖表／報表，不會修改原始 AQX_P_15 CSV。

#### 1. 原始 tensor 時間序列圖：`plot_air_quality_tensor.py`

此程式的完整用法已在[繪製 NPZ 張量](#繪製-npz-張量)說明。它讀取最終 NPZ，依測項輸出所有測站的時間序列 PNG；可用 `--measurement` 與 `--station-id` 篩選測項或測站。

#### 2. 月資料品質與異常候選：`analyze_air_quality_data_quality.py`

此程式分析每個月份、每個測站的 SO2／PM2.5，輸出資料摘要、品質事件與兩種圖：疑似異常的時間序列標記圖，以及測項的 histogram／boxplot。MAD robust z 與物理範圍結果是人工複核候選，不會直接刪除或修改來源值。

```powershell
# 分析官方回補後、尚未線性／IDW 修復的月資料
python DataPreprocess/scripts/analyze_air_quality_data_quality.py `
  --config DataPreprocess/config.json

# 分析最終線性／IDW 修復資料
python DataPreprocess/scripts/analyze_air_quality_data_quality.py `
  --config DataPreprocess/config.json --repaired

# 只分析單一月份，並指定輸出資料夾
python DataPreprocess/scripts/analyze_air_quality_data_quality.py `
  --config DataPreprocess/config.json `
  --month 2025-01 `
  --output-dir DataPreprocess/outputs/air_quality_evaluation/month_2025-01/data_quality
```

主要參數：`--input-dir` 覆寫月資料來源、`--output-dir` 覆寫輸出位置、`--repaired` 使用 `data/monthly_output_linear_idw/`、`--month YYYY-MM` 限定月份、`--mad-threshold` 覆寫 MAD robust z 門檻。輸出包含 `eda_monthly_overview.csv`、`eda_station_overview.csv`、`eda_station_measurement_summary.csv`、`data_quality_issue_events.csv`、`data_quality_issue_summary.csv`，以及依月份／測站分類的 PNG。

#### 3. 每月測站圖：`plot_monthly_station_quality.py`

此程式為每個月份、每個測站產生 SO2／PM2.5 小時折線圖、分布 histogram／boxplot、完整度摘要與整合 montage 圖。它適合檢查單一測站的月內時間序列與資料完整度。

```powershell
# 繪製所有月份的官方回補後月資料
python DataPreprocess/scripts/plot_monthly_station_quality.py `
  --config DataPreprocess/config.json

# 繪製最終線性／IDW 修復資料
python DataPreprocess/scripts/plot_monthly_station_quality.py `
  --config DataPreprocess/config.json --repaired

# 只繪製 2025 年 1 月，並另存輸出
python DataPreprocess/scripts/plot_monthly_station_quality.py `
  --config DataPreprocess/config.json `
  --month 2025-01 `
  --output-dir DataPreprocess/outputs/monthly_quality_2025-01
```

也可用 `--input-dir` 指定任何包含 `air_quality_hourly_selected_YYYY-MM.csv` 的月資料夾。預設輸出分別為 `outputs/air_quality_evaluation/original/monthly_quality/` 與 `outputs/air_quality_evaluation/final_repaired/monthly_quality/`；每個月份下再依測站建立資料夾，常見檔案包括 `so2_hourly_line.png`、`pm25_hourly_line.png`、`distributions/so2_histogram_boxplot.png`、`distributions/pm25_histogram_boxplot.png`、`station_all_charts_montage.png` 及 `completeness_summary.csv`。

#### 4. 修復前後完整率比較：`plot_repair_completeness_comparison.py`

此程式比較官方回補後的月資料與線性／IDW 修復後的月資料，將保留的原始觀測、線性補值、IDW 補值、異常替代及剩餘缺值分開統計，避免刪除資料列造成完整率虛高。

```powershell
python DataPreprocess/scripts/plot_repair_completeness_comparison.py `
  --config DataPreprocess/config.json
```

可用 `--raw-dir`、`--repaired-dir`、`--repair-log` 指定兩個月資料夾及修補紀錄，`--output-dir` 指定輸出資料夾。預設輸出 `outputs/air_quality_evaluation/comparison/`，包含：

| 檔案 | 內容 |
| --- | --- |
| `completeness_before_after_annual.png` | 全年各測項修復前／後完整率 |
| `completeness_before_after_monthly.png` | 每月各測項修復前／後完整率 |
| `completeness_after_composition.png` | 修復後原始值、線性／IDW 補值、異常替代與剩餘缺值組成 |
| `completeness_before_after_summary.csv`、`completeness_before_after_monthly.csv` | 對應的全年／每月數值摘要 |

#### 5. 高雄測站位置圖：`plot_kaohsiung_station_map.py`

此程式讀取月資料中的測站座標，疊加高雄市與行政區界線，繪製測站位置與測站間的全連接圖；邊的距離使用 WGS84 橢球測地距離，並另存邊權重 CSV。預設使用 `data/boundaries/` 中的界線檔案。

```powershell
# 使用預設界線、月資料與輸出位置
python DataPreprocess/scripts/plot_kaohsiung_station_map.py `
  --config DataPreprocess/config.json

# 關閉測站間連線及距離標籤
python DataPreprocess/scripts/plot_kaohsiung_station_map.py `
  --config DataPreprocess/config.json `
  --no-connect-stations --no-label-distances
```

主要參數：`--input-dir` 指定月資料、`--boundary` 指定縣市界線、`--district-boundary` 指定行政區界線、`--output` 指定 PNG、`--no-label-stations` 關閉站名標籤、`--edge-alpha`／`--edge-linewidth` 調整連線樣式、`--dpi` 調整解析度。預設輸出為 `outputs/station_maps/kaohsiung_station_locations.png`，並在同一位置輸出 `kaohsiung_station_locations_edges.csv`。

#### 一次產生完整品質圖表

若要一次產生原始／最終修復資料的品質分析、月圖、完整率比較與剩餘缺值報表，使用：

```powershell
python DataPreprocess/scripts/run_evaluations.py --config DataPreprocess/config.json
```

此入口會先清理預設評估輸出，再依序呼叫 `analyze_air_quality_data_quality.py`、`plot_monthly_station_quality.py`、`plot_repair_completeness_comparison.py` 與 `report_remaining_missing.py`。使用 `--month 2025-01` 可只處理一個月份；使用 `--keep-old` 可保留既有評估輸出。

## 查詢修補後仍存在的缺值

可用下列程式檢查 `data/monthly_output_linear_idw/` 內的逐月 CSV。程式會同時檢查測項欄位為空／非數字，以及整筆逐時資料列缺失，並把連續缺失的小時合併成區段；連續時間可跨越月份邊界。

```powershell
python DataPreprocess/scripts/report_remaining_missing.py
```

報表預設輸出至 `outputs/air_quality_evaluation/final_repaired/missing/`：

| 檔案 | 內容 |
| --- | --- |
| `missing_cells.csv` | 每一個缺失的測站／測項／小時 |
| `missing_intervals.csv` | 壓縮後的連續缺失區段、開始／結束時間與缺失小時數 |
| `missing_summary.csv` | 各測站／測項的缺失總時數、區段數與最長缺失時間 |

可用 `--input-dir` 指定其他月資料夾、`--output-dir` 指定報表位置，或用 `--measurement SO2` 只檢查單一測項。

完整率比較以官方回補後的月資料為基準，分別統計短期線性插值、長期 IDW、異常替代及未修補資料，分母依所選測站與資料期間計算；官方階段的補回格數另見 `backfill_summary.csv`。高雄測站地圖仍使用高雄行政區界線。

測站地圖預設繪製所有所選測站兩兩相連的無向全連接圖（N 站共 N × (N − 1) / 2 條邊）。連線採 75% 透明的虛線；邊權重為 WGS84 橢球上的測站間測地距離，單位為 km，不取倒數或正規化。權重另存於圖片旁的 `kaohsiung_station_locations_edges.csv`，每對測站只記錄一條邊，沒有自連線。更改 `--output` 時，CSV 檔名也會跟隨圖片檔名。

連線旁預設顯示距離數字（小數一位，單位 km）。可用 `--edge-alpha 0.15` 讓線條更透明、`--edge-linewidth 0.6` 調整線寬、`--no-label-distances` 隱藏距離數字，或用 `--no-connect-stations` 關閉連線（仍輸出邊權重 CSV）。例如：

```powershell
python DataPreprocess/scripts/plot_kaohsiung_station_map.py --edge-alpha 0.2
```

## 驗證

```powershell
python -m unittest discover -s DataPreprocess/tests -v
```

回歸測試涵蓋官方回補與缺失資料列、品質註記排除、來源衝突、保留既有值與重跑一致性，以及短期門檻、跨月插值、長期 IDW 權重、禁止使用補值當鄰站、缺少端點／鄰站、兩項指標的異常處理、設定驗證和完整流程。滑動視窗測試另驗證兩種預測跨度的首末樣本、軸順序、邊界長度、NaN 時間對齊、合併／分測項來源、tuple 樣本的 NPZ 讀寫，以及逐筆處理 X 的獨立性。
