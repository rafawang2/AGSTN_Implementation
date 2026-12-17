# EEMD 數列分解

此資料夾提供可重用的 `eemd_decompose()`，把一維、等時間間隔的數列分解成指定數量的 IMF（Intrinsic Mode Function）與一條 residue。實作使用 `EMD-signal` 套件的 EEMD，固定亂數種子且關閉平行處理，因此相同輸入與參數可以重現。

## 安裝

在專案根目錄執行：

```powershell
python -m pip install -r .\GenerateIMF\requirements.txt
```

## 在 Python 中使用

```python
import numpy as np

from GenerateIMF import eemd_decompose

t = np.linspace(0, 1, 1000, endpoint=False)
sequence = (
    np.sin(2 * np.pi * 40 * t)
    + 0.5 * np.sin(2 * np.pi * 8 * t)
    + 0.2 * t
)

result = eemd_decompose(
    sequence,
    num_imfs=3,
    trials=100,
    noise_width=0.05,
    seed=42,
)

imf_1 = result.imfs[0]
imf_2 = result.imfs[1]
imf_3 = result.imfs[2]
residue = result.residue

assert result.imfs.shape == (3, len(sequence))
assert np.allclose(result.reconstruct(), sequence)
print(result.available_imfs)
```

IMF 依序由高頻排列到低頻。回傳的 `result.imfs` 固定為 `(num_imfs, 樣本數)`；若數列本身找不到這麼多振盪模態，後面的 IMF 列會補零，實際找到的數量記錄在 `result.available_imfs`。常數或單調數列可能沒有任何 IMF，此時數列會完整保留在 residue。

若要保留數列自然分解出的所有 IMF，可省略 `num_imfs`：`result = eemd_decompose(sequence)`。此時 `result.imfs` 只包含實際 IMF，不補零。

輸入不得包含 `NaN` 或無限值。EEMD 假設樣本等間隔；若時間不規則，請先重採樣成規則時間軸。

## 命令列使用

CSV 有多個欄位時，用 `--column` 指定要分解的數列：

```powershell
python -m GenerateIMF.cli .\series.csv `
  --column value `
  --num-imfs 3 `
  --trials 100 `
  --noise-width 0.05 `
  --seed 42 `
  --output .\eemd_result.npz
```

輸入支援 `.csv`、`.txt`、`.dat`、`.npy`、`.npz`。NPZ 含多個陣列時以 `--key` 選取。輸出支援：

- `.npz`：保存 `signal`、二維 `imfs`、`residue` 和分解參數，適合後續 Python／模型使用。
- `.csv`：每列包含 `signal`、`imf_1` 至 `imf_k`、`residue`，適合直接檢視。

`trials` 越高通常越穩定，但計算時間也越長。`noise_width` 是相對於原數列 peak-to-peak 範圍的高斯雜訊標準差；建議先使用預設值，再依驗證資料調整。

## 逐視窗因果 IMF 特徵（正式預測使用）

正式預測的 IMF 必須由每筆樣本的歷史 `X` 單獨分解。此程式讀取 `DataPreprocess/data/air_quality/samples/` 的原始 `air_quality_tensor_2025_{pm25,so2}_tau6_delta*.npz`，對每個 `(測站, window)` 只用該筆 `X` 的 `tau` 個時間點執行 EEMD。`delta=5` 的輸入視窗包含於 `delta=1`，所以兩種標籤跨度可共用按 `input_start_indices` 索引的 IMF 快取。

```powershell
python -m GenerateIMF.make_causal_imf_samples
```

預設 `tau=6`、`k=3`、`trials=20`、`noise_width=0.05`、`seed=42`。`k=3` 配合目前 AGSTN 模型介面；短視窗若不足三個 IMF，在後面補零。輸出檔案位於原始 `samples/` 資料夾：

- `imf_samples_pm25_tau6_k3.npz`
- `imf_samples_so2_tau6_k3.npz`

兩者的 `samples` 形狀均為 `(8754, 6, 3, 6)`，軸依序為 `(window, station, IMF, time)`。`original_imf_counts` 為每個視窗、測站實際分解出的數量，形狀 `(8754, 6)`；`imf_mask` 為 `(8754, 6, 3)`。檔內另有 `residue`、`imf_source_mode="causal_window"`、測站順序、完整時間軸、視窗起訖索引、EEMD 參數及來源樣本雜湊值。輸出只存一般數值陣列，使用 `np.load(..., allow_pickle=False)` 即可讀取。

選取 `delta=5` 標籤時，依原始 X/Y NPZ 的 `input_start_indices` 對齊；先檢查測項、`tau`、測站與完整時間戳一致，再確認對應的 `input_end_indices`。不要只按兩檔的陣列列號假設對齊。可用 `--measurement so2` 單獨重跑一個測項，`--k`、`--trials`、`--workers` 可調整；若要取代已存在的因果快取，加入 `--overwrite`。

這修正了 EEMD 分解時的未來資訊洩漏。原始 `X` 若在更早的補值步驟使用了未來觀測，該補值流程仍須另外檢查。

目前只保留上述因果快取。舊年度 IMF、年度切窗 NPZ 與對應的 IMF 圖已移除；原始觀測值與原始數列圖保留。年度處理的舊程式碼僅作歷史參考，不屬於目前資料流程。

## 繪製單一測站的逐視窗 EEMD 組圖

`plot_imfs.py` 從 `samples/imf_samples_*.npz` 選取指定測站、指定 window，並依 `input_start_indices` 從原始 `air_quality_tensor_*_delta1.npz` 取得相同的 `X`。一張圖依序顯示原始 `X`、檔案中儲存的 `k` 個 IMF 欄位及 residue。實際未分解出的 IMF 為補零欄位，會在圖上標示。讀取時會檢查 `imf_source_mode="causal_window"`、測項、`tau`、測站、時間軸及重建結果。以下指令都在本專案根目錄執行。

```powershell
python -m GenerateIMF.plot_imfs --measurement pm25 --station 美濃 --window 100
python -m GenerateIMF.plot_imfs --measurement so2 --station 58 --window 100
```

`--window` 是 IMF `samples` 的 **0 起算列號**；本專案現有的 `tau=6` 檔案可選 `0` 至 `8753`，其他檔案以各自的 window 數量為準。`--station` 可填測站名稱或 ID。預設圖片存於 `GenerateIMF/plots/window_imfs/{pm25,so2}/`。也可以指定 NPZ 與輸出位置：

```powershell
python -m GenerateIMF.plot_imfs `
  --imf-file .\DataPreprocess\data\air_quality\samples\imf_samples_pm25_tau6_k3.npz `
  --station 美濃 --window 100 `
  --output .\GenerateIMF\plots\my_window.png
```

例如 `tau=12` 的 IMF 和原始視窗放在另一個專案時，直接傳入兩個檔案的路徑；程式會從 IMF 檔的 `tau` 欄位讀取 `12`，不用另外指定 `--tau`：

```powershell
$sampleDir = 'D:\OtherProject\DataPreprocess\data\air_quality\samples'  # 改成實際路徑
python -m GenerateIMF.plot_imfs `
  --imf-file "${sampleDir}\imf_samples_pm25_tau12_k3.npz" `
  --original-file "${sampleDir}\air_quality_tensor_2025_pm25_tau12_delta1.npz" `
  --station 美濃 --window 100
```

SO2 則將兩個檔名中的 `pm25` 改為 `so2`，並改用要繪製的測站。若兩檔位於同一資料夾且只有一個符合測項與 `tau` 的 `delta1` 原始檔，可省略 `--original-file`。同一資料夾若有多種 `tau` 或 `k` 的 IMF 檔，使用 `--imf-file` 指定所需檔案。若要以 `delta=5` 的原始 `X` 檔對照，也可用 `--original-file` 指定；原始檔必須包含所選 window。`tau=12` 的 IMF 檔需由各筆 12 小時 `X` 分別分解，並含有 `imf_source_mode="causal_window"`。

## 繪製分解前的原始數列

另一支程式直接讀取 `DataPreprocess/data/air_quality/processed/` 中的 PM2.5、SO2 年度 NPZ，從 `values` 為每個測站繪製一張完整 8,760 小時折線圖；不讀取或疊加 IMF。圖片存至 `GenerateIMF/plots/PM25_Original/` 與 `GenerateIMF/plots/SO2_Original/`。

```powershell
python -m GenerateIMF.plot_original
```

也可指定單一測項與測站名稱（或測站 ID）：

```powershell
python -m GenerateIMF.plot_original --measurement so2 --station 美濃
```

## 測試

```powershell
python -m unittest discover -s .\GenerateIMF\tests -v
```

