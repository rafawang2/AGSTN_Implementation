# AGSTN 所需模塊

## 規格範圍與已確認設計

本文件定義兩個以單一 Sample 為單位的資料處理函數：`build_adjacency_matrices(X)` 與 `build_feature_tensor(IMF_all, X)`，以及它們所需的上游資料契約。函數的數學定義保留原稿，補齊實作與驗收細節。

- **用途已確認為正式未來預測**：建圖與 IMF 特徵只能使用預測起點當下已知的歷史觀測。
- **PM2.5 與 SO2 是兩個獨立資料集／實驗案例**，分別設定 `k`、標準化參數及模型，不沿測站或特徵軸混合成同一個案例。
- 本文件的兩個函數負責確定性的數值轉換。檔案讀取、時間對齊、IMF 分解、資料切分、標準化及 Batch 組裝由上游負責；可學習參數由模型模組負責。
- 本文件是待實作規格；本文列出的現有 NPZ 與資料產生程式已存在，正式因果 IMF 快取則另列為待完成項目。

## 資料處理函數

### 共用符號定義

本節以單一 Sample 為處理單位，不包含 Batch 維度。

| 符號 | 說明 |
| --- | --- |
| $N$ | 測站（節點）數量 |
| $\tau$ | Sample 的時間步數 |
| $k$ | 每個測站的 IMF 特徵數量；允許 $k=0$ 作為僅使用原始值的基準案例 |
| $T$ | 原始資料的完整時間步數；目前年度資料為 8,760 |
| $S$ | 有效輸入及標籤的樣本數；完整資料時 $S=T-\tau-\delta+1$ |
| $B$ | Batch 中的樣本數；兩個核心函數的介面均不含此維度 |
| $\delta$ | 預測輸入結束後的第幾個時間點；目前設定為 1、5 |
| $i,j$ | 測站索引，範圍為 $0,\ldots,N-1$ |
| $m$ | IMF 分量索引，範圍為 $0,\ldots,k-1$ |
| $t$ | 時間步索引，範圍為 $0,\ldots,\tau-1$ |

所有輸入與輸出皆使用 NumPy ndarray，並維持一致的測站、時間及 IMF 分量順序。函數不得就地修改輸入資料。

### 共用輸入、數值與記憶體契約

- 輸入必須是 `np.ndarray`，dtype 接受整數或實浮點數；布林、複數、字串與 object array 均拒絕。包含 NaN、Inf、維度不符、空的測站／時間軸時統一拋出 `ValueError`，錯誤訊息須指出參數及不符項目。
- 輸出固定為 `np.float32`、C-contiguous、可寫入的新陣列，不與輸入共享可變記憶體。運算或 dtype 轉換後若出現非有限值，須拋出 `ValueError`。
- Cosine Similarity 的中間運算採 `float64`；特徵組合後轉成 `float32`。驗收預設容許誤差為 `rtol=1e-5`、`atol=1e-6`。
- 函數不擬合標準化參數、不補觀測缺值、不重排資料。建圖使用原始單位的 `X`；模型特徵的標準化另由上游依訓練集統計量處理。
- 一般切片、轉置與非連續輸入陣列也必須支援。輸出由函數獨立配置，呼叫端修改輸出不得改變任何輸入。

### 1. 建立正規化鄰接矩陣序列

- 函數名稱：`build_adjacency_matrices(X)`
- 目的：根據各測站在同一 Sample 內的歷史觀測序列，建立以 Cosine Similarity 為邊權重的初始圖，並為每個時間步配置一份可獨立修改的正規化鄰接矩陣。

#### 輸入

- `X`：shape = $(N,\tau)$，二維數值陣列。
    - `X[i, :]` 表示第 $i$ 個測站的完整觀測序列。
    - `X[i, t]` 表示第 $i$ 個測站於時間步 $t$ 的觀測值。

#### 處理流程

1. 將每個測站視為一個節點，建立全連接候選圖，計算任意兩個不同測站的 Cosine Similarity：

   $$s_{ij}=\frac{X_{i,:}X_{j,:}^{\top}}{\|X_{i,:}\|_2\|X_{j,:}\|_2}$$

   若任一序列的 L2 norm 為 0，則將該相似度設為 0，避免除以 0。

   實作須先依每列的最大絕對值縮放，再計算 L2 norm，或採等價的穩定算法，避免極大／極小有限值在平方時溢位或下溢。全零列的縮放及正規化結果設為零；不可直接對零分母做除法。計算後將相似度截在 `[-1, 1]`，處理浮點誤差。

2. 建立原始鄰接矩陣 $A\in\mathbb{R}^{N\times N}$。本規格暫採非負權重策略，將負相似度截斷為 0，且先移除對角線權重：

   $$A_{ij}=\begin{cases}\max(0,s_{ij}),&i\ne j\\0,&i=j\end{cases}$$

   權重為 0 表示沒有有效連接，因此結果不一定是嚴格的全連接圖。

3. 加入 Self-loop：

   $$\hat A=A+I_N$$

   其中 $I_N$ 為 $N\times N$ 單位矩陣。此步驟使自環權重恰為 1。

4. 根據加入自環後的矩陣計算 Degree Matrix：

   $$\hat D_{ii}=\sum_{j=0}^{N-1}\hat A_{ij},\qquad \hat D_{ij}=0\quad(i\ne j)$$

5. 進行對稱正規化：

   $$\tilde A=\hat D^{-1/2}\hat A\hat D^{-1/2}$$

   等價的元素運算為：

   $$\tilde A_{ij}=\frac{\hat A_{ij}}{\sqrt{\hat D_{ii}\hat D_{jj}}}$$

6. 將 $\tilde A$ 複製 $\tau$ 份，沿時間維度堆疊：

   $$\tilde A_s=\operatorname{Stack}(\tilde A,\ldots,\tilde A)\in\mathbb{R}^{\tau\times N\times N}$$

   各時間步初始數值相同，但修改其中一個時間步的元素不得影響其他時間步。

#### 輸出

- `A_tilde_s`：shape = $(\tau,N,N)$，data_type = `np.ndarray`（浮點數）。
- `A_tilde_s[t, i, j]` 表示時間步 $t$ 的節點 $i$ 與節點 $j$ 之間的正規化邊權重。
- 輸出 dtype 固定為 `np.float32`。

#### 實作要求

- 建議以矩陣乘法計算所有節點間的相似度，不需雙層迴圈。
- 正規化可利用 broadcasting，無須實際建立完整對角矩陣。
- 建議使用 `np.repeat(A_tilde[None, :, :], tau, axis=0)` 複製矩陣；不得僅使用 `np.broadcast_to` 或重複引用同一可變矩陣。
- 此處建立的是靜態初始圖序列，而非由不同時間點各自估計的動態圖。
- 輸入必須是有限實數的二維陣列，且 $N,\tau>0$；不符時拋出 `ValueError`。
- `tau=1` 亦為合法輸入；時間長度的研究選擇由上游決定。
- 對角線的自環權重 1 是指正規化前的 $\hat A$；正規化後為 $\tilde A_{ii}=1/\hat D_{ii}$，通常不等於 1。
- 對稱正規化不保證每列加總等於 1，驗收不得誤用 row-stochastic 矩陣的條件。
- 輸出只取決於此 Sample 的歷史 `X`，不得讀取 `Y`、之後的時間點或其他 Sample。

### 2. 建立並整合時間特徵矩陣 P

- 函數名稱：`build_feature_tensor(IMF_all, X)`
- 目的：將單一 Sample 中各測站的原始觀測值與 IMF 分量沿特徵維度合併，建立所有時間步的特徵 Tensor $P$。
- 本函數整合原本建立 $P^t$ 與整合 $\tau$ 個 $P^t$ 的兩個函數，不再需要輸入單一時間索引 `t`。

#### 輸入

- `IMF_all`：shape = $(N,k,\tau)$。
    - `IMF_all[i]` 為第 $i$ 個測站的 IMF 矩陣，shape = $(k,\tau)$。
    - `IMF_all[i, m, t]` 為第 $i$ 個測站的第 $m$ 個 IMF 分量於時間步 $t$ 的數值。
- `X`：shape = $(N,\tau)$。
    - `X[i, t]` 為第 $i$ 個測站於時間步 $t$ 的原始觀測值。

#### 處理流程

1. 對任意時間步 $t$，擷取所有測站的 IMF 分量，形成時間特徵矩陣：

   $$IMF^t_{i,m}=IMF\_all[i,m,t]$$

   $$IMF^t\in\mathbb{R}^{N\times k}$$

   等價於 `IMF_all[:, :, t]`，無須逐一擷取各測站再轉置。

2. 擷取所有測站於時間步 $t$ 的原始觀測值，保留 Column Vector 維度：

   $$X^t=X[:,t:t+1]\in\mathbb{R}^{N\times1}$$

3. 沿特徵維度水平合併兩個矩陣：

   $$P^t=[X^t\;\|\;IMF^t]\in\mathbb{R}^{N\times(k+1)}$$

   第 $i$ 列為：

   $$P^t_{i,:}=[X_{i,t},IMF^t_{i,0},\ldots,IMF^t_{i,k-1}]$$

4. 對所有時間步執行上述操作，並依時間順序堆疊：

   $$P=\operatorname{Stack}(P^0,P^1,\ldots,P^{\tau-1})\in\mathbb{R}^{\tau\times N\times(k+1)}$$

#### 建議實作方式（向量化）

上述流程為數學定義，實際實作不需逐一迭代時間步：

```python
# (N, k, tau) -> (tau, N, k)
IMF_features = IMF_all.transpose(2, 0, 1)

# (N, tau) -> (tau, N, 1)
X_features = X.T[:, :, None]

# (tau, N, k + 1)
P = np.concatenate((X_features, IMF_features), axis=2)
return P
```

此段為核心運算示意，正式函數仍須加入下述輸入驗證。`np.concatenate` 會配置新的輸出陣列，不需額外對每個 $P^t$ 執行 `deepcopy`。

#### 輸出

- `P`：shape = $(\tau,N,k+1)$，data_type = `np.ndarray`（浮點數）。
- 輸出 dtype 固定為 `np.float32`。

| Axis | 大小 | 意義 |
| --- | --- | --- |
| 0 | $\tau$ | 時間維度 |
| 1 | $N$ | 空間／測站維度 |
| 2 | $k+1$ | 特徵維度 |

- `P[t]`：時間步 $t$ 的完整特徵矩陣 $P^t$。
- `P[t, i, 0]`：原始觀測值 `X[i, t]`。
- `P[t, i, m+1]`：IMF 分量 `IMF_all[i, m, t]`。

#### 實作要求

- `IMF_all` 必須為三維陣列，`X` 必須為二維陣列，且 $N,\tau>0$、$k\geq0$。
- 兩者的測站數量與時間步數必須一致。
- 測站及時間順序須由上游資料處理流程保證一致；僅檢查 shape 無法驗證語意對齊。
- 輸入須為有限實數；不符合條件時拋出 `ValueError`。
- 不得重新排序 IMF 分量，不得改變原始觀測值的特徵位置。
- $k=0$ 時，呼叫端傳入 `np.empty((N, 0, tau), dtype=np.float32)`；輸出為 `(tau, N, 1)`，且 `P[:, :, 0]` 等於轉成 `float32` 的 `X.T`。
- 各站不足 `k` 個的 IMF，由上游依固定順序在末尾補零。此函數保留補零值；`imf_mask` 由上游另行保存，不額外塞入 `P` 的特徵軸。
- 若上游對 IMF 做標準化，須在轉換後依遮罩將補零位置恢復為 0，避免把補零列轉成看似有效的訊號。
- 正式實作須明確執行 dtype 轉換並檢查有限值；上面的核心運算示意只展示特徵排列。

### 與模型／Batch 的交接

單一樣本提供 `(A_tilde_s, P, Y)`，形狀分別為 `(tau, N, N)`、`(tau, N, k+1)`、`(N, 1)`。`Y` 不輸入上述兩個函數。

| 資料 | 單一樣本 | Batch 組裝後 |
| --- | --- | --- |
| 原始觀測 `X` | `(N, tau)` | `(B, N, tau)` |
| IMF `IMF_all` | `(N, k, tau)` | `(B, N, k, tau)` |
| 初始圖 `A_tilde_s` | `(tau, N, N)` | `(B, tau, N, N)` |
| 特徵 `P` | `(tau, N, k+1)` | `(B, tau, N, k+1)` |
| 標籤 `Y` | `(N, 1)` | `(B, N, 1)` |

若模型框架需要不同排列或移除標籤最後一維，由 Dataset／模型介面明確轉換，兩個核心函數維持本表的單一樣本介面。

## 滑動視窗資料位置與讀取契約

目前專案根目錄：`D:\Personal\研究所\1151\DPM_STD_期末`。

### 產生程式與外部參數

| 項目 | 位置 |
| --- | --- |
| 原始 `(X, Y)` 滑動視窗程式 | [make_sliding_window_samples.py](../DataPreprocess/scripts/make_sliding_window_samples.py) |
| 原始視窗參數，含 `tau`、`delta`、`input`、`output_dir` | [sliding_window_config.json](../DataPreprocess/sliding_window_config.json) |
| 正式因果 IMF 快取程式 | [make_causal_imf_samples.py](../GenerateIMF/make_causal_imf_samples.py) |

### 已存在的輸出檔案

共同資料夾為 `D:\Personal\研究所\1151\DPM_STD_期末\DataPreprocess\data\air_quality\samples`。下表為 `tau=6` 的既有檔案，不代表更換參數後的固定大小。

| 資料集／用途 | 檔案 | 主要欄位形狀 |
| --- | --- | --- |
| PM2.5，`delta=1` 原始值與標籤 | [air_quality_tensor_2025_pm25_tau6_delta1.npz](../DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_pm25_tau6_delta1.npz) | `X=(8754,6,6)`、`Y=(8754,6,1)` |
| PM2.5，`delta=5` 原始值與標籤 | [air_quality_tensor_2025_pm25_tau6_delta5.npz](../DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_pm25_tau6_delta5.npz) | `X=(8750,6,6)`、`Y=(8750,6,1)` |
| SO2，`delta=1` 原始值與標籤 | [air_quality_tensor_2025_so2_tau6_delta1.npz](../DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_so2_tau6_delta1.npz) | `X=(8754,6,6)`、`Y=(8754,6,1)` |
| SO2，`delta=5` 原始值與標籤 | [air_quality_tensor_2025_so2_tau6_delta5.npz](../DataPreprocess/data/air_quality/samples/air_quality_tensor_2025_so2_tau6_delta5.npz) | `X=(8750,6,6)`、`Y=(8750,6,1)` |
| PM2.5，正式因果 IMF | [imf_samples_pm25_tau6_k3.npz](../DataPreprocess/data/air_quality/samples/imf_samples_pm25_tau6_k3.npz) | `samples=(8754,6,3,6)` |
| SO2，正式因果 IMF | [imf_samples_so2_tau6_k3.npz](../DataPreprocess/data/air_quality/samples/imf_samples_so2_tau6_k3.npz) | `samples=(8754,6,3,6)` |

原始檔中的 `samples` 為 `(S,)` object array，每筆為實際的 `(X, Y)` tuple，取用此欄位需 `allow_pickle=True`。原始檔另存一般數值欄位 `X`、`Y`，可使用 `allow_pickle=False` 直接讀取，再組成 `(X[i], Y[i])`。IMF 檔中的 `samples` 則為一般四維數值陣列，使用 `allow_pickle=False`。

目前站序為 `47 美濃、50 鳳山、51 大寮、52 林園、53 楠梓、58 小港`。載入時仍須以 NPZ 的 `station_ids` 為準，不能由檔名排序推斷站序。

目前因果快取的 `k=3`。PM2.5 每個視窗／測站實際有 0–2 個 IMF，SO2 為 0–1 個；不足三個的分量在末尾補零。`original_imf_counts` 為 `(8754,N)`，`imf_mask` 為 `(8754,N,3)`；舊年度 IMF 與其遮罩不再保留。

### 必要對齊檢查

對原始樣本索引 `q`，輸入起點為 `s = input_start_indices[q]`、預測起點為 `r=s+tau-1`，標籤位於 `r+delta`。現有正式因果快取由 `delta=1` 的全部原始 X 樣本產生，共 8,754 個視窗；`delta=5` 的 8,750 筆可按起點對齊。只保留目前的因果快取，舊年度 IMF 切窗檔已移除。

載入器須檢查：

1. 兩個檔案的 `measurement_code`、`tau`、`station_ids` 及完整 `timestamps` 一致。
2. 在 IMF 檔的 `input_start_indices` 中找到恰等於 `s` 的唯一視窗，並檢查其結束索引為 `s+tau-1`。不得只依兩檔的樣本總數截斷，或假定任意快取的陣列索引必然等於時間索引。
3. `target_indices[q] == s+tau+delta-1`，且目標仍在完整時間軸範圍內。
4. 取出的 `X.shape=(N,tau)`、`Y.shape=(N,1)`、`IMF_all.shape=(N,k,tau)`，數值均有限。
5. 正式預測須額外通過下一節的因果來源檢查；shape 和時間戳記一致本身不能證明沒有未來資訊。

正式因果快取的資料位置與對齊範例：

```python
from pathlib import Path
import numpy as np

root = Path(r"D:\Personal\研究所\1151\DPM_STD_期末")
sample_dir = root / "DataPreprocess/data/air_quality/samples"
xy_path = sample_dir / "air_quality_tensor_2025_pm25_tau6_delta5.npz"
imf_path = sample_dir / "imf_samples_pm25_tau6_k3.npz"

with np.load(xy_path, allow_pickle=False) as xy, np.load(imf_path, allow_pickle=False) as imf:
    assert imf["imf_source_mode"].item() == "causal_window"
    assert int(imf["decomposition_history_steps"]) == int(xy["tau"])
    assert int(imf["k"]) == 3
    assert xy["measurement_code"].item() == imf["measurement_code"].item()
    assert int(xy["tau"]) == int(imf["tau"])
    np.testing.assert_array_equal(xy["station_ids"], imf["station_ids"])
    np.testing.assert_array_equal(xy["timestamps"], imf["timestamps"])

    q = 0
    s = int(xy["input_start_indices"][q])
    matches = np.flatnonzero(imf["input_start_indices"] == s)
    assert len(matches) == 1
    j = int(matches[0])
    tau, delta = int(xy["tau"]), int(xy["delta"])
    assert int(imf["input_end_indices"][j]) == s + tau - 1
    assert int(xy["target_indices"][q]) == s + tau + delta - 1

    X = xy["X"][q].copy()                    # (6, 6)
    Y = xy["Y"][q].copy()                    # (6, 1)
    IMF_all = imf["samples"][j].copy()       # (6, 3, 6)

# 核心函數實作後，介面為：
# A_tilde_s = build_adjacency_matrices(X)     # (6, 6, 6)
# P = build_feature_tensor(IMF_all, X)       # (6, 6, 4)
```

## 正式預測的上游必要規格

### 因果 IMF 的產生與來源辨識

使用者已確認本需求以正式未來預測為準。舊版先分解完整年度序列再切片，可能使較晚觀測影響較早的特徵；相關年度 IMF 資料已移除，目前僅保留逐視窗分解的因果快取。

第一版正式流程採明確可驗證的分解範圍：對每一個原始樣本的 `X`，逐站以 `X[i, :]` 的這 `tau` 點獨立執行 EEMD，固定輸出前 `k` 個 IMF，不足補零；`k=0` 時略過分解。若未來需要比 `tau` 更長的已知歷史，須另行增加分解歷史長度參數並更新樣本契約。

- `k` 為每個資料集明確設定的模型特徵數，不從全年、驗證或測試資料的分解數量自動推得。固定 `k` 的不足分量在末尾補零。
- 可事先設定 `k` 的候選值，依訓練／驗證結果選定；測試集不得參與選擇。
- `tau=6` 的短視窗可能無法得到與年度分解相同數量的有效 IMF；實際分量數與選定 `k` 應分開記錄。
- 亂數種子須固定且可重現，並與資料集、測站、視窗起點及分解設定一起記錄；相同歷史輸入及設定應產生相同輸出。
- 正式 IMF 快取需保存 `imf_source_mode="causal_window"`、`decomposition_history_steps=tau`、`k`、`tau`、`trials`、`noise_width`、`seed`、來源檔案、測站順序與時間索引。
- 同一正式快取中的有效 IMF 數可能隨視窗改變，故 `original_imf_counts` 應為 `(num_windows,N)`、`imf_mask` 應為 `(num_windows,N,k)`；既有年度檔的遮罩則只有 `(N,k)`，兩種契約須區分。
- 正式載入器遇到沒有 `imf_source_mode`、來源為 `full_series` 或無法證明分解範圍的檔案時，須拒絕將其作為正式 IMF 特徵。舊年度檔已移除；檔名本身不作為因果性證據。
- 正式檔名為 `imf_samples_pm25_tau6_k<K>.npz`、`imf_samples_so2_tau6_k<K>.npz`，位於同一 samples 資料夾。現有檔案使用 `k=3`、`trials=20`，按各原始樣本 X 視窗逐站產生。

### 資料切分與其他前處理

- 每個測項按目標時間先後劃分訓練／驗證／測試，記錄時間邊界；避免隨機切分高度重疊的滑動視窗。
- 驗證／測試的輸入可引用預測起點以前的已知歷史；任何超參數選擇、標準化擬合或模型訓練皆不得使用測試集資訊。
- 標準化參數只由訓練集擬合，再套用到驗證／測試。每個測項的統計量與 `k` 設定分別保存。
- 觀測補值與異常判定也必須符合預測時點可得性。現有前處理的雙向時間線性插值可能引用預測起點以後的端點；異常判定使用整段資料的 median／MAD 及前後鄰值，也可能引入未來資訊。正式實驗須改用在該起點可得的統計量與觀測，並保存方法及補值／異常遮罩。
- 若缺值無法以已知歷史處理，須由上游明確決定略過該視窗或採用帶缺值遮罩的另一種模型介面；本文件兩個函數維持有限實數輸入契約。略過視窗時保留真實時間索引，不得將其後視窗向前重新編號為時間位置。
- 建圖使用的原始 `X`、用於 EEMD 的歷史及標籤 `Y` 的時間範圍必須能由索引重建，不得因刪除缺值而壓縮時間軸。

## 驗收條件

- 鄰接矩陣序列 shape 為 $(\tau,N,N)$，數值有限、非負且每個矩陣近似對稱。
- 所有時間步的初始鄰接矩陣數值相同；修改任一時間步不得改變其他時間步。
- 全零測站序列不會造成 NaN 或 Inf；孤立節點加入自環後仍可正規化。
- 特徵 Tensor shape 為 $(\tau,N,k+1)$。
- `P[:, :, 0]` 與 `X.T` 數值一致（允許浮點轉換誤差）。
- `P[:, :, 1:]` 與 `IMF_all.transpose(2, 0, 1)` 數值一致（允許浮點轉換誤差）。
- 兩個函數均不修改輸入資料。
- 兩個輸出均為可寫入、C-contiguous 的 `float32`，且與輸入不共享記憶體。
- `k=0`、`N=1`、`tau=1` 與非連續輸入切片皆符合相同介面。
- 軸順序測試至少包含 `N=2, k=3, tau=4` 等不相等維度，避免只測目前 `N=tau=6` 而漏掉錯誤轉置。
- 非數值／布林／複數 dtype、NaN、Inf、錯誤維度及不一致的 `N`／`tau` 都有明確的 `ValueError`。

### 可計算的數值案例

| 案例 | 預期結果 |
| --- | --- |
| `X=[[1,2],[2,4]]` | 每一時間步的正規化矩陣為 `[[0.5,0.5],[0.5,0.5]]` |
| `X=[[1,0],[-1,0]]` | 負相關被截為零，每一時間步為 `I_2` |
| `X=[[0,0],[1,2]]` | 零向量與其他節點沒有有效連接，每一時間步為 `I_2` |
| 全零 `X` | 每一時間步為 `I_N`，不出現 NaN／Inf |
| 單站 `X` | 每一時間步為 `[[1.0]]` |
| `X=[[10,20],[30,40]]`，`IMF_all=[[[1,2]],[[3,4]]]` | `P[0]=[[10,1],[30,3]]`、`P[1]=[[20,2],[40,4]]` |
| `IMF_all.shape=(N,0,tau)` | `P.shape=(tau,N,1)`，唯一特徵為 `X.T` |

### 上游資料與因果性驗收

- 實際載入兩個獨立資料集，檢查測站順序、時間戳記、原始樣本起點與 IMF 視窗起點一致；測項不符或找不到唯一對應視窗時拒絕載入。
- 驗證 `imf_mask=False` 的位置是零，且輸入函數前後遮罩及有效值均不被改動。
- **未來擾動測試**：固定預測起點以前的資料、分解設定及已擬合的訓練集統計量，只修改該起點以後的原始觀測；重新生成正式特徵後，此起點的 `A_tilde_s` 與 `P` 必須不變。允許未來的 `Y` 隨修改而改變。
- **未來追加測試**：保持既有前處理設定及已擬合統計量不變，對原始序列追加未來資料，先前同一預測起點的正式特徵必須不變。
- 檢查標準化擬合僅讀取訓練集，驗證／測試使用同一組已保存參數。

## 備註與待確認事項

- 本規格依據目前提供的 AGSTN 模塊需求整理，未核對原始論文或官方實作。負相似度截斷及自環權重為 1 是暫定設計，若原論文另有定義，應以研究所採用的設計為準。
- 若需保留負相似度，須另外定義適用於 signed graph 的正規化方式，不應直接沿用可能產生非正 degree 的公式。
- 正式用途及因果性要求已確認；仍須依上游必要規格另行產生因果 IMF，並檢查補值來源，才能將目前的資料流程用於正式預測評估。
- IMF 分解與 IMF 分量數量對齊由上游流程負責，不屬於本節兩個函數的職責。
- 本規格足以界定兩個前處理函數的實作。完整 AGSTN 模型另需定義 GCN 層數／特徵寬度、時序分支、attention、輸出層、loss、資料切分邊界與評估指標；這些未在本文件替使用者作研究設計決定。
