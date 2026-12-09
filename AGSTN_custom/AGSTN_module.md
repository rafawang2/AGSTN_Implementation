# AGSTN 模型設計與實作規格

> 目標：以 PyTorch 實作 AGSTN，保留原需求的 CNN-based、LSTM-based、Attention-adjust 三部分。此文件以 2024 期刊論文架構為目標，並參考作者公開的 ICDM 2020 程式碼；兩者不一致或未交代處列為實作假設，而非宣稱原作者設定。

> 前處理介面：以 `AGSTN_函數需求.md` 為資料契約來源）。模型直接使用其中定義的兩個 NumPy 函數，不在模型內重複實作建圖或 IMF 特徵組合。

## 0. 任務定義與張量規約

目前第一版設定：`k=3`，不足三個 IMF 在末尾補零；`X`、IMF、`Y` 使用原始量綱，不做資料標準化。資料檔統一為 `imf_samples_{pm25,so2}_tau6_k3.npz`，只保留 `causal_window` 快取，模型的 P 特徵數為 4。

### 0.1 預測任務

給定截至時間 $t$ 的 $\tau$ 個歷史時間點，預測固定提前量 $\Delta$ 的所有測站觀測值：

$$X=[X^{t-\tau+1},\ldots,X^t]\in\mathbb R^{N\times\tau},\qquad Y=X^{t+\Delta}\in\mathbb R^{N\times1}.$$

預設 $\Delta=1$，目前資料規格支援 `delta=1`、`delta=5`；$\Delta$ 與資料前處理的 `delta` 為同一參數，須與載入資料一致。其他正整數須先產生對應樣本。這是固定提前量的單次輸出，不等同一次輸出未來所有 $H$ 個時間點。時間索引 $j=0,\ldots,\tau-1$，實際時間 $t_j=t-\tau+1+j$，測站順序在所有樣本中一致。

| 符號 | 意義 |
|---|---|
| B | Batch size |
| N | 測站數量 |
| τ | 歷史時間步數 |
| k | 使用的 IMF 分量數量 |
| F | 第一層 GCN hidden size |
| b | 第二層 GCN 輸出維度，固定為 1 |
| q | 1D CNN kernel size |
| D_r | LSTM hidden size |
| Δ | 預測提前量 |

### 0.2 統一資料格式（batch-first）

單筆資料 `X_raw` 為原始量綱的 `(N, tau)`，`X` 為送入模型的觀測值（若未標準化則等於 `X_raw`）。兩個前處理函數以單一 Sample 的 NumPy ndarray 為輸入；Dataset 將所需資料轉成 PyTorch tensor，DataLoader 再堆疊 batch 維度。不在各模組內任意 squeeze batch 或 node 軸。

| 張量 | 單筆 shape | 批次 shape | 軸順序 |
|---|---|---|---|
| X_raw（建圖用，原始量綱） | `(N, tau)` | `(B, N, tau)` | batch, node, time |
| X | `(N, tau)` | `(B, N, tau)` | batch, node, time |
| IMF_all | `(N, k, tau)` | `(B, N, k, tau)` | batch, node, IMF, time |
| A_norm（即函數輸出 A_tilde_s） | `(tau, N, N)` | `(B, tau, N, N)` | batch, time, node, node |
| P | `(tau, N, k+1)` | `(B, tau, N, k+1)` | batch, time, node, feature |
| H | `(N, tau)` | `(B, N, tau)` | batch, node, time |
| c_hat, r_hat, a, X_ens, X_hat, Y | `(N, 1)` | `(B, N, 1)` | batch, node, output |

前處理函數輸出固定為 `np.float32`；Dataset 輸出為 `torch.float32`，模型與批次張量使用相同 device。`X_raw`、`IMF_all` 為上游資料，不必隨 batch 傳入模型。所有 X、IMF、圖與標籤須以相同測站順序排列。所有中間值應為有限值。

## 1. 前置資料處理

### 1.1 建圖：`build_adjacency_matrices(X)`

直接調用 `AGSTN_函數需求.md` 定義的函數：

```python
A_norm = build_adjacency_matrices(X_raw)  # np.ndarray, (tau, N, N)
```

- 輸入為原始量綱的 `X_raw: (N, tau)`，不得改用標準化後的 `X` 建圖。
- 函數已負責 cosine similarity、零向量處理、負權重截斷、加入一次 self-loop、對稱正規化，以及將圖獨立複製至各時間步。
- 函數輸出的 `A_tilde_s` 在本文件統一命名為 `A_norm`；模型直接使用，不再加入自環或重新正規化。
- 這是窗口級初始圖序列：同一樣本的各時間步初始圖相同，不同樣本的圖可不同。各時間步獨立的 GCN 仍可產生不同 embedding。

### 1.2 IMF 特徵：`build_feature_tensor(IMF_all, X)`

直接調用同一份函數需求文件定義的特徵組合函數：

```python
P_raw = build_feature_tensor(IMF_all, X_raw)  # np.ndarray, (tau, N, k+1)
```

- 輸入 `IMF_all: (N, k, tau)`、`X_raw: (N, tau)`；注意 IMF 軸在時間軸之前。
- 輸出 `P_raw: (tau, N, k+1)`；`P_raw[j, i, 0] = X_raw[i, j]`，`P_raw[j, i, m+1] = IMF_all[i, m, j]`（允許 float32 轉換誤差）。
- IMF 分解、截斷、補零及 `imf_mask` 由上游負責；此函數只合併特徵，不執行 EEMD 或標準化。`k=0` 時傳入 `(N, 0, tau)` 的空 IMF 陣列。
- 正式預測使用符合函數需求文件之 `causal_window` 快取：每個 Sample、每個測站以其歷史 `tau` 點獨立執行 EEMD。不得使用先分解整年再切窗的年度 IMF 作為正式預測特徵。較長分解窗口屬於另行擴充的資料契約。

### 1.3 取得並對齊單一 Sample

資料來源、NPZ 欄位及讀取檢查沿用 `AGSTN_函數需求.md` 的「滑動視窗資料位置與讀取契約」及「正式預測的上游必要規格」，不在模型內重新定義資料格式。

- 依測項（PM2.5 或 SO2）、`tau`、`delta` 選擇原始 `(X, Y)` NPZ，以及同測項、同 `tau`、指定 `k` 的正式因果 IMF 快取（`k=0` 不需要 IMF 檔）。兩個測項分開訓練與評估。
- 以 `measurement_code`、`tau`、`station_ids`、`timestamps` 確認一致；使用 `input_start_indices` 尋找唯一對應的 IMF 窗口，檢查 `input_end_indices`、`target_indices`，不得直接假定兩個檔案的陣列索引相同。
- 取得 `X_raw: (N, tau)`、`IMF_all: (N, k, tau)`、`Y_raw: (N, 1)` 及對應的 `imf_mask`；確認來源、形狀、數值及時間對齊。模型的 `N`、`tau`、`num_imfs` 須與所選資料設定一致。
- 依函數需求文件，正式特徵使用 `imf_source_mode="causal_window"` 的逐視窗快取；舊年度 IMF 已移除。若指定的因果快取不存在或無法對齊，應明確報錯，或採明確設定的 `k=0` 基準實驗，不能默默改用年度檔。

## 2. Part 1 — CNN-based

### 2.1 GCN module

每個歷史時間位置配置獨立的兩層 GCN，時間位置之間不共享參數，但同一位置的 GCN 在各批次樣本與測站間共享。使用 `nn.ModuleList` 在 `__init__` 註冊所有模組，不可在 forward 動態建立，也不可使用 `[gcn] * tau`（會共享同一物件）。

令 $j$ 表示歷史位置：

$$H_j^{(1)}=\operatorname{ReLU}(\tilde A^{t_j}P^{t_j}W_{1,j}),\qquad W_{1,j}\in\mathbb R^{(k+1)\times F}.$$

$$H_j^{(2)}=\operatorname{ReLU}(\tilde A^{t_j}H_j^{(1)}W_{2,j}),\qquad W_{2,j}\in\mathbb R^{F\times1}.$$

| 運算 | Batch shape |
|---|---|
| P[:, j] | `(B, N, k+1)` |
| A_norm[:, j] | `(B, N, N)` |
| 第一層 | `(B, N, F)` |
| 第二層 | `(B, N, 1)` |
| `torch.cat(outputs, dim=-1)` | `(B, N, tau)` |

公式對應 `relu(linear(A @ features))`，baseline 不含 bias（貼近需求文件的公式）。F 設為可調整超參數，預設保留原需求的 F=N，也可驗證 16/32/64。兩層無 bias 的總參數量為 $\tau F(k+2)$。GCN 模組不限定 B。

注意：作者 ICDM 2020 程式使用 identity 與 normalized adjacency 兩種 filter，拼接 `[P, A_norm @ P]` 後做線性轉換，且公開 training.py 多數時間位置為兩層、第一位置為三層，未明確指定 activation。此處保留你的兩層標準 GCN 需求，不默默混用；若需比對官方程式，可另外增加 `gcn_mode='identity_concat'`，每層輸入權重維度變為 `(2*in_features, out_features)`。

### 2.2 STC embedding → 1D Conv → Average Pooling

每個測站的 row 為長度 tau 的時間序列。baseline 對每個測站分別執行時間卷積，**共用**同一組 CNN 參數，不在相鄰測站間滑動卷積 kernel。若要每個測站不同 kernel，另設變體（例如 groups=N）。

- `H.reshape(B*N, 1, tau)`，將測站當作獨立序列。
- `nn.Conv1d(1, 1, kernel_size=q, stride=1, padding=0, bias=True)`，預設 q=3，要求 tau>=q。
- 輸出 `(B*N, 1, tau-q+1)`，baseline 不額外加 activation（實作假設）。
- `nn.AdaptiveAvgPool1d(1)` 沿時間軸做全域平均，輸出 `(B*N, 1, 1)`。
- `.reshape(B, N, 1)` 得到 `c_hat`。

此方案是明確的 temporal-only 1D CNN。作者舊版 training.py 實際使用 Conv2D 與 AveragePooling2D，不能視為完全相同的卷積實作。

## 3. Part 2 — LSTM-based

採所有測站共同輸入單一 multivariate LSTM，而非 N 個獨立 LSTM（與作者舊版程式的 LSTM 輸入方式一致）。

- 輸入 X `(B, N, tau)` → `X.transpose(1, 2)` `(B, tau, N)`。
- `nn.LSTM(input_size=N, hidden_size=D_r, num_layers=1, batch_first=True, bidirectional=False)`；預設 D_r=N（舊版程式設定，可調）。
- LSTM output `(B, tau, D_r)`，取 `output[:, -1, :]` 得 `(B, D_r)`。
- `nn.Linear(D_r, N)` → `(B, N)` → `.unsqueeze(-1)` 得 `(B, N, 1)` 的 `r_hat`。
- 每筆窗口使用獨立的初始 hidden/cell state（預設零），不跨不相關 batch 傳遞 state。

## 4. Part 3 — Ensemble & Attention-adjust

### 4.1 Ensemble Prediction

原論文取平均而非相加：

$$\hat X_{ens}=\frac{\hat r+\hat c}{2}\in\mathbb R^{N\times1}.$$

批次 shape `(B, N, 1)`。兩個分支皆預測相同目標、使用相同尺度；融合前不進行單獨的 inverse normalization。

### 4.2 Attention-adjust

修正原論文公式 (7) 的維度，與作者公開 `timeattention` 的時間軸線性映射等價：

$$w_a\in\mathbb R^{\tau\times1},\qquad a=\sigma(Xw_a)\in\mathbb R^{N\times1}.$$

`nn.Linear(tau, 1, bias=False)`，對所有測站共享權重。注意 PyTorch 的 weight 儲存 shape 為 `(1, tau)`，forward 內等價於乘上其轉置。sigmoid 不改變 shape；不是沿測站做 softmax，也不要求權重總和為 1。

$$\hat X=a\odot\hat X_{ens}.$$

所有張量均為 `(B, N, 1)`，嚴禁依靠錯誤 broadcasting 產生 `(B, N, N)`。不額外加最終 activation。sigmoid 門控只能縮小融合結果的絕對值，這是保留原始設計的選擇。

## 5. 建議介面與資料流

### 5.1 Dataset 呼叫前處理函數

建議由 Dataset（或建立 Dataset 前的快取流程）負責呼叫兩個函數，而非在 `AGSTN.forward()` 中呼叫 NumPy 函數。下列為單一樣本轉換的介面示意；兩個函數須從實際實作的 Python 模組 import，函數需求文件未指定模組檔名，故此處不假設 import 路徑。

```python
import numpy as np
import torch

# X_raw、IMF_all、Y_raw 已由上游載入並完成對齊與因果來源檢查
# X_raw: (N, tau), IMF_all: (N, k, tau), Y_raw: (N, 1)
A_norm = build_adjacency_matrices(X_raw)       # (tau, N, N)
P_raw = build_feature_tensor(IMF_all, X_raw)  # (tau, N, k+1)

# 以下為未使用標準化的示意；若啟用標準化，先依下方規則轉換 P、Y。
P = P_raw
Y = Y_raw
X = np.ascontiguousarray(P[:, :, 0].T)        # (N, tau)

# Dataset.__getitem__ 回傳單一樣本，不自行增加 batch 維度
sample = (
    torch.as_tensor(X, dtype=torch.float32),
    torch.as_tensor(A_norm, dtype=torch.float32),
    torch.as_tensor(P, dtype=torch.float32),
    torch.as_tensor(Y, dtype=torch.float32),
)
```

若啟用標準化，由上游使用僅在訓練集擬合的 scaler 轉換 `P_raw` 與 `Y_raw`，並保持 `P` 的軸順序；`P[:, :, 0]` 與 `Y` 使用相同觀測值尺度（各測站若有獨立 scaler，亦須一一對應）。IMF 特徵可使用獨立 scaler，轉換後按 `imf_mask` 恢復補零值為 0。`X` 從轉換後的 `P[:, :, 0].T` 取得，確保 CNN、LSTM 與 Attention 使用同一份觀測值。`A_norm` 不受標準化影響。

兩個核心函數只需對每個 Sample 呼叫一次即可；可依記憶體需求預先快取，或在 `Dataset.__getitem__` 按需運算。若快取標準化後的特徵，須綁定對應的資料切分與 scaler 設定。禁止直接把整個 batch 傳入這兩個單樣本函數。

### 5.2 DataLoader 與模型介面

Dataset 回傳 `(X, A_norm, P, Y)`，而非只有 `(A_tilde_s, P, Y)`；額外的 `X` 供 LSTM 與 Attention-adjust 使用。DataLoader 以預設 collate 沿新 batch 軸堆疊。

```python
from torch.utils.data import DataLoader

# train_dataset 為已依目標時間切分且符合上述回傳契約的 Dataset
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

for X, A_norm, P, Y in train_loader:
    X = X.to(device)             # (B, N, tau)
    A_norm = A_norm.to(device)   # (B, tau, N, N)
    P = P.to(device)             # (B, tau, N, k+1)
    Y = Y.to(device)             # (B, N, 1)

    X_hat = model(X, A_norm, P)  # (B, N, 1)
    loss = loss_fn(X_hat, Y)
    # optimizer.zero_grad(), loss.backward(), optimizer.step() 由訓練流程負責
```

`train_dataset`、`model`、`device`、`loss_fn` 由上游訓練程式建立；此段只展示資料交接，不是完整訓練程式。驗證／測試 DataLoader 不需 shuffle。

```python
# Model modules (batch-first)
GCNBlock.forward(A, P)            # -> (B, N, 1), 單一時間位置
MultiGraphGCN.forward(A, P)       # -> (B, N, tau)
CNNBranch.forward(A, P)           # -> (B, N, 1)
LSTMBranch.forward(X)             # -> (B, N, 1)
AttentionAdjust.forward(X, X_ens) # -> (B, N, 1)
AGSTN.forward(X, A, P)            # -> (B, N, 1), A 即 A_norm
```

```python
# AGSTN.forward conceptual implementation
c_hat = self.cnn_branch(A, P)
r_hat = self.lstm_branch(X)
X_ens = (c_hat + r_hat) / 2
return self.attention_adjust(X, X_ens)
```

建議 `AGSTN(num_nodes, tau, num_imfs=3, gcn_hidden_dim=None, lstm_hidden_dim=None, cnn_kernel_size=3)`；None 時兩種 hidden dimension 均使用 N。模型 forward 只接受已建好圖與特徵的 tensor，不讀取 NPZ、不執行 EEMD、不依賴外部全域變數，也不接受 `Y` 作為輸入。若需要診斷，可另提供回傳中間結果的方式。

## 6. 訓練與驗證建議

- 按時間順序切分 70% / 10% / 20%（依標籤時間歸屬）；不能隨機切分重疊窗口。驗證與測試窗口可使用當時已知的較早歷史，但不能含預測目標。訓練窗口可在切分完成後 shuffle。
- 所有 scaler 僅以訓練資料 fit，驗證/測試使用同一組參數。建圖固定使用原始量綱 `X_raw`，模型特徵依第 5.1 節選擇是否標準化。缺失值處理不得使用預測起點以後的資料。評估時在原始量綱計算 MAE、RMSE。
- 建議 MSE loss、Adam、batch size 32、初始 LR 0.001；期刊實驗使用每 5 epochs 衰減 0.7、最多 200 epochs、early stopping patience 10。MSE/Adam 參考舊版程式。保存 validation loss 最佳權重及資料切分、scaler、隨機種子、超參數。
- 若一次預測所有未來 H 步，另定義 target `(B,N,H)` 並修改兩個輸出 head；attention `(B,N,1)` 可沿 H 廣播，但屬於此規格之外的延伸設計。

### 6.1 最低驗收測試

使用 B=2, N=5, tau=6, k=3, F=16, D_r=8, q=3：A=`(2,6,5,5)`、P=`(2,6,5,4)`、H=`(2,5,6)`、卷積中間結果=`(10,1,4)`、LSTM 最後時間步=`(2,8)`、所有輸出與 Y=`(2,5,1)`。

- 測試 B=1、N=1、N 不等於 tau、tau=q、k=0；tau<q 應清楚報錯。
- 用 `N=2, k=3, tau=4` 的樣本實際呼叫兩個前處理函數，確認 IMF 軸順序為 `(N, k, tau)`，`A_norm.shape=(4,2,2)`、`P.shape=(4,2,4)`，並以手算或 `P[:, :, 1:]` 與 `IMF_all.transpose(2,0,1)` 比對原始特徵。確認 Dataset／DataLoader 的 `(X, A_norm, P, Y)` 可直接交給模型及 loss，且 `X` 與 `P` 的觀測值特徵一致。
- 檢查所有 GCN 的參數物件獨立，且註冊在 `state_dict`。
- 檢查 attention 在 [0,1]，shape 與目標完全一致；預測輸出和 loss 為有限值。
- 執行一次 forward、MSE、backward、optimizer step，檢查所有應訓練參數的 gradient 存在且有限；不要求每次所有梯度都非零。
- 用極小資料集嘗試 overfit；確認圖對稱、自環與 degree 正規化正確；以手算小矩陣驗證 GCN 與 attention。
- 改動未來觀測值時，確認較早窗口的 X、A、P 不變（防止資料洩漏）。

## 7. 論文一致性與待確認事項

| 項目 | 此規格的決策 | 性質 |
|---|---|---|
| Ensemble | 兩分支平均 | 論文與公開程式支持 |
| Attention | 時間軸 Linear + sigmoid | 公開程式支持，修正公式維度 |
| LSTM | 全測站共同輸入，hidden 預設 N | 舊版程式支持 |
| GCN | 每個時間位置兩層、ReLU、F=N、b=1 | 保留原需求；F 可調；舊版程式細節不同 |
| 圖 | 同窗口 cosine 圖供所有時間位置使用 | 沿用原需求；非窗口內動態邊權重 |
| CNN | 共享 kernel 的 temporal-only Conv1d + 全域平均 | 明確化原需求；舊版 Conv2D 不等價 |
| IMF | 依函數需求文件的 causal_window、k 個、零補齊；不含 residual 為原模型規格假設 | 上游資料契約及工程假設，須記錄 |

來源：
- 2024 期刊論文：https://doi.org/10.1145/3635140
- 作者公開 ICDM 2020 repo：https://github.com/l852888/AGSTN
- Graph 與 attention：https://github.com/l852888/AGSTN/blob/master/model.py
- 訓練與架構：https://github.com/l852888/AGSTN/blob/master/training.py

限制：本文為設計規格，不是已執行的 PyTorch 程式；兩個前處理函數、Dataset 與正式因果 IMF 快取的實際可用性仍須在專案中驗證；未確認期刊版全部細節或作者未公開的資料前處理，因此不宣稱完全重現論文數值。
