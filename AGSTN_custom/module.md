# AGSTN 模型設計

## 模組分三部分CNN-based, LSTM-based, Attention-adjust
### Part1 - CNN-based - GCN module
原始資料變數名為"X"
所有測站的IMF合併資料變數為"IMF_all"
GCN的前置處理如下兩點:
1. 每個時間點建立一張圖: build_adjacency_matrices(X) 得到 $\tau$ 張圖 $\tilde{A^{t_j}}, 0 <= t_j <= \tau-1$
2. 每個時間點的IMF集成: build_feature_tensor(IMF_all, X) 得到 $\tau$ 個$P^{t_j}, 0 <= t_j <= \tau-1$ <br>

GCN模塊如下設計:
1. 對於每個時間步，皆有獨立的GCN模塊 (即 $\tau$ 個獨立的GCN模塊)，另第 $t_j$ 個時間點的GCN模塊為 $GCN_{t_j}$，第l層GCN為 $GCN^{(l)}_{t_j}$，每個模塊皆為兩層GCN組成

2. 對於每個GCN模塊的第一層$GCN^{(1)}_{t_j}$，公式為 $H^{(1)}_{t_j}=ReLU(\tilde{A^{t_j}}P^{t_j}W_1)\leftarrow\real^{N \times F}$ (F為未知變數，論文並無提及第一層F為多少，預設為N)，其中$W_1$為該層的可學習矩陣，shape = (k+1, F)。

3. 對於每個GCN模塊的第二層$GCN^{(2)}_{t_j}$，公式為 $H^{(2)}_{t_j}=ReLU(\tilde{A^{t_j}}H^{(1)}_{t_j}W_2)\leftarrow\real^{N \times b}$ ，其中$W_2$為該層的可學習矩陣，shape = (F, b)，$b$ 設置為 1。

4. 檢查輸出和合併成STC embedding: 對於每個模塊 $GCN_{t_j}$ ，應確保輸出皆為一個shape = (N, 1)之向量，暫時命名為$H_{t_j}$。然後將每個GCN模塊產生的向量按照時間軸合併成一個二維矩陣H, shape = (N, $\tau$)

### Part1 - CNN-based - 1d Conv & avg pooling
每個時間點的圖和經過各自的GCN模塊後，並合併成H，接著對於每個row皆進行獨立的1d Conv，最後再將Conv完的結果進行avg pooling。最終每個row做完後應會得到 $\hat{c}$, shape = (N, 1)

### Part2 - LSTM-based
設計如下，輸入為原始資料X，shape = (N, $\tau$)，直接經過LSTM層後再經過FC得到 $\hat{r}$，shape = (N, 1)。<br>
接著將 $\hat{r}$ 和 $\hat{c}$ 相加，得到 $\hat{X}_{ens}

### Part3 - Attention-adjust
1. 利用原始資料X，shape = (N, $\tau$)，經過attention層學習一個權重向量 $a$ ，shape = (N, 1)，公式為: $a = Sigmoid(W_a \cdot X^T), a\leftarrow\real^{1 \times N}, W_a\leftarrow\real^{1 \times \tau}$，其中$W_a$為可學習的參數，$X^T$為X的轉置矩陣
2. 得到 $a$ 後，對 $\hat{X}_{ens}$ 做element wise的相乘，公式為: <br>
    $ \hat{X} = a \odot \hat{X}_{ens}$

最終輸出即為 $\hat{X}$, shape = (N, 1)