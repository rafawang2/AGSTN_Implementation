# 透過學習注意力調整之圖時空網路預測都市感測值

**作者：** Yi-Ju Lu、Cheng-Te Li（臺灣國立成功大學）  
**期刊資訊：** *ACM Transactions on Spatial Algorithms and Systems*，第 10 卷第 1 期，文章 4，2024 年 1 月，22 頁。  
**DOI：** [10.1145/3635140](https://doi.org/10.1145/3635140)

> 翻譯說明：本文為使用者提供之論文的繁體中文翻譯稿。模型名稱、縮寫、數學符號、表格數值與參考文獻書目原則上保留原文形式；期刊頁首頁尾與版權法律文字不重複排版。圖表若原 PDF 僅提供圖說，以下保留並翻譯圖說。

## 摘要

在都市應用中，預測感測器數值所形成、具有時空關聯的時間序列非常重要，例如空氣污染警示、單車資源管理與智慧運輸系統。近年的研究利用圖神經網路（graph neural networks, GNN）更有效地學習感測器之間的空間與時間依賴關係；然而，這些方法無法建模感測器之間隨時間演變的時空關聯（spatio-temporal correlations, STC），而且需要預先定義圖結構。這些圖結構並非總是可取得，也不一定完全可靠；此外，現有方法通常一次只針對某一類感測資料。再者，不同感測器的時間序列波動形式各異，因此模型需要學習波動調節方式。

為了解決上述問題，我們提出一個新的 GNN 模型：注意力調整圖時空網路（Attention-adjusted Graph Spatio-Temporal Network, AGSTN）。AGSTN 利用多圖卷積搭配序列學習來學習隨時間演變的 STC，並透過所提出的注意力調整機制實現波動調節。在三種感測資料——空氣品質、單車需求與交通流量——上的實驗顯示，AGSTN 的表現優於現有最佳方法。

**CCS 概念：** 資訊系統 → 資料探勘；檢索模型與排序。  
**關鍵詞：** 圖神經網路、時空關聯、時間序列、注意力調整、都市運算。

## 1 前言

隨著感測器網路與物聯網技術發展，現代都市各地廣泛部署了感測器。為不同目的建立的感測器共同監測真實世界環境，並持續產生時間序列資料。感測器時間序列值通常同時具有空間與時間上的關聯。我們認為，都市感測器時間序列資料具有兩項特性：**時空關聯**與**序列效應**。例如，鄰近監測站的空氣品質數值可能因地形或風向而互相影響；沿著交通路線配置的感測器，其交通流量數值可能會依序上升或下降。此外，同一感測器的時間序列值也具有序列上的自相關。

空氣品質與交通流量感測器在下一個時間步的數值，會受到過去數個時間步數值的影響。預測具時空關聯的感測器數值，是各種都市應用中的重要任務。準確預測空氣品質能讓人們做好自我管理，避免戶外活動 [20]；精確預測單車需求則能改善資源配置與利用 [12]。此外，智慧運輸系統 [34] 也需要準確且可靠的交通流量預測。傳統統計模型（例如自我迴歸整合移動平均模型，Auto-Regressive Integrated Moving Average, ARIMA）與機器學習方法（例如支援向量迴歸）可以建模單一時間序列的序列效應；深度循環神經網路與卷積神經網路模型 [27, 33] 則能更有效地建模感測器之間的空間或時間關聯，因此提升預測效能。近年研究進一步致力於設計以圖神經網路（GNN）為基礎的模型 [13, 28]，同時建模感測器之間的空間與時間關聯 [2, 3, 7, 8, 14, 16, 17]，使效能更進一步提升。

然而，現有的都市感測值預測模型仍有若干限制與挑戰，以下說明既有研究的不足之處。

- **第一，時空關聯會隨時間演變。** 雖然已有研究建模感測器之間的時空關聯 [7, 8, 15]，但這類關聯的影響可能會隨時間改變。例如，會影響空氣污染物傳播方式的風向，在不同季節可能不同；平日與週末的車流量變化，也可能對交通流量數值產生不同影響。因此，有必要進一步建模隨時間演變的時空關聯。

- **第二，現有以 GNN 為基礎的模型需要預先定義的圖。** 目前的模型 [3, 6–8, 15, 17] 通常需要把道路網路、單車交通結構等預先定義的圖作為模型輸入。然而，假設所有類型的感測器都有預先定義的圖，或假設既有圖結構隨時可取得，並不實際。例如，空氣品質監測站之間通常沒有明確連線。此外，根據預先定義的圖來建模時空關聯，可能無法捕捉感測器之間潛在的隱藏相互影響。因此，一個有效且實用的模型應該能在不提供預先定義圖的情況下運作。

- **第三，現有模型往往只針對特定感測資料。** 例如，ST-GCN [30]、注意力式空間時間圖卷積網路（Attention Based Spatial-Temporal Graph Convolutional Networks, AST-GCN）[8] 與自適應圖卷積循環網路（Adaptive Graph Convolutional Recurrent Network, AGCRN）[2] 用於交通流量；時空多圖卷積網路（Spatiotemporal Multi-Graph Convolution Network, ST-MGCN）[7]、STG2Vec [15] 與 DSTSM [3] 用於單車需求；DeepAir [29] 與 AccuAir [20] 用於空氣品質。這些針對特定資料設計的模型雖然能處理不同都市感測器的預測，但我們希望開發一個通用模型，能對任何類型的感測資料進行時空預測。

- **第四，感測器時間序列值會隨時間波動。** 受到地形、人口，以及鄰近興趣點類型等因素影響，不同感測器的波動尺度、頻率與持續時間可能不同。如何進行感知波動的調節，使預測值符合實際，是重要但具挑戰性的問題。然而，既有研究都沒有考慮學習波動調節。我們希望只使用時間序列本身、不增加其他資料，自動學習波動調節方式。

我們製作表 1，從多個面向比較本文與若干相關研究。本文朝向更實際的設定：接受單變量時間序列作為輸入、開發通用的預測模型，並且不需要預先定義的圖。此外，我們也進一步建模感測器之間隨時間演變的時空關聯，並學習波動調節。

### 表 1　相關研究比較

| 方法 | 多變量輸入（MV） | 同時預測（SF） | 一般感測資料（GS） | 預先定義圖（PG） | STC 建模 | 波動調節（FM） |
|---|---:|---:|---:|---:|:---:|---:|
| GeoMAN [16] | ✓ |  | ✓ |  | T |  |
| DCRNN [14] |  | ✓ |  |  |  |  |
| STG2Vec [15] | ✓ |  |  | ✓ | S |  |
| DGCNN [6] | ✓ | ✓ |  | ✓ | T |  |
| ST-GCN [30] | ✓ | ✓ |  | ✓ | S |  |
| AST-GCN [8] | ✓ | ✓ |  | ✓ | S |  |
| ST-MGCN [7] |  | ✓ |  | ✓ | S |  |
| AGCRN [2] | ✓ | ✓ |  |  | T |  |
| DSTSM [3] | ✓ | ✓ |  | ✓ | T |  |
| GRAST [17] | ✓ | ✓ |  | ✓ | T |  |
| **AGSTN（本文）** |  | ✓ | ✓ |  | T | ✓ |

欄位說明如下：多變量輸入（MV）、所有感測器的同時預測（SF）、一般感測資料（GS）、預先定義的圖輸入（PG）、時空關聯（STC）建模，以及波動調節（FM）。在 STC 欄位中，「S」與「T」分別表示靜態（Static）與隨時間演變（Time-evolving）的 STC 建模。

給定已部署感測器過去的時間序列值，本文旨在預測下一個時間步的感測器數值。為了克服上述限制與挑戰，我們提出一個新的圖神經網路模型：**注意力調整圖時空網路（AGSTN）**。AGSTN 的核心概念有四個面向。第一，我們建立多個圖來描繪過去各時間步的時空關聯，並利用圖神經網路學習感測器的 STC 嵌入表示。AGSTN 不需要預先定義的圖結構即可進行表示學習。第二，我們對 STC 嵌入表示套用一維（1D）卷積神經網路，以學習隨時間演變的 STC 特徵。第三，我們從不同感測器的原始時間序列學習注意力權重，並對原始預測值進行注意力調整，使模型能進行感知波動調節，讓預測值落在每個感測器合理的範圍內。第四，我們利用內在模態函數（intrinsic mode functions, IMF），從原始時間序列產生額外特徵。

由實驗可得到以下觀察。第一，提出的 AGSTN 不僅能在單步預測，也能在多步預測都市感測值時超越現有最佳（state-of-the-art, SOTA）方法。此外，AGSTN 也能準確找出異常感測器，也就是數值最高的感測器。第二，AGSTN 可用於補齊缺失的感測資料，而且效能持續優於現有最佳方法。第三，透過定性分析可發現，AGSTN 的優勢在於能捕捉感測器時間序列中突然上升與下降的時刻及幅度，並產生更平滑的曲線。這項優勢來自所提出的注意力調整式波動調節。第四，AGSTN 在建模與預測高變異感測資料方面的表現更佳。

本文貢獻整理如下：

- 我們辨識出預測具時空關聯的都市感測值時所面臨的幾項關鍵問題，包括建模隨時間演變的時空關聯、不使用預先定義的圖結構、使模型適用於各種類型的感測資料，以及學習波動調節。
- 我們開發通用的圖神經網路模型 AGSTN，以處理上述關鍵問題。其新穎性在於：（a）結合圖神經網路與序列方法，以學習隨時間演變的 STC；（b）不需要預先定義的圖；以及（c）發明注意力調整機制，以實現波動調節。
- 在三種不同感測資料——空氣品質、單車需求與交通流量——上進行的大量實驗一致顯示，AGSTN 不僅具有較低誤差，也有較高的排序準確度，表現優於現有最佳模型。我們也以實驗驗證波動調節的有效性。

本文組織如下：第 2 節回顧相關研究；第 3 節說明問題；第 4 節介紹所提出 AGSTN 的技術細節；第 5 節報告實驗結果；第 6 節總結本文。

## 2 相關研究

### 都市時空預測

由於感測器部署在都市不同地理區域，且其狀態會隨時間演變（例如 PM2.5 與交通流量監測站），現有研究已發展出多種時空預測方法，用來建模感測器時間序列彼此之間的關聯方式。以自我迴歸為基礎的模型（例如 ARIMA）是預測感測器時間序列的典型方法，但無法建模空間關聯。Zheng 等人 [35] 提出一種以多模態資料融合為基礎的方法，有效建模時間與空間因素並產生空氣品質預測。Liu 等人 [18] 發展多任務、多視角學習方法，融合多個資料集，以建模感測器時間序列的時空關聯。

隨著深度序列學習技術發展 [23]，許多研究利用短期記憶（長短期記憶，Long Short-Term Memory, LSTM）、閘控循環單元（gated recurrent unit）與卷積神經網路，共同建模空間與時間依賴關係 [4, 5, 24, 32]。以注意力為基礎的模型在學習選取不同應用中有用的特徵與編碼器隱藏向量方面，已展現良好表現 [25, 31]。針對地理感測時間序列預測，有研究提出雙階段注意力式循環神經網路 [21]，在每個時間區間選取相關的驅動序列。多層次注意力網路 GeoMAN [16] 則進一步透過建模動態時空依賴關係，以及結合多個感測器讀值與跨領域資料集，改善預測效能。

### 以圖為基礎的神經網路模型

近年來，以 GNN 為基礎的模型 [13, 28] 已被研究並應用於不同領域，且展現良好表現。GNN 的力量在於能以不同圖結構描繪感測器之間的關係，並透過圖中鄰居學習每個感測器節點的特徵表示。Hsieh 等人 [10] 建立多來源時空圖，搭配以標籤傳播為基礎的隨機漫步，預測都市噪音。STG2Vec [15] 從異質空間時間圖學習感測器表示；該圖由動態單車轉移網路建構，用來預測共享單車需求。DGCNN [6] 利用道路網路中的路段建立動態圖卷積神經網路模型，以預測交通流量。

ST-MGCN [7] 利用地理近鄰、區域功能與交通連通性建立多個圖，以建模感測器之間的空間關聯，並套用圖卷積網路（GCN）[13] 預測叫車需求。ST-GCN [30] 與 AST-GCN [8] 將 GCN 套用於既有道路與交通網路，擷取感測器之間的時空模式，以預測交通流量。PM2.5-GNN [26] 從多種氣象領域資料集建立知識圖，並據此設計 GNN 進行空氣品質預測。雖然 GNN 需要某種圖結構來傳遞訊息並學習感測器的嵌入表示，但 AGCRN [2] 與 DSTSM [3] 不採用人工預先定義的圖，而是根據感測器特徵共同學習圖結構並產生節點嵌入。

### 簡短總結

上述模型雖已取得一定成功，但其中一些模型依賴多來源資料集來學習時空關聯，且需要針對每個感測器個別訓練。部分既有模型只適用於特定地理感測資料（例如空氣品質 PM2.5、交通流量、都市噪音與單車需求），無法泛化到不同感測資料。對於以 GNN 為基礎的方法，大多數既有研究需要預先定義的圖結構，才能學習並產生節點／感測器嵌入。此外，這些研究都沒有考慮不同感測器時間序列的波動差異（例如波動的尺度、頻率與持續時間）。

本文的目標是只利用時間序列資料，也就是不使用多來源資料集，來預測都市感測器數值。所提出的 AGSTN 並非針對特定資料設計，而能套用於不同地理感測資料。AGSTN 也不依賴預先定義的圖，並能處理時間序列的各種波動。

請注意，本文是在 ICDM 會議版本 [19] 的基礎上擴充而成。相較於會議版本，本文新增或擴充的部分如下：

- 我們新增表 1，以更清楚定位本文在都市感測值預測研究中的位置，並討論六個不同面向。此外，也在第 1 節與第 2 節加入並討論數篇近期研究。
- 會議版本只評估感測值的單步與多步預測；擴充版本在第 5.2 節新增缺失資料補齊實驗，也加入另一個現有最佳方法 AGCRN [2] 作為強力基準，並呈現與討論實驗結果。
- 我們新增第 5.3 節，以說明 AGSTN 模型的運作。此節包含兩部分：第一部分是「模型分析」，深入探討 AGSTN 各元件的表現；第二部分是「模型解釋」，用來理解 AGSTN 在感測時間序列的哪些位置表現較佳。
- 我們新增第 5.4 節，說明注意力調整機制如何產生波動調節效果。此節包含三部分：第一部分「注意力調整分析」，協助理解注意力調整如何影響預測感測值；第二部分「波動調節分析」，以量化方式檢驗注意力調整是否能調節具有不同變異程度的感測時間序列；第三部分「突然升降分析」，探討模型捕捉地理感測時間序列突然上升與下降的能力，並揭示波動調節的底層機制與效果。
- 我們新增第 5.5 節，研究不同 AGSTN 超參數如何影響不同類型資料集的表現，並分析三個超參數：第一是 GCN 層數；第二是建構 GCN 矩陣時的圖建構方法，並比較相似度式、距離式與學習式三種方法；第三是訓練時間步數與預測時間步數。

## 3 問題定義

令 $S$ 表示部署於某一地理區域內的所有感測器集合，令 $N=|S|$ 表示感測器數量。每個感測器 $s\in S$ 都對應一組觀測到的時間序列實數值，記為 $x_s$。我們假設時間序列資料以離散方式記錄，因此以 $x_s^t$ 表示時間 $t$ 的觀測值。同樣地，我們以 $X$ 與 $X^t\in\mathbb{R}^{1\times |S|}$ 分別表示所有感測器的時間序列值矩陣，以及它們在時間 $t$ 的數值矩陣。

### 短期感測值預測（SSVF）

給定所有感測器 $S$ 在前面 $\tau$ 個時間步觀測到的時間序列值，以矩陣

\[
[X^{t-\tau+1},X^{t-\tau+2},\ldots,X^t]
\]

表示，其中 $t$ 是目前時間步。短期感測值預測（Short-term Sensor Value Forecasting, SSVF）問題的目標，是將固定的前 $\tau$ 個時間步之所有感測器觀測值作為輸入，進行下一個時間步的時空預測。具體而言，我們希望學習函數

\[
f:\mathbb{R}^{N\times\tau}\rightarrow\mathbb{R}^{1\times N},
\]

將所有感測器前 $\tau$ 個觀測值映射到下一個時間步的預測值：

\[
f([X^{t-\tau+1},X^{t-\tau+2},\ldots,X^t])\rightarrow X^{t+\Delta}.
\tag{1}
\]

其中，$\Delta$ 是短期未來時間步的數量。在實驗中，我們會改變不同的 $\Delta$ 值（即 $\Delta=1$ 與 $\Delta>1$），也會改變訓練時間步數 $\tau$，以報告模型效能。

在 SSVF 問題中，因為我們以短期觀測值為目標，並希望進行細粒度的時間序列預測，因此空氣品質與單車需求資料的時間單位設為「小時」，交通資料的時間單位設為「5 分鐘」。我們將參數 $\tau$ 設為較小的整數（預設為 $\tau=6$）。換言之，我們使用過去 6 小時的空氣品質值與單車需求值進行預測，並使用過去 30 分鐘的交通流量值進行預測。

## 4 所提出的 AGSTN 模型

我們提出新的 AGSTN 模型來處理 SSVF 問題。AGSTN 的整體架構如圖 1 所示。AGSTN 包含五個部分。第一，我們利用 IMF 從原始時間序列產生額外特徵。第二，我們根據所建構的圖學習感測器之間的時空關聯，並加入多圖卷積網路（Multi-Graph Convolutional Network, M-GCN）層來達成此目標。第三，我們使用序列方法，分別從原始時間序列與 M-GCN 產生的特徵進行原始預測；其中分別使用循環神經網路與卷積神經網路，藉此建模感測器之間隨時間演變的時空關聯。第四，我們加入注意力層，以學習每個感測器合理的波動趨勢。最後，我們平均原始預測值並套用注意力調整，產生最終預測。

**圖 1　所提出 AGSTN 的整體架構。**

### 4.1 產生 IMF 特徵

在模型中，原始時間序列被視為特徵；除此之外，我們也透過分解原始時間序列來產生額外特徵。我們採用集合經驗模態分解（Empirical Ensemble Decomposition, EEMD）演算法 [11]。其概念是使用振幅與頻率會隨時間改變、具有多種粒度的基本函數，來表示並近似原始時間序列。如此一來，模型便能從形狀與趨勢相似的時間序列中學習。

原始時間序列會被分解為內在模態函數與殘差。給定感測器 $s_i$ 的觀測時間序列 $x_i\in\mathbb{R}^{\tau\times1}$，EEMD 將 $x_i$ 分解為多個內在函數：

\[
\mathrm{IMF}_i=\{\mathrm{IMF}_i^1,\mathrm{IMF}_i^2,\ldots,\mathrm{IMF}_i^K\}.
\tag{2}
\]

其中 $K$ 是內在模態函數的數量，每個 $\mathrm{IMF}_i^k$ 都是 $\tau$ 維。我們將每個 $\mathrm{IMF}_i^k$ 視為額外的時間序列特徵，並以 $\mathrm{IMF}^{t_j}\in\mathbb{R}^{K\times N}$ 表示時間步 $t_j$ 所有感測器的 IMF 特徵矩陣。

### 4.2 建模空間與時間關聯

感測器數值可能因各種時空特性而彼此相關。都市中的交通流量與單車需求值，會隨人們通勤往返的地點在不同位置之間傳播；空氣品質值則可能依據地形呈現某種空間分布與擴散模式。我們希望建模感測器之間的這類時空關聯。

我們的想法是建立多個圖，表示感測器之間所有可能的上升或下降共同影響，再利用圖卷積網路學習這些關聯。

#### 多圖建構

由於感測器之間的空間關聯可能隨時間變化，我們對每一個 $t_j\in[t-\tau+1,\ldots,t]$ 建構一個圖 $G^{t_j}=(S,E,A^{t_j})$。其中 $S$ 是感測器節點集合，$E$ 是邊集合，而 $A^{t_j}$ 是邊權重集合。我們假設每個圖 $G^{t_j}$ 都是完全連通圖，即對所有 $u,v\in S$ 且 $u\ne v$，皆有 $e_{uv}\in E$。所有圖的 $S$ 與 $E$ 相同，但邊權重集合 $A^{t_j}$ 不同。

邊權重應該描繪兩個感測器的數值可能互相影響的程度。因此，我們使用餘弦相似度作為邊權重：

\[
\omega_{uv}=\frac{x_u\cdot x_v}{\lVert x_u\rVert\lVert x_v\rVert}\in A,
\qquad A\in\mathbb{R}^{N\times N}.
\]

#### 圖卷積層

我們希望根據過去 $\tau$ 個時間步所建構的多個圖，學習每個感測器的 STC 嵌入表示。我們採用 GCN [13] 取得感測器的 STC 嵌入。GCN 是一種作用於圖資料的多層神經網路，會根據節點的鄰域產生節點嵌入向量。透過堆疊逐層的圖卷積，GCN 能從節點的直接與間接鄰居擷取資訊。

我們為每一個所建構的圖 $G^{t_j}$ 學習一個 GCN，以建模每個時間步 $t_j$ 的感測器時空關聯。也就是說，我們設計多圖卷積（Multi-Graph Convolution, MGC）網路來產生 STC 嵌入。給定圖 $G^{t_j}$ 的矩陣 $A^{t_j}$，以及描述圖 $G^{t_j}$ 中感測器節點特徵矩陣的

\[
P^{t_j}=[X^{t_j},\mathrm{IMF}^{t_j}],
\]

新的 $b$ 維節點特徵矩陣 $H_{t_j}^{(l+1)}\in\mathbb{R}^{N\times b}$ 可由下式得到：

\[
H_{t_j}^{(l+1)}=\rho(\widetilde{A}^{t_j}H_{t_j}^{(l)}W_l),
\qquad t_j\in[t-\tau+1,\ldots,t].
\tag{3}
\]

其中 $l$ 是層數，

\[
\widetilde{A}^{t_j}=D^{-\frac12}A^{t_j}D^{-\frac12},
\qquad D_{ii}=\sum_q A_{iq}^{t_j},
\]

是正規化的對稱權重矩陣；$W_l\in\mathbb{R}^{b\times K}$（$K$ 為 IMF 特徵數量）是第 $l$ 個 GCN 層的可學習參數矩陣；$\rho$ 是啟動函數，即 ReLU，$\rho(x)=\max(0,x)$。此處 $H_{t_j}^{(0)}$ 設為 $P^{t_j}$。我們選擇堆疊兩個 GCN 層來取得學習到的感測器表示，記為 $H_{t_j}\in\mathbb{R}^{N\times b}$。我們設定 $b=1$，因為目標是預測下一個單一時間步的感測器值。將過去 $\tau$ 個時間步的 $H_{t_j}$ 串接後，即可得到所有感測器的 STC 嵌入 $H\in\mathbb{R}^{N\times\tau}$。

### 4.3 使用序列模型進行原始預測

感測器時間序列值會隨時間依序演變。因此，很自然地可以利用序列模型建模感測器之間隨時間演變的時空關聯，並產生原始預測。我們考慮兩種序列模型：循環神經網路（Recurrent Neural Network, RNN）與卷積神經網路（Convolutional Neural Network, CNN），從兩個面向建模時間動態。

RNN 用來根據所有感測器的原始時間序列捕捉整體演變趨勢；CNN 則套用於 STC 感測器嵌入，使模型能建模過去時間步中、沿著局部地理空間鄰域產生的傳播。RNN 與 CNN 都能產生下一個時間步的原始預測。

#### 以 RNN 為基礎的原始預測

給定 $N$ 個監測站在過去 $\tau$ 個時間步的原始觀測值序列

\[
[X^{t-\tau+1},\ldots,X^t],
\]

我們利用 LSTM [9] 學習全域時間動態。每個 LSTM 狀態的兩個輸入，是目前時間步 $t$ 所有感測器的觀測值 $X^t$，以及前一個狀態的輸出向量 $h^{t-1}$。LSTM 的表示學習可寫為

\[
h^{t_j}=\mathrm{LSTM}(X^{t_j}),
\tag{4}
\]

其中 $t_j\in[t-\tau+1,\ldots,t]$，$\tau$ 是 LSTM 狀態數量。將最後一個 LSTM 輸出向量 $h^t$ 輸入全連接層後，即可產生以 RNN 為基礎的原始預測 $\hat r^{t+1}\in\mathbb{R}^{N}$。

#### 以 CNN 為基礎的原始預測

我們利用一維卷積神經網路，根據所得到的 STC 感測器嵌入 $H\in\mathbb{R}^{N\times\tau}$ 學習傳播影響。我們每次考慮連續的 $\lambda$ 個時間步，以建模 GCN 產生的序列資訊。每個感測器都獨立套用一維 CNN，因此濾波器設為 $W_f\in\mathbb{R}^{1\times\lambda}$。輸出向量 $C\in\mathbb{R}^{N\times(\tau+\lambda-1)}$ 為

\[
C=\mathrm{ReLU}(W_f\cdot H_{\tau:\tau+\lambda-1}+b_f),
\tag{5}
\]

其中 $W_f$ 是可學習參數矩陣，ReLU 是啟動函數，$H_{\tau:\tau+\lambda-1}$ 表示其第一列索引從 $\tau$ 到 $\tau+\lambda-1$ 的子矩陣，$b_f$ 是偏差項。我們對 $C$ 套用平均池化來產生以 CNN 為基礎的原始預測，得到 $\hat c^{t+1}\in\mathbb{R}^{N}$。

### 4.4 學習用於調整的注意力權重

由於感測器部署在不同地理位置，其感測值波動的尺度、頻率與持續時間可能不同。此外，某些感測值在短期時間內（例如 6 小時）可能大幅變化（例如交通流量），另一些感測值則只有很小變化（例如空氣品質）。為了讓模型捕捉感測器的基本形狀與波動趨勢，我們希望從其過去時間序列學習注意力權重，並將其作為預測值的縮放因子。每個感測器所得到的注意力權重，會用來調整原始預測並產生最終結果。

注意力權重的學習與使用分為三個階段。第一，我們將所有感測器的 CNN 原始預測 $\hat c^{t+\Delta}$ 與 RNN 原始預測 $\hat r^{t+\Delta}$ 取平均，其中 $\Delta$ 是未來時間步數，得到集成預測：

\[
\hat X_{\mathrm{ens}}^{t+\Delta}=\mathrm{average}(\hat r^{t+\Delta},\hat c^{t+\Delta}).
\tag{6}
\]

第二，我們根據過去 $\tau$ 個時間步的原始觀測值學習注意力權重 $a\in\mathbb{R}^{1\times N}$，再套用啟動函數產生 $a$：

\[
a=\sigma\left(W_a\cdot[X^{t-\tau+1},X^{t-\tau+2},\ldots,X^t]\right),
\tag{7}
\]

其中 $W_a\in\mathbb{R}^{1\times N}$ 是可學習權重矩陣，$\sigma$ 是 sigmoid 函數。第三，使用學到的注意力權重 $a$ 調整集成預測 $\hat X_{\mathrm{ens}}^{t+\Delta}$，並透過逐元素乘積產生最終預測：

\[
\hat X^{t+\Delta}=a\odot\hat X_{\mathrm{ens}}^{t+\Delta},
\tag{8}
\]

其中 $\odot$ 是逐元素的 Hadamard 乘積。在注意力機制的設計中，每個感測器都對應一個獨立可學習的注意力純量，用來建模自身的波動調節。預測值會乘上學習到的注意力純量，以產生最終結果。由於總共有 $N$ 個感測器，注意力權重向量為 $a\in\mathbb{R}^{1\times N}$。換言之，注意力向量 $a$ 不會由所有節點共享，而是其中每個元素都對應到特定感測器的注意力值。

### 4.5 目標函數

我們選擇均方誤差（Mean Squared Error, MSE）作為 AGSTN 模型的訓練目標。目標函數 $\mathcal{L}$ 可寫為

\[
\mathcal{L}(\Theta)=\frac{1}{N}\sum_{s\in S}\mathrm{MSE}(X_s^{t+1},\hat X_s^{t+1}),
\tag{9}
\]

其中 $X_s^{t+1}$ 是感測器 $s$ 在下一個時間步 $t+1$ 的真實感測值，$\Theta$ 是所有可訓練參數的集合。MSE 損失函數透過反向傳播進行最小化。

## 5 實驗

我們進行實驗，以回答以下評估問題（evaluation questions, EQ）：

- **EQ1：** AGSTN 在多種具時空關聯的時間序列資料集上表現如何？
- **EQ2：** 與現有最佳方法相比，AGSTN 在單步與多步預測中，能否產生令人滿意的感測值預測結果？
- **EQ3：** AGSTN 能否用來辨識並推薦數值最高的感測器（例如空氣污染最嚴重的區域，以及單車需求最高的位置）？
- **EQ4：** AGSTN 的每個元件是否都能有效提升預測效能？
- **EQ5：** 所提出的波動調節，在預測感測器時間序列時如何發揮作用，又在哪些位置發揮作用？
- **EQ6：** 不同超參數如何影響預測效能？

### 5.1 資料集與設定

#### 資料集

我們在實驗中使用三個具時空關聯的時間序列資料集，時間序列值的類型包括空氣品質、單車需求與交通流量。資料統計如表 2 所示。

### 表 2　三個資料集的統計資料

| 統計項目 | 空氣品質 | 單車需求 | 交通流量 |
|---|---:|---:|---:|
| 時間範圍 | 2018.01–12 | 2017.01–07 | 2012.03–06 |
| 記錄數 | 8,760 | 10,176 | 34,271 |
| 感測器數 | 26 | 827 | 207 |
| 地點 | 臺灣 | 紐約 | 洛杉磯 |
| 時間單位 | 每小時 | 30 分鐘 | 5 分鐘 |
| 過去步數（$\tau$） | 6 小時 | 6 小時 | 30 分鐘 |

對於空氣品質資料，我們從臺灣環境保護署蒐集北部地區每小時的 PM2.5 資料 [2]。對於單車需求資料，我們使用紐約市 Citi Bike 公開資料集 [3]，其中的感測器每 30 分鐘收集一次單車需求數量。對於交通流量資料，我們使用 METR-LA 資料集 [4]，該資料集包含從洛杉磯高速公路迴路偵測器收集的交通資訊；感測器讀值彙整為 5 分鐘的時間窗。

#### 比較方法

我們將提出的 AGSTN 與下列多種基準方法及現有最佳方法比較：

1. **ARIMA：** ARIMA [5] 廣泛用於時間序列預測。
2. **支援向量迴歸（Support Vector Regression, SVR）：** SVR [6] 使用線性支援向量機進行迴歸預測。
3. **FC-LSTM [23]：** 使用全連接 LSTM 隱藏單元的循環神經網路。
4. **擴散卷積循環神經網路（Diffusion Convolutional Recurrent Neural Network, DCRNN）[14]：** 以圖卷積為基礎的模型，將圖卷積整合到閘控循環單元中，以學習時空依賴關係。
5. **AST-GCN [8]：** 現有最佳模型之一，是以注意力為基礎的圖卷積模型，使用卷積結構學習空間與時間依賴關係。
6. **ST-MGCN [7]：** 現有最佳模型之一，是以多圖卷積為基礎的模型，利用具情境閘控的循環神經網路學習空間依賴與時間關聯。
7. **AGCRN [2]：** 現有最佳模型之一；它推論感測器之間適當的圖結構，以進行以 GNN 為基礎的時空建模，並利用循環網路建模時間序列中的時間關聯。

各比較方法的超參數依照其個別研究的設定。部分比較方法（例如 AST-GCN 與 ST-MGCN）需要道路網路與交通圖等預先定義的輸入圖；為了公平比較，我們採用第 4.2 節所述的圖建構方法。

#### 評估指標

為衡量預測值與真實值的接近程度，我們採用平均絕對誤差（Mean Absolute Error, MAE）與均方根誤差（Root Mean Squared Error, RMSE）作為評估指標。此外，辨識下一個時間步數值最高的感測器也很重要。因此，我們依預測值將感測器以遞減順序排序，並將此視為排序問題，採用 Precision@k（$k=5$，預設記為 P@5）與正規化折扣累積增益（Normalized Discounted Cumulative Gain, NDCG）[1] 作為指標。前兩個指標的數值越低代表表現越好，後兩個指標則是越高越好。

#### 評估設定

我們依循現有最佳模型 AST-GCN [8] 與 ST-MGCN [7] 的設定，決定訓練、驗證與測試資料。每個資料集依時間先後順序切分：70% 作為訓練集、10% 作為驗證集、20% 作為測試集。提出的模型稱為 AGSTN，其批次大小為 32，初始學習率為 $10^{-3}$，每 5 個 epoch 以 0.7 的衰減率調整一次。1D CNN 濾波器大小為 3。

為了解 AGSTN 本身的表現，我們建立不使用額外 IMF 特徵的變體，稱為 AGSTN-imf。為了公平比較，所有模型的訓練 epoch 數皆設為 200；若驗證損失連續 10 個 epoch 沒有下降，便停止訓練。

### 5.2 實驗結果

#### 下一個時間步預測

預測下一個時間步感測值（$\Delta=1$）的結果如表 3 所示。可以觀察到，在三個資料集與四個評估指標上，提出的 AGSTN 都持續取得最佳表現。相較於其他方法，平均改善幅度在空氣品質資料為 26.2% [11]、單車需求資料為 2.2% [12]、交通流量資料為 6.3% [13]。進一步檢視結果，可得到以下四項發現。

### 表 3　下一個單一時間步預測的主要結果（$\Delta=1$）

| 模型 | 空氣品質 MAE | 空氣品質 RMSE | 空氣品質 P@5 | 空氣品質 NDCG | 單車需求 MAE | 單車需求 RMSE | 單車需求 P@5 | 單車需求 NDCG | 交通流量 MAE | 交通流量 RMSE | 交通流量 P@5 | 交通流量 NDCG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARIMA | 11.2737 | 46.0466 | 0.3387 | 0.3332 | 7.3051 | 10.4379 | 0.3054 | 0.2432 | 6.6607 | 18.4607 | 0.3542 | 0.3254 |
| SVR | 10.9249 | 37.8123 | 0.3485 | 0.3483 | 4.7513 | 8.0558 | 0.3472 | 0.2638 | 3.3812 | 8.9780 | 0.4596 | 0.5982 |
| FC-LSTM | 8.8307 | 18.4758 | 0.3933 | 0.4321 | 6.5288 | 7.7125 | 0.4080 | 0.3373 | 3.1870 | 4.4329 | 0.4305 | 0.5479 |
| DCRNN | 9.0171 | 18.4077 | 0.3822 | 0.4250 | 2.8483 | 3.6403 | 0.5227 | 0.5566 | 2.7431 | 3.8882 | 0.4389 | 0.5593 |
| AST-GCN | 8.6277 | 18.4002 | 0.4134 | 0.4716 | 3.2184 | 4.0919 | 0.5315 | 0.5182 | 2.4462 | 3.3060 | 0.4493 | 0.5831 |
| ST-MGCN | 8.2827 | 17.8944 | 0.3994 | 0.4427 | 2.8381 | 3.6400 | 0.5290 | 0.5560 | 2.8043 | 4.0127 | 0.4399 | 0.5604 |
| AGCRN | 8.3597 | 18.4010 | 0.3834 | 0.4277 | 2.8306 | 3.6129 | 0.5225 | 0.5463 | 2.4399 | 3.2713 | 0.4479 | 0.5683 |
| AGSTN-imf | 7.0258 | 16.7142 | 0.5947 | 0.6366 | 2.8176 | 3.6594 | 0.5210 | 0.5516 | 2.3177 | 3.1401 | 0.4848 | 0.5993 |
| **AGSTN** | **6.9273** | **16.6405** | **0.6007** | **0.6423** | **2.7464** | **3.5380** | **0.5387** | **0.5634** | **2.2429** | **3.1032** | **0.4962** | **0.6125** |
| 改善幅度 | 16.3% | 7.0% | 45.3% | 36.2% | 3.2% | 2.8% | 1.6% | 1.2% | 8.3% | 6.1% | 8.2% | 2.4% |

MAE 與 RMSE 是誤差指標，P@5 與 NDCG 是排序準確度指標。最佳模型與最佳競爭方法分別以粗體與底線標示；最後一列「改善幅度」計算為論文所示的最佳值與次佳值之相對差異。

- **第一，** 即使不加入 IMF 特徵（即 AGSTN-imf），我們的模型仍明顯優於現有最佳模型與基準方法。這表示 AGSTN 模型本身具有良好的預測能力。
- **第二，** 圖卷積網路強大的表示能力，使現有最佳方法 AST-GCN、ST-MGCN 與本文的 AGSTN 都取得較佳表現。然而，AGSTN 進一步超越現有最佳模型，證明從完全連通且不預先定義的圖學習是有用的；相比需要已連通網格、交通與運輸圖的現有最佳模型，不受限制的圖建構可能更能建模感測器之間的關聯與依賴。
- **第三，** AGSTN 不只能產生較低誤差的預測，也能在排序設定中準確辨識數值較高的感測器。
- **第四，** 在三個資料集中，AGSTN 在空氣品質資料上的優勢最明顯，在單車需求資料上的優勢則較有限。我們認為，原因可能是單車需求較複雜，除了歷史值之外，還受到氣象與鄰近興趣點特性等更多因素影響；近期研究 [12, 15] 也支持這一點。

#### 多步預測

一般而言，在進行決策時，準確預測未來多個時間步會更有幫助。我們進行另一項實驗，將 $\Delta=5$，檢驗 AGSTN 是否也能對多個未來時間步產生令人滿意的預測結果。換言之，預測設定可表示為

\[
f([X^{t-\tau+1},X^{t-\tau+2},\ldots,X^t])\rightarrow X^{t+5}.
\]

結果如表 4 所示，可得到以下發現。

### 表 4　未來五個時間步預測結果（$\Delta=5$）

| 模型 | 空氣品質 MAE | 空氣品質 RMSE | 空氣品質 P@5 | 空氣品質 NDCG | 單車需求 MAE | 單車需求 RMSE | 單車需求 P@5 | 單車需求 NDCG | 交通流量 MAE | 交通流量 RMSE | 交通流量 P@5 | 交通流量 NDCG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 14.0541 | 23.8502 | 0.3356 | 0.2006 | 6.5833 | 7.7567 | 0.4124 | 0.3353 | 5.2397 | 6.4976 | 0.3452 | 0.4698 |
| DCRNN | 9.7865 | 19.6419 | 0.3893 | 0.4197 | 3.3658 | 4.3084 | 0.5048 | 0.5143 | 5.0858 | 6.3328 | 0.4070 | 0.5414 |
| AST-GCN | 10.3618 | 20.3901 | 0.3737 | 0.3908 | 4.5191 | 5.6869 | 0.4519 | 0.4018 | 5.0742 | 6.2875 | 0.3947 | 0.5274 |
| ST-MGCN | 10.0090 | 19.7600 | 0.3848 | 0.4182 | 4.5876 | 5.7613 | 0.4248 | 0.3920 | 4.8635 | 6.1037 | 0.4400 | 0.5641 |
| AGCRN | 10.1331 | 19.9469 | 0.3856 | 0.4174 | 3.3520 | 4.2901 | 0.4983 | 0.4731 | 4.9454 | 6.1081 | 0.4168 | 0.5593 |
| AGSTN-imf | 9.3670 | 19.3148 | 0.4378 | 0.4692 | 3.4077 | 4.3598 | 0.4819 | 0.5157 | 4.7689 | 5.9536 | 0.4638 | 0.5906 |
| AGSTN | 9.4171 | 19.4865 | 0.4320 | 0.4541 | 3.4933 | 4.4395 | 0.5148 | 0.5298 | 4.7244 | 5.9297 | 0.4639 | 0.5950 |

- **第一，** AGSTN 與其變體 AGSTN-imf 在三個資料集與四個指標上仍能超越競爭方法，尤其是在空氣品質與交通流量資料集上。雖然在某些情況下（例如單車需求資料的誤差指標），AGSTN 或 AGSTN-imf 的 MAE 與 RMSE 稍高於 DCRNN，但差異相當小。
- **第二，** 檢視結果可發現，當預測的時間步更多時，IMF 特徵似乎不那麼有助於預測；這些特徵可能更適合用於預測較少的未來時間步。
- **第三，** 雖然 AGSTN 不一定總能取得最低的感測值預測誤差，但在排序與推薦指標（P@5 與 NDCG）上，能最準確地辨識未來多個時間步中數值較高的感測器。

#### 缺失資料補齊

我們另外進行時間序列資料補齊實驗，考慮部分感測器偶發故障、導致短時間內時間序列值缺失的情境。故障可能由停電、網路中斷或人為錯誤造成，之後很快便能恢復。我們隨機從感測器時間序列中移除 5%、10% 與 20% 的數值，以模擬短期故障；剩餘的 95%、90% 與 80% 資料分別用於訓練，目標是補齊缺失值。我們重複實驗 10 次，報告平均 MAE 與 RMSE。結果如表 5、表 6 與表 7 所示。

可以發現，提出的 AGSTN 持續優於所有競爭方法；但隨著從感測器時間序列移除的數值增加，所有方法的表現都變差。AGSTN 在空氣品質與交通流量資料上的改善更為明顯。結果證明 AGSTN 在補齊缺失感測值方面具有實用性。

### 表 5　缺失資料補齊結果（移除 5%）

| 模型 | 空氣品質 MAE | 空氣品質 RMSE | 單車需求 MAE | 單車需求 RMSE | 交通流量 MAE | 交通流量 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 8.5430 | 18.3014 | 5.0771 | 6.1314 | 3.1761 | 4.3748 |
| DCRNN | 8.4021 | 18.1325 | 2.2540 | 2.9085 | 2.6638 | 3.5643 |
| AST-GCN | 8.8210 | 19.0114 | 2.7047 | 3.4545 | 2.3229 | 3.1130 |
| ST-MGCN | 8.5046 | 18.1877 | 2.2445 | 2.8941 | 3.0177 | 4.0495 |
| AGSTN-imf | 7.2365 | 17.5984 | 2.2694 | 2.9372 | 2.2147 | 3.0340 |
| AGSTN | 7.4138 | 18.2653 | 2.2058 | 2.8050 | 2.2032 | 3.0334 |
| 改善幅度 | 13.8% | 2.9% | 1.7% | 3.0% | 5.2% | 2.6% |

### 表 6　缺失資料補齊結果（移除 10%）

| 模型 | 空氣品質 MAE | 空氣品質 RMSE | 單車需求 MAE | 單車需求 RMSE | 交通流量 MAE | 交通流量 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 8.5669 | 18.8294 | 4.9264 | 5.9334 | 3.4404 | 4.5318 |
| DCRNN | 8.4329 | 18.6686 | 2.2619 | 2.9739 | 2.8989 | 3.9314 |
| AST-GCN | 9.3867 | 18.7834 | 2.6358 | 3.3872 | 2.3951 | 3.2202 |
| ST-MGCN | 8.3904 | 17.6036 | 2.3283 | 2.9752 | 3.2796 | 4.2862 |
| AGSTN-imf | 7.5123 | 17.4110 | 2.2615 | 2.9360 | 2.3733 | 3.1584 |
| AGSTN | 7.1505 | 17.3110 | 2.1979 | 2.8400 | 2.3233 | 3.1001 |
| 改善幅度 | 14.7% | 1.7% | 2.8% | 4.5% | 3.0% | 3.7% |

### 表 7　缺失資料補齊結果（移除 20%）

| 模型 | 空氣品質 MAE | 空氣品質 RMSE | 單車需求 MAE | 單車需求 RMSE | 交通流量 MAE | 交通流量 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 8.8684 | 19.1839 | 4.9286 | 5.9414 | 3.4412 | 4.6219 |
| DCRNN | 9.0676 | 19.2494 | 2.2633 | 2.9832 | 3.0040 | 3.9783 |
| AST-GCN | 9.2707 | 19.3758 | 2.6717 | 3.3883 | 2.3960 | 3.2803 |
| ST-MGCN | 9.2414 | 19.2361 | 2.3254 | 2.9156 | 2.9762 | 4.1245 |
| AGSTN-imf | 7.7734 | 17.9724 | 2.2659 | 2.9474 | 2.2274 | 3.0947 |
| AGSTN | 7.4353 | 18.0118 | 2.2000 | 2.8574 | 2.1949 | 3.0453 |
| 改善幅度 | 16.2% | 6.3% | 2.8% | 2.0% | 8.4% | 7.2% |

### 5.3 模型分析

#### 消融分析

為了探討 AGSTN 中每個元件對效能的貢獻，我們每次從完整的 AGSTN 模型中移除一個元件。被移除的元件包括多圖卷積（「-MGC」，第 4.2 節）、1D CNN（「-1-D CNN」，第 4.3 節）、LSTM（「-LSTM」，第 4.3 節）與注意力調整（「-AttAdj」，第 4.4 節）。完整模型記為 AGSTN。RMSE 結果如表 8 所示，其他指標也呈現相似趨勢。

我們可以發現，每個元件對捕捉不同資訊都確實具有重要貢獻；移除其中任一元件後，RMSE 都會上升。在所有元件中，移除多圖卷積或注意力調整對效能的傷害最大。這些結果證明 MGC 與 AttAdj 在 AGSTN 中的有效性。

### 表 8　消融分析的 RMSE 結果

| 模型 | 空氣品質 RMSE | 單車需求 RMSE | 交通流量 RMSE |
|---|---:|---:|---:|
| -MGC | 17.8239 | 3.7190 | 3.2999 |
| -LSTM | 16.7568 | 4.3786 | 3.1690 |
| -1DCNN | 17.1890 | 3.6099 | 3.1533 |
| -AttAdj | 18.2337 | 3.6617 | 3.1301 |
| **AGSTN** | **16.6405** | **3.5380** | **3.1032** |

#### 模型解釋

為了進一步理解 AGSTN 在感測器時間序列的哪些位置表現較佳，我們繪製隨時間變化的預測時間序列。我們依序使用過去幾個時間步的感測器值作為訓練資料，並預測下一個時間步的值；也就是依照滑動視窗概念，由左至右產生預測值。

我們將 AGSTN 的預測值與真實時間序列，以及現有最佳模型 ST-MGCN 所產生的預測值比較。我們從未來幾天中隨機選取一個感測器，呈現其預測結果；空氣品質、單車需求與交通流量分別如圖 2、圖 3 與圖 4 所示。可以得到以下幾項發現：

- **第一，** 與現有最佳模型 ST-MGCN 相比，AGSTN 不只能更準確地捕捉時間序列中突然上升與下降的時刻，也能捕捉其幅度。因此，AGSTN 預測的時間序列形狀更接近真實值。
- **第二，** AGSTN 預測時間序列的峰值時刻與真實值更吻合。我們認為，可能原因是多圖卷積有效學習感測器之間的時空關聯，因此預測時能傳播相關感測器的特徵。
- **第三，** 與 ST-MGCN 相比，AGSTN 產生的時間序列曲線更平滑，也就是鋸齒狀波動更少。我們將這種平滑形狀歸因於注意力調整；該機制旨在將預測時間序列調節至適當且合理的範圍。

**圖 2　預測空氣品質時間序列的視覺化。**  
**圖 3　預測單車需求時間序列的視覺化。**  
**圖 4　預測交通流量時間序列的視覺化。**

### 5.4 波動調節與注意力調整

#### 注意力調整分析

消融分析已驗證注意力調整在 AGSTN 模型中的效用。在此，我們進一步探討注意力調整如何影響預測感測值。我們從未來幾天中隨機選取一個感測器，呈現其預測結果，結果也顯示於圖 2、圖 3 與圖 4。

在圖中，我們將不使用注意力調整的 AGSTN 版本（記為「AGSTN-A」）與完整 AGSTN 及真實值比較，可得到以下發現：

- **第一，** AGSTN-A 無法準確捕捉突然上升與突然下降的時刻，也就是轉折點；但加入注意力調整的完整 AGSTN，在感測器值上升與下降的時刻更接近真實值。
- **第二，** 在某些時間點，與完整 AGSTN 相比，AGSTN-A 無法精確捕捉向上與向下的峰值時刻。這表示考慮過去時間序列後，注意力調整元件確實能將預測時間序列值調節至適當且合理的範圍，有效減輕感測器值波動所造成的預測困難。

#### 波動調節分析

我們希望以量化方式檢驗注意力調整是否能調節可能的波動。我們認為，時間序列的變異越高，通常代表其波動程度越高。如果模型能更準確地預測高變異的地理感測時間序列，就可以說模型能有效減輕波動的影響。

我們將測試時間序列資料分成兩個子集：一個是變異分數最高的前 10% 時間序列，另一個是變異分數最低的後 10% 時間序列。變異分數由訓練時間步的感測器值計算而來。我們比較 AGSTN 的注意力調節元件存在（AGSTN）與不存在（AGSTN-A）時，在高變異與低變異設定下的表現。高變異與低變異設定的結果分別如表 9 與表 10 所示。

需要注意的是，高變異時間序列較難準確預測。根據實驗結果，我們得到以下發現。

- **第一，** 在高變異資料（表 9）中，AGSTN-A 到 AGSTN 的效能改善明顯大於低變異資料（表 10），且在空氣品質資料集上的改善最顯著。此發現證實，在面對地理感測時間序列中的值不確定性時，注意力調整所產生的波動調節能帶來重要幫助。
- **第二，** 在 Precision@5 指標上，加入注意力調整後，高變異時間序列的預測表現明顯優於低變異時間序列，且三個資料集皆如此。這表示在近期波動很大的情況下，AGSTN 仍能準確辨識具有異常高值的感測器。

### 表 9　波動調節對前 10% 高變異時間序列值的影響

| 模型 | 空氣品質 RMSE | 空氣品質 P@5 | 單車需求 RMSE | 單車需求 P@5 | 交通流量 RMSE | 交通流量 P@5 |
|---|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 45.3632 | 0.2305 | 7.3536 | 0.3563 | 9.7653 | 0.3623 |
| DCRNN | 38.0111 | 0.3542 | 3.2099 | 0.5001 | 7.9998 | 0.4854 |
| AST-GCN | 41.0846 | 0.2742 | 3.8688 | 0.4798 | 7.9674 | 0.4975 |
| ST-MGCN | 37.7516 | 0.3874 | 3.2826 | 0.4953 | 8.0973 | 0.4671 |
| AGSTN-A | 40.5361 | 0.3634 | 3.2397 | 0.5100 | 7.9127 | 0.5092 |
| **AGSTN** | **36.1298** | **0.5062** | **3.1275** | **0.5201** | **7.7632** | **0.5182** |

### 表 10　波動調節對後 10% 低變異時間序列值的影響

| 模型 | 空氣品質 RMSE | 空氣品質 P@5 | 單車需求 RMSE | 單車需求 P@5 | 交通流量 RMSE | 交通流量 P@5 |
|---|---:|---:|---:|---:|---:|---:|
| FC-LSTM | 8.0345 | 0.3842 | 6.9845 | 0.3895 | 4.6876 | 0.3547 |
| DCRNN | 7.2305 | 0.4217 | 2.3034 | 0.5072 | 2.4991 | 0.4012 |
| AST-GCN | 7.2998 | 0.4731 | 2.5803 | 0.4723 | 2.4986 | 0.4065 |
| ST-MGCN | 7.0382 | 0.4365 | 2.3475 | 0.4876 | 2.5876 | 0.3923 |
| AGSTN-A | 6.7999 | 0.5182 | 2.3469 | 0.4886 | 2.4880 | 0.4086 |
| AGSTN | 6.8054 | 0.5977 | 2.2427 | 0.5152 | 2.4836 | 0.4098 |

#### 突然上升與下降分析

我們希望研究模型捕捉地理感測時間序列中突然上升與下降的能力，也就是探討是哪些關鍵因素讓 AGSTN 能在平坦曲線上產生「突然的拉升」，並理解波動調節的底層機制與效果。

在訓練階段給定過去 \(\tau\) 個時間步的平坦片段後，我們檢驗當測試階段接下來幾個未來時間步突然上升或下降時，模型的表現。換言之，本分析聚焦於收集並評估訓練／過去時間序列與測試／未來時間序列差異較大的資料實例。

具體而言，對每個資料實例，我們計算訓練／過去時間步的平均值 \(\mu_p\)，以及測試／未來時間步的平均值 \(\mu_f\)。兩者差異

\[
d_{pf}=|\mu_p-\mu_f|
\]

可用來衡量突然上升與下降的程度。差異 \(d_{pf}\) 較高的資料實例，在訓練與測試時間步之間具有劇烈的數值變化，因此可視為突然上升與下降案例。我們選擇兩組資料進行實驗比較：\(d_{pf}\) 值最高的前 20%（高差異）資料實例，以及 \(d_{pf}\) 值最低的後 20%（低差異）資料實例。

AGSTN 捕捉突然上升與下降的能力可能來自以下三個元件，因此我們比較完整 AGSTN 與三個變體：

1. **AGSTN without AttAdj：** 移除注意力調整，以檢驗波動調節是否是捕捉突然上升與下降的關鍵。
2. **AGSTN without MGC：** 移除多圖卷積，以檢驗來自其他感測器的結構知識如何協助模型建模突然上升與下降。
3. **AGSTN-short：** 只使用三個過去／訓練時間步，以檢驗學習感測器自身歷史時間模式的效果。

將預測設定為接下來五個時間步（\(\Delta=5\)）後，RMSE 結果如表 11 所示，可得到以下發現。

### 表 11　下一個五個時間步預測之突然上升與下降分析的 RMSE（\(\Delta=5\)）

| 設定 | 模型 | 空氣品質 | 單車需求 | 交通流量 |
|---|---|---:|---:|---:|
| 差異值最高前 20% 的資料實例 | AGSTN | 21.3751 | 5.8043 | 6.2227 |
|  | AGSTN without AttAdj | 25.0917 | 6.2130 | 6.4788 |
|  | AGSTN without MGC | 23.0063 | 5.9720 | 6.3109 |
|  | AGSTN-short | 24.7185 | 6.0479 | 6.4833 |
| 差異值最低後 20% 的資料實例 | AGSTN | 17.6320 | 3.5039 | 5.4838 |
|  | AGSTN without AttAdj | 17.7711 | 3.5143 | 5.4852 |
|  | AGSTN without MGC | 17.8005 | 3.5100 | 5.4896 |
|  | AGSTN-short | 18.1164 | 3.6367 | 5.6209 |

- **第一，** 整體而言，配備注意力調整與多圖卷積的完整 AGSTN，在兩種設定下都取得最佳表現，尤其在訓練／測試值差異 \(d_{pf}\) 高的資料實例中，改善更明顯。AttAdj 與 MGC 的移除會大幅增加 RMSE；這些結果顯示，AttAdj 與 MGC 主要共同協助模型捕捉突然且劇烈的上升與下降序列。
- **第二，** 三種不同知識的學習都明確有助於捕捉突然上升與下降；移除或減少其中任一種，都會損害效能。換言之，捕捉突然上升與下降的能力並非只歸因於波動調節（由 AttAdj 提供）、來自其他感測器的結構知識（由 MGC 提供），或感測器自身的時間模式。
- **第三，** 在三種知識學習中，波動調節對捕捉突然上升與下降的貢獻最大，因為在前 20% 高 \(d_{pf}\) 實例中，移除波動調節造成的 RMSE 增加最多。注意力調整機制會根據注意力權重所學到的感測器波動模式，調節原始預測值。透過學習每個感測器的局部時間序列行為來調節波動——這些行為會受到周遭地形、人口與鄰近興趣點類型等因素影響——模型便能更貼合未來時間序列，並更準確辨識即將發生的突然上升與下降。

### 5.5 超參數分析

我們已在第 4.2 節展示所建構的 GCN 結構能更有效學習感測器之間的空間與時間依賴關係，因此進一步研究不同 GCN 超參數如何影響不同類型資料集的表現。本節研究三個超參數：第一是 GCN 層數；第二是用來建構 GCN 矩陣 \(A\) 的相似度／圖建構方法；第三是訓練時間步數 \(\tau\) 與預測時間步數 \(\Delta\)。這些結果可協助選擇合適的超參數。

#### GCN 層數

GCN 用來學習感測器之間的時空關聯。堆疊多個 GCN 層，可以將其他感測器的數值傳播編碼到嵌入表示中。我們堆疊不同數量的 GCN 層（層數 \(\in\{1,2,3\}\)），結果如表 12 所示。

可以看到，堆疊更多 GCN 層並不會提升短期感測值預測的表現，反而會造成效能下降。對空氣品質與交通流量資料集而言，只使用一個 GCN 層即可取得較佳表現；對單車需求資料集而言，堆疊兩個 GCN 層的表現較好。

一個可能的解釋是，我們的目標是「短期」預測。由於預測目標位於近期，相關因素（例如溫度與風）在這段時間內可能不會變化太多。因此，短期感測值不會受到其他感測器太大影響，堆疊多個 GCN 層也無法從圖中的鄰居學到額外特徵。

### 表 12　GCN 層數的影響

| 設定 | 空氣品質 MAE | 空氣品質 RMSE | 單車需求 MAE | 單車需求 RMSE | 交通流量 MAE | 交通流量 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 層數 = 1 | 7.0258 | 16.7142 | 2.8176 | 3.6594 | 2.3177 | 3.1301 |
| 層數 = 2 | 7.2224 | 16.8772 | 2.8112 | 3.6387 | 2.3688 | 3.1638 |
| 層數 = 3 | 7.8732 | 17.3416 | 2.8314 | 3.6600 | 2.3230 | 3.1336 |

#### 圖建構方法

為了根據 GCN 學習感測器節點表示，我們需要建構感測器之間的圖結構。我們希望檢驗三種不同的圖建構方法。一種簡單但有效的方式，是計算感測器之間的相似度，描繪它們彼此受影響的潛在程度，並將相似度作為圖中的邊權重。我們進一步探討選擇不同相似度量測方式對效能的影響，並比較三種常見相似度：Cosine、Jaccard 與 Euclidean。

另一種直觀的圖建構方式，是根據感測器之間的地理接近程度。地理距離較短的兩個感測器，彼此影響的可能性較高。此外，近期建模時空資料的研究也採用自動學習感測器之間圖結構的方法 [22]。圖結構學習能建立適合的邊連線，使 GNN 更有效地進行時空資料預測。我們比較以下五種建構圖的方法：

- **Cosine 相似度：** \(\mathrm{Cos}(x_i,x_j)=\dfrac{x_i\cdot x_j}{\lVert x_i\rVert\lVert x_j\rVert}\)。
- **Jaccard 相似度：** \(\mathrm{Jac}(x_i,x_j)=\dfrac{|x_i\cap x_j|}{|x_i\cup x_j|}\)。
- **Euclidean 相似度：** \(\mathrm{Euc}(x_i,x_j)=1-N((x_i-x_j)^2)\)。
- **GeoCloseness：** \(\mathrm{GeoCloseness}(i,j)=1/\mathrm{GeoDist}(i,j)\)。
- **GTS：** \(\mathrm{GTS}(x_i,x_j)\) [22]。

其中 \(N\) 表示正規化至 \([0,1]\)，\(\mathrm{GeoDist}(i,j)\) 表示感測器 \(i\) 與 \(j\) 之間的地理距離。GTS [22] 是現有最佳的多時間序列預測圖結構學習方法。我們依循 GTS 原始實作（原文註 14），產生供 GNN 學習的圖結構。

### 表 13　建構 GCN 圖矩陣 \(A\) 的方法效果

| 方法 | 空氣品質 MAE | 空氣品質 RMSE | 單車需求 MAE | 單車需求 RMSE | 交通流量 MAE | 交通流量 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Cos(\(x_i,x_j\)) | 7.0258 | 16.7142 | 2.8176 | 3.6594 | 2.3177 | 3.1301 |
| Jac(\(x_i,x_j\)) | 7.1010 | 16.9505 | 2.8222 | 3.6602 | 2.3245 | 3.1476 |
| Euc(\(x_i,x_j\)) | 7.1717 | 17.0727 | 2.8370 | 3.6691 | 2.4249 | 3.2335 |
| GeoCloseness(\(i,j\)) | 8.3643 | 18.2091 | 2.9302 | 3.8183 | 2.5159 | 3.3375 |
| GTS(\(x_i,x_j\)) [22] | **6.9407** | **16.5822** | **2.8048** | **3.6496** | **2.3100** | **3.0657** |

我們可以看到，在三種相似度量測方式中，所有資料集使用 Cosine 相似度時都表現良好；尤其對空氣品質資料集而言，MAE 與 RMSE 分別可改善 1.05% 與 1.30%。因此，我們建議在 AGSTN 模型中選擇 Cosine 相似度。

根據地理接近程度得到的表現最差。這表示感測器的地理位置不是捕捉感測器之間結構知識的關鍵因素。最後，GTS [22] 學到的圖結構取得最佳表現，甚至優於 Cosine 相似度。這說明存在一種更適合描述感測器互相影響方式的圖拓撲，而該拓撲無法單純透過相似度啟發式方法取得。像 GTS 一樣，從歷史時間序列學習邊連線，並與預測任務共同訓練，能更有效找到適當的圖拓撲。

雖然圖結構學習不是本文的主要焦點，提出的 AGSTN 仍可與 GTS 等既有圖結構學習方法結合，以產生更好的感測器表示。

#### 訓練與預測步數

我們改變訓練時間步數 \(\tau\in\{6,12\}\) 與預測時間步數 \(\Delta\in\{1,3,5\}\)，並在表 14 中同時報告 RMSE 與 Precision@5。可以得到以下觀察：\(\tau=6,\Delta=1\) 的設定表現最佳。當固定 \(\Delta\) 而增加 \(\tau\)，或固定 \(\tau\) 而增加 \(\Delta\) 時，效能通常會下降。

這項結果是合理的，因為近期未來的感測器值與目前及最近的值具有較高關聯。更多訓練步數（較高的 \(\tau\)）可能會在模型訓練中帶入更多雜訊。此外，由於未來步數的預測本質上會因不確定性增加而變得更困難，因此當 \(\Delta\) 增加時，效能也會下降。

### 表 14　不同過去時間步與未來時間步的效果

| AGSTN 設定 | 空氣品質 RMSE | 空氣品質 P@5 | 單車需求 RMSE | 單車需求 P@5 | 交通流量 RMSE | 交通流量 P@5 |
|---|---:|---:|---:|---:|---:|---:|
| \(\tau=6,\Delta=1\) | 16.6405 | 0.6007 | 3.8872 | 0.5203 | 3.1032 | 0.4962 |
| \(\tau=6,\Delta=3\) | 18.8027 | 0.4470 | 4.7021 | 0.4692 | 4.9898 | 0.4610 |
| \(\tau=6,\Delta=5\) | 19.4865 | 0.4320 | 4.7894 | 0.4718 | 5.9297 | 0.4639 |
| \(\tau=12,\Delta=1\) | 19.5461 | 0.4345 | 3.5380 | 0.5387 | 5.9872 | 0.4598 |
| \(\tau=12,\Delta=3\) | 19.3770 | 0.4251 | 4.3094 | 0.5111 | 6.7941 | 0.4646 |
| \(\tau=12,\Delta=5\) | 19.6177 | 0.4000 | 4.4395 | 0.5148 | 6.9385 | 0.4325 |

論文以粗體與底線分別標出最佳與次佳設定。

## 6 結論與未來工作

本文提出新的圖神經網路模型 AGSTN，用於預測短期感測值。AGSTN 只需要原始感測器時間序列，不需要預先定義的圖，因此可套用於任何類型的都市感測資料，例如空氣品質、計程車需求與人流量。AGSTN 的技術新穎性，在於結合多圖卷積與序列學習，以捕捉感測器之間隨時間演變的時空關聯；此外，AGSTN 從原始時間序列學習注意力權重，用來調整並調節原始預測。

在三個真實世界資料集上的實驗顯示，AGSTN 的預測效能優於現有最佳模型。

事實上，各種都市感測器時間序列值通常會受到多項因素影響，例如鄰近興趣點、氣象、地形與人口。持續進行中的工作，是將多來源資料作為 AGSTN 的額外特徵，使模型能建模更多外部影響因素。此外，目前的圖建構是根據感測器之間過去時間序列的相似度；我們也正在研究將圖結構學習加入目標函數。如此一來，學到的圖便能明確解釋哪些感測器會隨時間彼此相關。

## 參考文獻

以下書目保留論文原文，以便查找與核對。

[1] Ricardo A. Baeza-Yates and Berthier Ribeiro-Neto. 1999. *Modern Information Retrieval*. Addison-Wesley Longman.

[2] Lei Bai, Lina Yao, Can Li, Xianzhi Wang, and Can Wang. 2020. Adaptive graph convolutional recurrent network for traffic forecasting. In *Advances in Neural Information Processing Systems*. 17804–17815.

[3] Lei Bai, Lina Yao, Xianzhi Wang, Can Li, and Xiang Zhang. 2021. Deep spatial-temporal sequence modeling for multi-step passenger demand prediction. *Future Generation Computer Systems* 121 (2021), 25–34.

[4] C. Chen, K. Li, S. G. Teo, G. Chen, X. Zou, X. Yang, R. C. Vijay, J. Feng, and Z. Zeng. 2018. Exploiting spatio-temporal correlations with multiple 3D convolutional neural networks for citywide vehicle flow prediction. In *Proceedings of the IEEE International Conference on Data Mining (ICDM’18)*. 893–898.

[5] Z. Cui, K. Henrickson, R. Ke, and Y. Wang. 2019. Traffic graph convolutional recurrent neural network: A deep learning framework for network-scale traffic learning and forecasting. *IEEE Transactions on Intelligent Transportation Systems* (2019), 1–12.

[6] Zulong Diao, Xin Wang, Dafang Zhang, Yingru Liu, Kun Xie, and Shaoyao He. 2019. Dynamic spatial-temporal graph convolutional neural networks for traffic forecasting. In *Proceedings of the 33rd AAAI Conference on Artificial Intelligence (AAAI’19)*. 890–897.

[7] Xu Geng, Yaguang Li, Leye Wang, Lingyu Zhang, Qiang Yang, Jieping Ye, and Yan Liu. 2019. Spatiotemporal multi-graph convolution network for ride-hailing demand forecasting. In *Proceedings of the AAAI Conference on Artificial Intelligence*. 3656–3663.

[8] Shengnan Guo, Youfang Lin, Ning Feng, Chao Song, and Huaiyu Wan. 2019. Attention based spatial-temporal graph convolutional networks for traffic flow forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence* 33 (07 2019), 922–929. https://doi.org/10.1609/aaai.v33i01.3301922

[9] Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory. *Neural Computation* 9, 8 (1997), 1735–1780.

[10] Hsun-Ping Hsieh, Rui Yan, and Cheng-Te Li. 2015. Dissecting urban noises from heterogeneous geo-social media and sensor data. In *Proceedings of the 23rd ACM International Conference on Multimedia (MM’15)*. 1103–1106.

[11] Norden E. Huang, Zheng Shen, Steven R. Long, Manli C. Wu, Hsing H. Shih, Quanan Zheng, Nai-Chyuan Yen, Chi Chao Tung, and Henry H. Liu. 1998. The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis. *Proceedings of the Royal Society of London. Series A: Mathematical, Physical and Engineering Sciences* 454, 1971 (1998), 903–995.

[12] Pierre Hulot, Daniel Aloise, and Sanjay Dominik Jena. 2018. Towards station-level demand prediction for effective rebalancing in bike-sharing systems. In *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD’18)*. 378–386.

[13] Thomas N. Kipf and Max Welling. 2017. Semi-supervised classification with graph convolutional networks. In *International Conference on Learning Representations*.

[14] Yaguang Li, Rose Yu, Cyrus Shahabi, and Yan Liu. 2017. Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. In *Proceedings of International Conference on Learning Representations (ICLR’17)*.

[15] Youru Li, Zhenfeng Zhu, Deqiang Kong, Meixiang Xu, and Yao Zhao. 2019. Learning heterogeneous spatial-temporal representation for bike-sharing demand prediction. In *Proceedings of the 33rd AAAI Conference on Artificial Intelligence (AAAI’19)*. 1004–1011.

[16] Yuxuan Liang, Songyu Ke, Junbo Zhang, Xiuwen Yi, and Yu Zheng. 2018. GeoMAN: Multi-level attention networks for geo-sensory time series prediction. In *Proceedings of the 27th International Joint Conference on Artificial Intelligence (IJCAI’18)*. International Joint Conferences on Artificial Intelligence Organization, 3428–3434.

[17] Hernan Lira, Luis Martí, and Nayat Sanchez-Pi. 2022. A graph neural network with spatio-temporal attention for multi-sources time series data: An application to frost forecast. *Sensors* 22, 4 (2022).

[18] Ye Liu, Yu Zheng, Yuxuan Liang, Shuming Liu, and David S. Rosenblum. 2016. Urban water quality prediction based on multi-task multi-view learning. In *Proceedings of the 25th International Joint Conference on Artificial Intelligence (IJCAI’16)*. 2576–2582.

[19] Yi-Ju Lu and Cheng-Te Li. 2020. AGSTN: Learning attention-adjusted graph spatio-temporal networks for short-term urban sensor value forecasting. In *Proceedings of the IEEE International Conference on Data Mining (ICDM’20)*. 1148–1153.

[20] Zhipeng Luo, Jianqiang Huang, Ke Hu, Xue Li, and Peng Zhang. 2019. AccuAir: Winning solution to air quality prediction for KDD Cup 2018. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD’19)*. 1842–1850.

[21] Yao Qin, Dongjin Song, Haifeng Cheng, Wei Cheng, Guofei Jiang, and Garrison W. Cottrell. 2017. A dual-stage attention-based recurrent neural network for time series prediction. In *Proceedings of the 26th International Joint Conference on Artificial Intelligence (IJCAI’17)*. 2627–2633.

[22] Chao Shang, Jie Chen, and Jinbo Bi. 2021. Discrete graph structure learning for forecasting multiple time series. In *International Conference on Learning Representations*.

[23] Ilya Sutskever, Oriol Vinyals, and Quoc V. Le. 2014. Sequence to sequence learning with neural networks. In *Proceedings of the 27th International Conference on Neural Information Processing Systems, Volume 2 (NIPS’14)*. 3104–3112.

[24] H. Wang and H. Su. 2019. STAR: A concise deep learning framework for citywide human mobility prediction. In *Proceedings of the 20th IEEE International Conference on Mobile Data Management (MDM’19)*. 304–309.

[25] Linlin Wang, Zhu Cao, Gerard de Melo, and Zhiyuan Liu. 2016. Relation classification via multi-level attention CNNs. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 1298–1307.

[26] Shuo Wang, Yanran Li, Jiang Zhang, Qingye Meng, Lingwei Meng, and Fei Gao. 2020. PM2.5-GNN: A domain knowledge enhanced graph neural network for PM2.5 forecasting. In *Proceedings of the 28th International Conference on Advances in Geographic Information Systems (SIGSPATIAL’20)*. 163–166.

[27] Yuankai Wu and Huachun Tan. 2016. Short-term traffic flow forecasting with spatial-temporal correlation in a hybrid deep learning framework. arXiv:1612.01022. Retrieved from https://arxiv.org/abs/1612.01022

[28] Z. Wu, S. Pan, F. Chen, G. Long, C. Zhang, and P. S. Yu. 2020. A comprehensive survey on graph neural networks. *IEEE Transactions on Neural Networks and Learning Systems* (2020), 1–21.

[29] Xiuwen Yi, Junbo Zhang, Zhaoyuan Wang, Tianrui Li, and Yu Zheng. 2018. Deep distributed fusion network for air quality prediction. In *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD’18)*. 965–973.

[30] Bing Yu, Haoteng Yin, and Zhanxing Zhu. 2018. Spatio-temporal graph convolutional neural network: A deep learning framework for traffic forecasting. In *Proceedings of the 27th International Joint Conference on Artificial Intelligence (IJCAI’18)*.

[31] D. Yu, J. Fu, T. Mei, and Y. Rui. 2017. Multi-level attention networks for visual question answering. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR’17)*. 4187–4195.

[32] Haiyang Yu, Zhihai Wu, Shuqin Wang, Yunpeng Wang, and Xiaolei Ma. 2017. Spatiotemporal recurrent convolutional networks for traffic prediction in transportation networks. *Sensors* 27 (06 2017), 1501.

[33] Junbo Zhang, Yu Zheng, Dekang Qi, Ruiyuan Li, and Xiuwen Yi. 2016. DNN-based prediction model for spatio-temporal data. In *Proceedings of the 24th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems (SIGSPACIAL’16)*. Article 92.

[34] Junbo Zhang, Yu Zheng, Dekang Qi, Ruiyuan Li, Xiuwen Yi, and Tianrui Li. 2018. Predicting citywide crowd flows using deep spatio-temporal residual networks. *Artificial Intelligence* 259 (2018), 147–166.

[35] Yu Zheng, Xiuwen Yi, Ming Li, Ruiyuan Li, Zhangqing Shan, Eric Chang, and Tianrui Li. 2015. Forecasting fine-grained air quality based on big data. In *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD’15)*. 2267–2276.








