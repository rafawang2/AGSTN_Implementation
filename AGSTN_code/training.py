"""AGSTN 的資料切分、模型建構與訓練流程。

本檔接續前置資料處理結果執行，並非可直接從空白環境啟動的完整腳本。
下方會使用外部先建立的 matrix、final、final1 ... final5、finalcnn
與 train_size，也會使用 model.py 中的圖預處理函式和自訂 layer。
Total_Y.npy 則是以目前工作目錄為基準讀取的目標值檔案。
"""

# pandas 與 train_test_split 是原始實作保留的匯入；本檔目前沒有直接呼叫它們。
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from keras import backend


# 使用位置：model1.compile(..., metrics=['mae', rmse])，
# 由 Keras 在訓練與 evaluate 階段自動計算。
def rmse(y_true, y_pred):
	"""計算每筆樣本的 root mean square error。"""

	# 先沿最後一個維度計算均方誤差，再開平方根。
	# 若輸出是多感測器向量，結果會是每筆樣本一個 RMSE。
	return backend.sqrt(backend.mean(backend.square(y_pred - y_true), axis=-1))


# ---------------------------------------------------------------------------
# 讀取目標值與圖結構
# ---------------------------------------------------------------------------
Y=np.load(r"Total_Y.npy")

# matrix 是前置階段建立的感測器邊權重矩陣，通常以 cosine similarity
# 描述感測器之間的關係。函式會對每筆圖加入 self-loop、做正規化，
# 並把 identity graph 與原圖串成 (2 * 感測器數, 感測器數) 的 filter。
graph_conv_filter=preprocess_adj_tensor_with_identity(matrix)

# ---------------------------------------------------------------------------
# 建立訓練集與測試集
# ---------------------------------------------------------------------------
# X_train 到 X_train5 對應六個歷史時間點的感測器資料。
# 前置處理需確保每個 final* 的第一維排列順序一致，才能和 Y 對齊。
X_train=final[0:train_size]       # 對應模型的第 1 個歷史時間點。
X_test=final[train_size:]
X_train1=final1[0:train_size]     # 對應模型的第 2 個歷史時間點。
X_test1=final1[train_size:]
X_train2=final2[0:train_size]     # 對應模型的第 3 個歷史時間點。
X_test2=final2[train_size:]
X_train3=final3[0:train_size]     # 對應模型的第 4 個歷史時間點。
X_test3=final3[train_size:]
X_train4=final4[0:train_size]     # 對應模型的第 5 個歷史時間點。
X_test4=final4[train_size:]
X_train5=final5[0:train_size]     # 對應模型的第 6 個歷史時間點。
X_test5=final5[train_size:]

# 目標值沿同一個 train_size 切分；y_train/y_test 是模型最後要預測的值。
y_train=Y[0:train_size]
y_test=Y[train_size:]

# CNN 分支與時間注意力分支共用 finalcnn 的資料，但會以不同 layer 處理。
cnnX_train=finalcnn[0:train_size]
cnnX_test=finalcnn[train_size:]
tX_train=finalcnn[0:train_size]
tX_test=finalcnn[train_size:]

# 圖濾波器同樣依樣本切分，必須與 X/y 的樣本順序完全一致。
MX_train=graph_conv_filter[0:train_size]
MX_test=graph_conv_filter[train_size:]


# ---------------------------------------------------------------------------
# 建立 AGSTN 模型
# ---------------------------------------------------------------------------
import keras
from keras.models import Input, Model, Sequential
from keras.layers import Dense, Activation, Dropout, Lambda,Flatten,LSTM,AveragePooling1D,GRU,Conv2D,AveragePooling2D,GRU,Multiply
import keras.backend as K
from sklearn.utils import shuffle

# 這些 layer/class 由 model.py 提供，原始檔案預期它們已被匯入目前命名空間。
# 另外，timeattention 內部使用的 Permute 也必須在執行環境中可取得。
past_steps=6
number_of_sensors=26
num_filters = 2

# graph_conv_filters_input 使用 (2N, N)：
# 第一個 N x N 區塊是 identity graph，第二個 N x N 區塊是正規化原圖。
graph_conv_filters_input = Input(shape=(number_of_sensors*2, number_of_sensors))

# 時間注意力輸入六個歷史時間點、每個時間點 26 個感測器值。
# Flatten 後會得到每個感測器一個權重，最後與模型預測逐元素相乘。
tinput=Input(shape=(past_steps,number_of_sensors))
t=timeattention(number_of_sensors)(tinput)
t=Flatten()(t)

# X_input1 到 X_input6 分別接收六個歷史時間點的節點特徵。
# 每個時間點的形狀為 (感測器數, 1)，最後一維是單一感測器特徵。
X_input1 = Input(shape=(number_of_sensors, 1))
X_input2 = Input(shape=(number_of_sensors, 1))
X_input3 = Input(shape=(number_of_sensors, 1))
X_input4 = Input(shape=(number_of_sensors, 1))
X_input5 = Input(shape=(number_of_sensors, 1))
X_input6 = Input(shape=(number_of_sensors, 1))

# ---------------------------------------------------------------------------
# 六個時間點各自通過三層 MultiGraphCNN
# ---------------------------------------------------------------------------
# 每一層都會從 identity graph 與資料圖學習空間關係；
# 三層堆疊後再 Flatten，讓後續 CNN 能把六個時間點重新排列成序列。
output1 = MultiGraphCNN(1, num_filters)([X_input1, graph_conv_filters_input])
output1 = MultiGraphCNN(1, num_filters)([output1, graph_conv_filters_input])
output1 = MultiGraphCNN(1, num_filters)([output1, graph_conv_filters_input])
output1=Flatten()(output1)   # 第 1 個歷史時間點的圖卷積特徵。

output2 = MultiGraphCNN(1, num_filters)([X_input2, graph_conv_filters_input])
output2 = MultiGraphCNN(1, num_filters)([output2, graph_conv_filters_input])
output2 = MultiGraphCNN(1, num_filters)([output2, graph_conv_filters_input])
output2=Flatten()(output2)   # 第 2 個歷史時間點的圖卷積特徵。
  
output3 = MultiGraphCNN(1, num_filters)([X_input3, graph_conv_filters_input])
output3 = MultiGraphCNN(1, num_filters)([output3, graph_conv_filters_input])
output3 = MultiGraphCNN(1, num_filters)([output3, graph_conv_filters_input])
output3=Flatten()(output3)   # 第 3 個歷史時間點的圖卷積特徵。

output4 = MultiGraphCNN(1, num_filters)([X_input4, graph_conv_filters_input])
output4 = MultiGraphCNN(1, num_filters)([output4, graph_conv_filters_input])
output4 = MultiGraphCNN(1, num_filters)([output4, graph_conv_filters_input])
output4=Flatten()(output4)   # 第 4 個歷史時間點的圖卷積特徵。

output5 = MultiGraphCNN(1, num_filters)([X_input5, graph_conv_filters_input])
output5 = MultiGraphCNN(1, num_filters)([output5, graph_conv_filters_input])
output5 = MultiGraphCNN(1, num_filters)([output5, graph_conv_filters_input])
output5=Flatten()(output5)   # 第 5 個歷史時間點的圖卷積特徵。

output6 = MultiGraphCNN(1, num_filters)([X_input6, graph_conv_filters_input])
output6 = MultiGraphCNN(1, num_filters)([output6, graph_conv_filters_input])
output6 = MultiGraphCNN(1, num_filters)([output6, graph_conv_filters_input])
output6=Flatten()(output6)   # 第 6 個歷史時間點的圖卷積特徵。

# 將六個時間點的圖卷積輸出接成一條向量，再還原成時間序列格式。
con=keras.layers.concatenate([output1,output2,output3,output4,output5,output6])
con2=keras.layers.Reshape((past_steps,number_of_sensors))(con)

# 增加最後一個 channel 維度，符合 Conv2D 的輸入格式：
# (批次數, 時間步數, 感測器數, channel 數)。
con2=keras.layers.Reshape((past_steps,number_of_sensors,1))(con2)

# ---------------------------------------------------------------------------
# CNN 分支：從圖卷積後的時空排列提取局部模式
# ---------------------------------------------------------------------------
# Conv2D 預設 padding='valid'，所以卷積後的時間/感測器維度會縮小；
# AveragePooling2D 再沿時間方向平均，最後 Flatten 成向量。
cnnoutput=Conv2D(1,3,1)(con2)
maxpooling=AveragePooling2D((4,1))(cnnoutput)
cnnoutput=Flatten()(maxpooling)
cnninput=Input(shape=(past_steps,number_of_sensors))

# ---------------------------------------------------------------------------
# LSTM 分支：從原始六步時間序列學習時間依賴
# ---------------------------------------------------------------------------
# LSTM 輸出 26 維，再用 Dense 對應到每個感測器一個預測值。
output=LSTM(number_of_sensors)(cnninput)
output1=Dense(number_of_sensors)(output)

# ---------------------------------------------------------------------------
# 融合與注意力調整
# ---------------------------------------------------------------------------
# 先平均 LSTM 與 CNN 的 raw prediction，再用每個感測器的時間注意力
# 權重逐元素調整。兩個 raw prediction 與 t 必須具有相同的最後維度。
# [檢查點] Conv2D/Pooling 的輸出尺寸會受 padding、kernel 與 pooling
# 設定影響，執行時應確認 cnnoutput 與 output1 的形狀可以相加。
output=keras.layers.average([output1,cnnoutput])
output=Multiply()([output,t])


# ---------------------------------------------------------------------------
# 訓練、評估與預測
# ---------------------------------------------------------------------------
# nb_epochs 與 batch_size 是訓練超參數。
nb_epochs = 50
batch_size = 32

# 模型輸入順序必須與 fit/evaluate/predict 傳入的九個陣列完全一致：
# 六個歷史時間點、圖濾波器、CNN 分支輸入、時間注意力輸入。
model1 = Model(inputs=[X_input1,X_input2,X_input3,X_input4,X_input5,X_input6,graph_conv_filters_input,cnninput,tinput], outputs=output)
model1.summary()

# 使用 Adam 最小化 MSE；lr/decay 參數是舊版 Keras API 的寫法。
Adam =keras.optimizers.Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)
model1.compile(loss='mse', optimizer=Adam, metrics=['mae',rmse])

# 以 10% 訓練資料作為 validation，shuffle=True 會在每個 epoch 前打散樣本。
history=model1.fit([np.array(X_train),np.array(X_train1),np.array(X_train2)
           ,np.array(X_train3),np.array(X_train4),np.array(X_train5),np.array(MX_train),np.array(cnnX_train),np.array(tX_train)],np.array(y_train),
          batch_size=batch_size, validation_split=0.1, 
          epochs=nb_epochs, shuffle=True, verbose=1)

# 在保留的測試資料上計算 loss、MAE 與 rmse。
score=model1.evaluate([np.array(X_test),np.array(X_test1),np.array(X_test2),np.array(X_test3)
                ,np.array(X_test4),np.array(X_test5),np.array(MX_test),np.array(cnnX_test),np.array(tX_test)],np.array(y_test))

# 產生測試集預測結果；predict1 可交給後續評估或繪圖程式使用。
predict1=model1.predict([np.array(X_test),np.array(X_test1),np.array(X_test2),np.array(X_test3)
                ,np.array(X_test4),np.array(X_test5),np.array(MX_test),np.array(cnnX_test),np.array(tX_test)])
    
