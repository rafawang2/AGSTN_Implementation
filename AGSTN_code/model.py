"""AGSTN 模型會用到的圖正規化工具與自訂 Keras layer。

本檔的程式碼是原始研究實作中的模型元件，並非完全獨立可執行的腳本。
執行時還需要呼叫端提供部分全域名稱，例如 timeattention 所使用的
past_steps / number_of_sensors，以及 Keras 的 Permute layer。以下註解
特別標示這些依賴與使用位置，方便逐段追蹤程式流程。
"""

import scipy.sparse as sp
import numpy as np

# ---------------------------------------------------------------------------
# 圖鄰接矩陣預處理
# ---------------------------------------------------------------------------
# 這些函式將鄰接矩陣 A 轉成圖卷積可直接使用的正規化矩陣。
# np 在本檔直接匯入；past_steps、number_of_sensors 與 Permute
# 則仍由建立模型的外部程式提供。
# 使用位置會在各函數上方標出。
# 使用位置：preprocess_adj（目前該入口函數沒有被訓練流程呼叫）。
def normalize_adj(adj, symmetric=True):
    """將 scipy sparse 鄰接矩陣轉成正規化形式。"""

    if symmetric:
        # d 代表 D^(-1/2)，其中 D 是每個節點的 degree 矩陣。
        # 透過轉置後的乘法實作 D^(-1/2) A D^(-1/2)；
        # 對稱鄰接矩陣時，這和標準的對稱正規化相同。
        d = sp.diags(np.power(np.array(adj.sum(1)), -0.5).flatten(), 0)
        a_norm = adj.dot(d).transpose().dot(d).tocsr()
    else:
        # 非對稱版本使用 D^(-1) A，讓每一列的鄰接權重依 degree 縮放。
        d = sp.diags(np.power(np.array(adj.sum(1)), -1).flatten(), 0)
        a_norm = d.dot(adj).tocsr()

    # 回傳 CSR 格式，方便後續的 sparse matrix 運算。
    return a_norm


# 使用位置：preprocess_adj_numpy、preprocess_adj_tensor，以及
# preprocess_adj_tensor_with_identity。
def normalize_adj_numpy(adj, symmetric=True):
    """將 dense numpy 鄰接矩陣轉成正規化形式。"""

    if symmetric:
        # dense 版本與 normalize_adj 的數學操作相同，只是用 np.diag 建立 D。
        d = np.diag(np.power(np.array(adj.sum(1)), -0.5).flatten(), 0)
        a_norm = adj.dot(d).transpose().dot(d)
    else:
        d = np.diag(np.power(np.array(adj.sum(1)), -1).flatten(), 0)
        a_norm = d.dot(adj)

    return a_norm


# [目前未使用] 使用位置：在目前專案程式碼中沒有找到直接呼叫點。
# 函式內部會呼叫 normalize_adj。
def preprocess_adj(adj, symmetric=True):
    """為 sparse 鄰接矩陣加入 self-loop，再進行正規化。"""

    # 加上單位矩陣代表每個節點保留自己的訊息，避免只有鄰居訊息。
    adj = adj + sp.eye(adj.shape[0])
    adj = normalize_adj(adj, symmetric)
    return adj


# [目前未使用] 使用位置：在目前專案程式碼中沒有找到直接呼叫點。
# 函式內部會呼叫 normalize_adj_numpy。
def preprocess_adj_numpy(adj, symmetric=True):
    """為 dense 鄰接矩陣加入 self-loop，再進行正規化。"""

    adj = adj + np.eye(adj.shape[0])
    adj = normalize_adj_numpy(adj, symmetric)
    return adj


# [目前未使用] 使用位置：在目前專案程式碼中沒有找到直接呼叫點。
# 若使用這個入口，函式內部會呼叫 normalize_adj_numpy。
def preprocess_adj_tensor(adj_tensor, symmetric=True):
    """逐筆預處理一批 dense 鄰接矩陣。

    預期輸入形狀為 (B, N, N)；每一筆圖都會獨立
    加入 self-loop 並正規化，最後重新堆疊成 numpy array。
    """

    adj_out_tensor = []
    for i in range(adj_tensor.shape[0]):
        # 取出第 i 筆樣本的鄰接矩陣，這裡不是沿節點維度做迴圈。
        adj = adj_tensor[i]
        adj = adj + np.eye(adj.shape[0])    # 加self loop
        adj = normalize_adj_numpy(adj, symmetric)
        adj_out_tensor.append(adj)

    adj_out_tensor = np.array(adj_out_tensor)
    return adj_out_tensor


# 使用位置：training.py 的 graph_conv_filter =
# preprocess_adj_tensor_with_identity(matrix)。
def preprocess_adj_tensor_with_identity(adj_tensor, symmetric=True):
    """建立供多圖卷積使用的兩組圖濾波器。

    每筆輸入圖先加入 self-loop 並正規化，接著在第 0 維串接：
    1. N x N 的單位矩陣（identity graph）
    2. N x N 的正規化鄰接矩陣

    因此輸出每筆資料的形狀為 (2N, N)，對應 training.py 中的
    num_filters = 2。
    """

    adj_out_tensor = []
    for i in range(adj_tensor.shape[0]):
        adj = adj_tensor[i]
        adj = adj + np.eye(adj.shape[0])
        adj = normalize_adj_numpy(adj, symmetric)

        # 將 identity graph 與原圖濾波器排在一起，供 graph_conv_op
        # 沿第 0 維切成多個 filter。
        adj = np.concatenate([np.eye(adj.shape[0]), adj], axis=0)
        adj_out_tensor.append(adj)

    adj_out_tensor = np.array(adj_out_tensor)
    return adj_out_tensor

import keras.backend as K
import tensorflow as tf


# ---------------------------------------------------------------------------
# 多圖卷積的核心運算
# ---------------------------------------------------------------------------
# 使用位置：MultiGraphCNN.call()；training.py 透過 MultiGraphCNN
# 間接使用這個核心運算。
def graph_conv_op(x, num_filters, graph_conv_filters, kernel):
    """先套用多個圖濾波器，再用 kernel 混合各 filter 的特徵。

    x 可以是：
    - rank 2：(節點數, 輸入特徵數)，供單筆圖資料使用。
    - rank 3：(批次數, 節點數, 輸入特徵數)，供批次資料使用。

    graph_conv_filters 的第 0 維預期包含 num_filters 個大小為
    節點數的區塊；例如 2 個 filter、26 個節點時，形狀會是 (52, 26)。
    """

    if len(x.get_shape()) == 2:
        # K.dot 後的形狀為 (num_filters * 節點數, 輸入特徵數)。
        # split 將不同 filter 的結果切開，再沿特徵維度串接，
        # 使每個節點同時保留所有圖濾波器產生的特徵。
        conv_op = K.dot(graph_conv_filters, x)
        conv_op = tf.split(conv_op, num_filters, axis=0)
        conv_op = K.concatenate(conv_op, axis=1)
    elif len(x.get_shape()) == 3:
        # 批次版本使用 batch_dot；此時 graph_conv_filters 也必須符合
        # Keras backend 對 batch 維度的要求。
        conv_op = K.batch_dot(graph_conv_filters, x)
        conv_op = tf.split(conv_op, num_filters, axis=1)
        conv_op = K.concatenate(conv_op, axis=2)
    else:
        # 其他 rank 無法對應這個 layer 預期的節點/特徵結構。
        raise ValueError('x must be either 2 or 3 dimension tensor'
                         'Got input shape: ' + str(x.get_shape()))

    # kernel 將 num_filters * input_dim 的串接特徵投影到輸出維度。
    conv_out = K.dot(conv_op, kernel)
    return conv_out

from keras import activations, initializers, constraints
from keras import regularizers
import keras.backend as K
from keras.engine.topology import Layer
import tensorflow as tf



# 使用位置：training.py 中 output1 到 output6 的每一組三層
# MultiGraphCNN(1, num_filters)。
class MultiGraphCNN(Layer):
    """對輸入節點特徵套用多組圖濾波器的 Keras layer。"""

    # 使用位置：建立每一個 MultiGraphCNN layer instance 時由 Keras 呼叫。
    def __init__(self,
                 output_dim,
                 num_filters,
                 activation=None,
                 use_bias=True,
                 kernel_initializer='glorot_uniform',
                 bias_initializer='zeros',
                 kernel_regularizer=None,
                 bias_regularizer=None,
                 activity_regularizer=None,
                 kernel_constraint=None,
                 bias_constraint=None,
                 **kwargs):
        # 先讓 Keras Layer 處理 name、dtype 等通用設定。
        super(MultiGraphCNN, self).__init__(**kwargs)

        # output_dim 是每個節點最後保留的特徵數；
        # num_filters 必須與 graph_conv_filters 的圖數量一致。
        self.output_dim = output_dim
        self.num_filters = num_filters

        # 將字串或 callable 轉成 Keras 實際可呼叫的物件。
        self.activation = activations.get(activation)
        self.use_bias = use_bias
        self.kernel_initializer = initializers.get(kernel_initializer)
        # 保留原始名稱，讓舊版 Keras 的序列化設定能正常工作。
        self.kernel_initializer.__name__ = kernel_initializer
        self.bias_initializer = initializers.get(bias_initializer)
        self.kernel_regularizer = regularizers.get(kernel_regularizer)
        self.bias_regularizer = regularizers.get(bias_regularizer)
        self.activity_regularizer = regularizers.get(activity_regularizer)
        self.kernel_constraint = constraints.get(kernel_constraint)
        self.bias_constraint = constraints.get(bias_constraint)

    # 使用位置：Keras 在 layer 第一次接上輸入 tensor 時自動呼叫。
    def build(self, input_shape):
        # input_shape 是 [節點特徵形狀, 圖濾波器形狀]。
        # graph_conv_filters 的列數應該是 num_filters * 節點數。
        if self.num_filters != int(input_shape[1][-2]/input_shape[1][-1]):
            raise ValueError('num_filters does not match with graph_conv_filters dimensions.')

        # 輸入特徵數取自節點特徵張量最後一維。
        self.input_dim = input_shape[0][-1]
        kernel_shape = (self.num_filters * self.input_dim, self.output_dim)

        # kernel 負責混合各個圖 filter 的輸出特徵。
        self.kernel = self.add_weight(shape=kernel_shape,
                                      initializer=self.kernel_initializer,
                                      name='kernel',
                                      regularizer=self.kernel_regularizer,
                                      constraint=self.kernel_constraint)
        if self.use_bias:
            # bias 會在所有節點的輸出特徵上共用。
            self.bias = self.add_weight(shape=(self.output_dim,),
                                        initializer=self.bias_initializer,
                                        name='bias',
                                        regularizer=self.bias_regularizer,
                                        constraint=self.bias_constraint)
        else:
            self.bias = None

        self.built = True

    # 使用位置：Keras 執行每一個 MultiGraphCNN 的前向傳播時自動呼叫。
    def call(self, inputs):
        # inputs[0] 是節點特徵，inputs[1] 是預先計算好的圖濾波器。
        output = graph_conv_op(inputs[0], self.num_filters, inputs[1], self.kernel)
        if self.use_bias:
            output = K.bias_add(output, self.bias)
        if self.activation is not None:
            # activation 放在圖卷積、bias 之後。
            output = self.activation(output)
        return output

    # 使用位置：Keras 舊版的 shape inference；training.py 沒有直接呼叫。
    def compute_output_shape(self, input_shape):
        # 節點數與批次維度沿用第一個輸入，最後一維改為 output_dim。
        output_shape = (input_shape[0][0], input_shape[0][1], self.output_dim)
        return output_shape

    # 使用位置：Keras 儲存/載入 layer 設定時使用；training.py 沒有直接呼叫。
    def get_config(self):
        # 將 layer 超參數轉成可序列化設定，供儲存/載入模型使用。
        config = {
            'output_dim': self.output_dim,
            'num_filters': self.num_filters,
            'activation': activations.serialize(self.activation),
            'use_bias': self.use_bias,
            'kernel_initializer': initializers.serialize(self.kernel_initializer),
            'bias_initializer': initializers.serialize(self.bias_initializer),
            'kernel_regularizer': regularizers.serialize(self.kernel_regularizer),
            'bias_regularizer': regularizers.serialize(self.bias_regularizer),
            'activity_regularizer': regularizers.serialize(self.activity_regularizer),
            'kernel_constraint': constraints.serialize(self.kernel_constraint),
            'bias_constraint': constraints.serialize(self.bias_constraint)
        }
        base_config = super(MultiGraphCNN, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


# ---------------------------------------------------------------------------
# 時間注意力層
# ---------------------------------------------------------------------------
# 這個 layer 學習每個感測器的時間波動調整權重。
from keras import backend as k
from keras.engine.topology import Layer


# 使用位置：training.py 的 t = timeattention(number_of_sensors)(tinput)。
class timeattention(Layer):
    """將過去 past_steps 個時間點壓縮成每個感測器的注意力權重。"""

    # 使用位置：training.py 建立時間注意力 layer instance 時由 Keras 呼叫。
    def __init__(self, output_dim, **kwargs):
        self.output_dim = output_dim
        super(timeattention, self).__init__(**kwargs)

    # 使用位置：Keras 在 layer 第一次接上 tinput 時自動呼叫。
    def build(self, input_shape):
        # kernelW 對每個感測器共用同一組時間權重。
        # past_steps 是外部全域變數；training.py 在建立 layer 前會設為 6。
        self.kernelW = self.add_weight(name='Wall', 
                                      shape=(past_steps, 1),
                                      initializer='uniform',
                                      trainable=True)

        super(timeattention, self).build(input_shape)  


    # 使用位置：Keras 對 tinput 做前向傳播時自動呼叫。
    def call(self, x):
        # x 的預期形狀為 (批次數, past_steps, 感測器數)。
        # Permute 將其改為 (批次數, 感測器數, past_steps)，
        # 讓每個感測器都能與 kernelW 做內積。
        # 注意：Permute 在原始檔案中未於此處匯入，需由外部執行環境提供。
        f=k.sigmoid(k.dot(Permute((2,1))(x),self.kernelW))

        # 保留原始除錯輸出，可在建模時觀察注意力張量形狀。
        print("f.shape",f.shape)

        # f 通常為 (批次數, 感測器數, 1)，training.py 之後會 Flatten。
        return f

    # 使用位置：Keras 舊版的 shape inference；training.py 沒有直接呼叫。
    def compute_output_shape(self, input_shape):
        # number_of_sensors 也是外部全域變數；實際輸出可能仍帶有最後的 1 維，
        # 因此 training.py 以 Flatten 將它整理成 (批次數, 感測器數)。
        return (None,number_of_sensors)
