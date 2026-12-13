import numpy as np

def Add_Window_Horizon(data, window=3, horizon=1, single=False, target_offset=None):
    '''
    :param data: shape [B, ...]
    :param window:
    :param horizon: number of consecutive future steps in multi-step mode
    :param target_offset: 1-based future offset in single-target mode
    :return: X is [B, W, ...], Y is [B, H, ...]
    '''
    length = len(data)
    if window <= 0 or horizon <= 0:
        raise ValueError("window and horizon must be positive.")
    if target_offset is None:
        target_offset = horizon
    if target_offset <= 0:
        raise ValueError("target_offset must be positive.")
    end_index = length - window - (target_offset if single else horizon) + 1
    X = []      #windows
    Y = []      #horizon
    index = 0
    if single:
        while index < end_index:
            X.append(data[index:index+window])
            target_start = index + window + target_offset - 1
            Y.append(data[target_start:target_start + 1])
            index = index + 1
    else:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window:index+window+horizon])
            index = index + 1
    X = np.array(X)
    Y = np.array(Y)
    return X, Y

if __name__ == '__main__':
    from data.load_raw_data import Load_Sydney_Demand_Data
    path = '../data/1h_data_new3.csv'
    data = Load_Sydney_Demand_Data(path)
    print(data.shape)
    X, Y = Add_Window_Horizon(data, horizon=2)
    print(X.shape, Y.shape)


