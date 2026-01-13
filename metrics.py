import numpy as np

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def precision(y_true, y_pred):
    return np.sum(y_true*y_pred)/np.sum(y_pred) if np.sum(y_pred) > 0 else 0

def recall(y_true, y_pred):
    return np.sum(y_true*y_pred)/np.sum(y_true) if np.sum(y_true) > 0 else 0

def f1(y_true, y_pred):
    P = precision(y_true, y_pred)
    R = recall(y_true, y_pred)
    return (2*P*R)/(P+R) if P+R > 0 else 0