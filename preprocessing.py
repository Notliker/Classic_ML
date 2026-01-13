import numpy as np


class StandardScaler:
    def __init__(self):
        pass

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

    def transform(self, X):
        return (X - self.mean)/self.std
    

class MinMaxScaler:
    def __init__(self):
        pass

    def fit(self, X):
        self.min = np.min(X, axis=0)
        self.max = np.max(X, axis=0)

    def transform(self, X):
        return (X-self.min) / (self.max-self.min + 1e-8)