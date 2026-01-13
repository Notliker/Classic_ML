# activation functions
import numpy as np


def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    return np.maximum(0, z)

def relu_prime(z):
    return (z > 0).astype(float)

def softmax(Z):
    # Z=(N,K) логины, N примеров, K классов
    exps = np.exp(Z - np.max(Z, axis=1, keepdims=True)) 
    return exps / np.sum(exps, axis=1, keepdims=True)