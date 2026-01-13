import numpy as np


# That's for regression
def mse(y_pred, y):
    y_size = y.shape[0]
    return np.sum((y_pred - y)**2) / y_size

def mse_grad(y_pred, y):
    N = y.shape[0]
    return 2/N * (y_pred-y)

def mae(y_pred, y):
    y_size = y.shape[0]
    return np.sum(np.abs(y_pred-y))/y_size

def huber_loss(y_pred, y, delta):
    error = np.abs(y_pred - y)
    mask = error <= delta
    quadratic = 0.5 * (y_pred - y)**2
    linear = delta * error - 0.5 * delta**2
    loss = np.where(mask, quadratic, linear)
    return np.mean(loss)  

# That's for classification
def bce(y_pred, y):    
    eps = 1e-15 
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y*np.log(y_pred)+(1-y)*np.log(1-y_pred))

def bce_grad(y_pred, y):
    eps = 1e-15 
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -(y / y_pred) + ((1 - y) / (1 - y_pred))

def cce(y_pred, y_onehot):
    # y_pred=(N,K) от softmax, y_onehot=(N,K)
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_onehot * np.log(y_pred), axis=1))


X = np.random.randint(-5, 5, size=100)
w = np.random.randint(-1, 1)

y = X.T.dot(w)
y_pred = X.T.dot(w) + np.random.randint(-1, 1, size=X.shape[0])

print(bce(y_pred, y))