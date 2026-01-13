import numpy as np

class Optimizer:
    def step(self, layer):
        raise NotImplementedError
    
class SGD(Optimizer):
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr = lr
        self.momentun = momentum
        self.velocities = {}

    def step(self, layer):
        layer_id = id(layer) 

        if layer_id not in self.velocities:
            self.velocities[layer_id] = {
                'W': np.zeros_like(layer.W),
                'b': np.zeros_like(layer.b)
            }
        
        v = self.velocities[layer_id]

        # Update weights
        v['W'] = self.momentun * v['W'] - self.lr * layer.dW
        layer.W += v['W']

        # Update Bias
        v['b'] = self.momentun * v['b'] - self.lr * layer.db
        layer.b += v['b']

class Adam(Optimizer):
    def __init__(self, lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, layer):
        self.t += 1
        layer_id = id(layer)

        if layer_id not in self.m:
            self.m[layer_id] = {'W': np.zeros_like(layer.W), 'b': np.zeros_like(layer.b)}
            self.v[layer_id] = {'W': np.zeros_like(layer.W), 'b': np.zeros_like(layer.b)}

        # Optimization for W and b
        for param_name in ['W', 'b']:
            grad = getattr(layer, 'd' + param_name)

            # Update moments
            self.m[layer_id][param_name] = self.beta1 * self.m[layer_id][param_name] + (1 - self.beta1) * grad
            self.v[layer_id][param_name] = self.beta2 * self.v[layer_id][param_name] + (1 - self.beta2) * (grad ** 2)

            # Bias correction
            m_hat = self.m[layer_id][param_name] / (1 - self.beta1 ** self.t)
            v_hat = self.v[layer_id][param_name] / (1 - self.beta2 ** self.t)
            
            # Update parameter
            param_update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            
            # Apply update (in-place)
            if param_name == 'W': 
                layer.W -= param_update
            else: 
                layer.b -= param_update