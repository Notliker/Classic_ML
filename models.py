import numpy as np
from collections import Counter


class Linear_regression():
    def __init__(self, lr=0.01, n_iter=100):
        self.lr = lr
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples = X.shape[0]
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0

        for epoch in range(self.n_iter):
            y_pred = np.dot(X, self.weights) + self.bias
            dw = 2/n_samples * np.dot(X.T, (y_pred-y)) 
            db = np.mean(2*(y_pred-y))
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
class Logistic_regression():
    def __init__(self, lr=0.01, n_iter=100):
        self.lr = lr
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        return 1/(1+np.exp(-z))

    def fit(self, X, y):
        n_samples = X.shape[0]
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0

        for epoch in range(self.n_iter):
            y_pred = self._sigmoid(np.dot(X, self.weights) + self.bias)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred-y)) 
            db = np.mean(y_pred-y)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        y_pred = self._sigmoid(np.dot(X, self.weights) + self.bias)
        return  np.where(y_pred>0.5, 1, 0)
    

class SoftmaxRegression():
    def __init__(self, lr=0.01, n_iter=100):
        self.lr = lr
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def _softmax(self, Z):
        exps = np.exp(Z - np.max(Z, axis=1, keepdims=True)) 
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, X, y):
        n_classes=np.max(y)+1
        n_samples = X.shape[0]
        n_features = X.shape[1]

        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros(n_classes)

        y_onehot = np.zeros((n_samples, n_classes))
        row_indices = np.arange(n_samples)
        y_onehot[row_indices, y] = 1

        for epoch in range(self.n_iter):
            y_pred = self._softmax(np.dot(X, self.weights) + self.bias)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred-y_onehot)) 
            db = 1/n_samples * np.sum(y_pred-y_onehot, axis=0)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        y_pred = self._softmax(np.dot(X, self.weights) + self.bias)
        return np.argmax(y_pred, axis=1)
    
class KNN():
    def __init__(self, k=3):
        self.k = k
    
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def _predict_one(self, x):
        distance = np.sqrt(np.sum((self.X_train - x)**2, axis=1))
        nearest = np.argsort(distance)[:self.k]
        cls_labels = self.y_train[nearest]
        most_common = Counter(cls_labels).most_common(1)
        return most_common[0][0]
    
    def predict(self, X):
        pred = [self._predict_one(x) for x in X]
        return np.array(pred)
    

def entropy(y):
    uni_cls, counts = np.unique(y, return_counts=True)
    prob = counts/len(y)
    return -np.sum(prob * np.log2(prob))

class Node:
    def __init__(self, feature=None, treshold=None, left=None, right=None, *, value=None):
        self.feature=feature
        self.treshold=treshold
        self.left=left
        self.right=right
        self.value=value

    def is_leaf_node(self):
        return self.value is not None
    
class Decision_tree:
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
    
    def fit(self, X, y):
        if self.n_features is None:
            self.n_features = X.shape[1]
        else:
            self.n_features = min(X.shape[1], self.n_features)

        self.root = self._grow_tree(X, y)

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _information_gain(self, y, X_column, split_thresh):
        parent_entropy = entropy(y)
        
        left_idxs, right_idxs = self._split(X_column, split_thresh)
        
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0
        
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        
        e_l = entropy(y[left_idxs]) 
        e_r = entropy(y[right_idxs]) 
        
        # (N_l/N)*E_l + (N_r/N)*E_r
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
        
        ig = parent_entropy - child_entropy
        return ig

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_thresh = None, None
        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            tresholds = np.unique(X_column)

            for treshold in tresholds:
                gain = self._information_gain(y, X_column, treshold)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = treshold

        return split_idx, split_thresh

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)

        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)

        best_feature, best_thresh = self._best_split(X, y, feat_idxs)
        
        if best_feature is None:
             most_common = Counter(y).most_common(1)[0][0]
             return Node(value=most_common)

        left_idxs, right_idxs = self._split(X[:, best_feature], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth+1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth+1)
        
        return Node(best_feature, best_thresh, left, right)
    
    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.treshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)
    
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    
def bootstrap_sample(X, y):
    n_samples = X.shape[0]
    idxs = np.random.choice(n_samples, n_samples, replace=True)
    return X[idxs], y[idxs]


class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees=[]

    def fit(self, X, y):
        self.trees=[]
        for _ in range(self.n_trees):
            X_sample, y_sample = bootstrap_sample(X, y)
            tree = Decision_tree(min_samples_split=self.min_samples_split, 
                                 max_depth=self.max_depth, 
                                 n_features=self.n_features)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        
    def _most_common_label(self, preds):
        return Counter(preds).most_common(1)[0][0]

    def predict(self, X):
        tree_predicts = np.array([tree.predict(X) for tree in self.trees]).T 
        y_predicts = [self._most_common_label(preds) for preds in tree_predicts]
        return np.array(y_predicts)
    

def variance(y):
    y_size = y.shape[0]
    return np.sum((np.mean(y) - y)**2) / y_size


class DecisionTreeRegressor:
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
    
    def fit(self, X, y):
        if self.n_features is None:
            self.n_features = X.shape[1]
        else:
            self.n_features = min(X.shape[1], self.n_features)

        self.root = self._grow_tree(X, y)

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _information_gain(self, y, X_column, split_thresh):
        parent_entropy = variance(y)
        
        left_idxs, right_idxs = self._split(X_column, split_thresh)
        
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0
        
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        
        e_l = variance(y[left_idxs]) 
        e_r = variance(y[right_idxs]) 
        
        # (N_l/N)*E_l + (N_r/N)*E_r
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
        
        ig = parent_entropy - child_entropy
        return ig

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_thresh = None, None
        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            tresholds = np.unique(X_column)

            for treshold in tresholds:
                gain = self._information_gain(y, X_column, treshold)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = treshold

        return split_idx, split_thresh

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = np.mean(y)
            return Node(value=leaf_value)

        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)

        best_feature, best_thresh = self._best_split(X, y, feat_idxs)
        
        if best_feature is None:
            leaf_value = np.mean(y)
            return Node(value=leaf_value)

        left_idxs, right_idxs = self._split(X[:, best_feature], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth+1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth+1)
        
        return Node(best_feature, best_thresh, left, right)
    
    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.treshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
    

class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.01, max_depth=3, min_split_samples=10):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_split_samples
        self.initial_prediction = None
        self.trees = []

    def fit(self, X, y):
        self.initial_prediction = np.mean(y)
        current_prediction = np.full(y.shape, self.initial_prediction)
        for _ in range(self.n_estimators):
            residuals = y - current_prediction
            tree = DecisionTreeRegressor(min_samples_split=self.min_samples_split, 
                                         max_depth=self.max_depth)
            tree.fit(X, residuals)
            prediction = tree.predict(X)
            current_prediction += prediction*self.learning_rate
            self.trees.append(tree)

    def predict(self, X):
        predictions = np.full(X.shape[0], self.initial_prediction)

        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
            
        return predictions


class GradientBoostingClassifier:
    def __init__(self, n_estimators=100, learning_rate=0.01, max_depth=3, min_split_samples=10):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_split_samples
        self.initial_prediction = None
        self.trees = []

    def _sigmoid(self, z):
        return 1/(1+np.exp(-z))

    def fit(self, X, y):
        prob = np.mean(y)
        self.initial_prediction = np.log(prob/(1-prob))
        current_prediction = np.full(y.shape, self.initial_prediction)
        for _ in range(self.n_estimators):
            residuals = y - self._sigmoid(current_prediction)
            tree = DecisionTreeRegressor(min_samples_split=self.min_samples_split, 
                                         max_depth=self.max_depth)
            tree.fit(X, residuals)
            prediction = tree.predict(X)
            current_prediction += prediction*self.learning_rate
            self.trees.append(tree)

    def predict(self, X):
        predictions = np.full(X.shape[0], self.initial_prediction)

        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)

        probs = self._sigmoid(predictions)
        cls = np.where(probs >= 0.5, 1, 0)
        return cls
    

class GradientBoostingClassifierMulticlass:
    def __init__(self, n_estimators=100, learning_rate=0.01, max_depth=3, min_split_samples=10):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_split_samples
        self.initial_prediction = None
        self.trees = []

    def _softmax(Z):
        exps = np.exp(Z - np.max(Z, axis=1, keepdims=True)) 
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, X, y):
            n_samples = X.shape[0]
            self.n_classes = len(np.unique(y))

            onehot_y = np.zeros((n_samples, self.n_classes))
            row_indices = np.arange(n_samples)
            onehot_y[row_indices, y] = 1

            current_predictions = np.zeros((n_samples, self.n_classes))

            for _ in range(self.n_estimators):
                class_trees = []
                probability = self._softmax(current_predictions)
                residuals = onehot_y - probability
                for k in range(self.n_classes):
                    res_k = residuals[:, k]
                    tree = Decision_tree(min_samples_split=self.min_samples_split, 
                                        max_depth=self.max_depth)
                    tree.fit(X, res_k)
                    update_k = tree.predict(X)
                    current_predictions[:, k] += self.learning_rate * update_k
                    class_trees.append(tree)
                self.trees.append(class_trees)

    def predict(self, X):
        predictions = np.zeros((X.shape[0], self.n_classes))

        for iter_tree in self.trees:
            for k, tree in enumerate(iter_tree):
                predictions[:, k] += self.learning_rate * tree.predict(X)

        return np.argmax(self._softmax(predictions), axis=1)
    

class KMeans:
    def __init__(self, K=5, max_iters = 100):
        self.K = K
        self.max_iters = max_iters

    def _closest_centroid(self, sample, centroids):
        best_dist = 1e10  
        best_idx = -1     
        
        for idx, centroid in enumerate(centroids):
            dist = np.sqrt(np.sum((sample - centroid)**2))   

            if dist < best_dist:
                best_dist = dist
                best_idx = idx 

        return best_idx

    def _update_centroids(self, clusters, X):
        centroids = np.zeros((self.K, X.shape[1]))

        for idx, cluster in enumerate(clusters):
            cluster_mean = np.mean(X[cluster], axis=0)
            centroids[idx] = cluster_mean

        return centroids

    def _get_cluster_labels(self, clusters, X):
        labels = np.empty(X.shape[0])
        for idx, cluster in enumerate(clusters):
            labels[cluster] = idx
        return labels

    def _create_clusters(self, X, centroids):
        clusters = [[] for _ in range(self.K)]
        for idx, sample in enumerate(X):
            centroid_idx = self._closest_centroid(sample, centroids)
            clusters[centroid_idx].append(idx)
        return clusters

    def fit(self, X):
        n_samples, n_features = X.shape
        idxs = np.random.choice(n_samples, self.K, replace=False)
        self.centroids = X[idxs]

        for _ in range(self.max_iters):
            clusters = self._create_clusters(X, self.centroids)
            new_centroids = self._update_centroids(clusters)
            if np.allclose(new_centroids, self.centroids):
                self.centroids = new_centroids
                break
        
        self.labels = self._get_cluster_labels(clusters, X)

    def predict(self, X):
        labels = []

        for sample in X:
            idx = self._closest_centroid(sample, self.centroids)
            labels.append(idx)

        return np.array(labels)
    

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        cov = np.cov(X_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        idxs = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idxs]
        self.components = eigenvectors[:, :self.n_components]

    def transform(self, X):
        X = X - self.mean
        return np.dot(X, self.components)




