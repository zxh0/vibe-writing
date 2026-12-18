import numpy as np

# 手写实现，用于逐步演示归一化的计算过程。
# NumPy 写法：(vec_x - vec_x.mean()) / np.sqrt(vec_x.var() + eps)
def normalize(vec_x: np.ndarray, eps=1e-5) -> np.ndarray:
    n = len(vec_x)
    mean = sum(vec_x) / n                        # 均值
    var = sum((x - mean) ** 2 for x in vec_x) / n # 方差
    return np.array([(x - mean) / (var + eps) ** 0.5 for x in vec_x])

def new_layer_norm(vec_gamma, vec_beta):
    return lambda vec_x: vec_gamma * normalize(vec_x) + vec_beta

layer_norm = new_layer_norm(np.ones(4), np.zeros(4))
vec_a = np.array([1, 2, 3, 4])
print(layer_norm(vec_a).round(3))       # [-1.342 -0.447  0.447  1.342]
print(layer_norm(vec_a * 100).round(3)) # [-1.342 -0.447  0.447  1.342]
