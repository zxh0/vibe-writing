import numpy as np

def new_fc_layer(mat_w, vec_b, af):
    return lambda vec_x: af(mat_w @ vec_x + vec_b)

def new_residual(layer):
    return lambda vec_x: vec_x + layer(vec_x)

relu = lambda vec_x: np.maximum(vec_x, 0)

# 一个“什么都没学会”的全连接层：权重和偏置全是0
layer = new_fc_layer(np.zeros((3, 3)), np.zeros(3), relu)
res_layer = new_residual(layer)

vec_x = np.array([0.4, 0.5, 0.6])
print(layer(vec_x))     # [0. 0. 0.]
print(res_layer(vec_x)) # [0.4 0.5 0.6]
