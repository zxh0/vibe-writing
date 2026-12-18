import numpy as np

def new_rnn_layer(mat_w_xh, mat_w_hh, mat_w_hy, vec_b_h, vec_b_y, vec_h, af):
    def rnn_layer(vec_x):
        nonlocal vec_h  # 声明使用外部的隐藏状态
        vec_h = af(mat_w_xh @ vec_x + mat_w_hh @ vec_h + vec_b_h)
        vec_y = af(mat_w_hy @ vec_h + vec_b_y)
        return vec_h, vec_y
    return rnn_layer

np.random.seed(0) # 固定随机种子，每次运行的结果都一样
_x, _h, _y = 3, 4, 2
mat_w_xh = np.random.randn(_h, _x) # 4×3
mat_w_hh = np.random.randn(_h, _h) # 4×4
mat_w_hy = np.random.randn(_y, _h) # 2×4
vec_b_h = np.random.randn(_h)      # 4×1
vec_b_y = np.random.randn(_y)      # 2×1
vec_h = np.zeros(_h)               # 4×1
vec_x = np.random.rand(_x)         # 3×1
layer = new_rnn_layer(mat_w_xh, mat_w_hh, mat_w_hy,
                      vec_b_h, vec_b_y, vec_h, np.tanh)
vec_h2, vec_y = layer(vec_x)
print(vec_h2, vec_y)

layer = new_rnn_layer(mat_w_xh, mat_w_hh, mat_w_hy,
                      vec_b_h, vec_b_y, vec_h, np.tanh)

for i in range(10):
    vec_x = np.random.rand(_x)
    vec_h, vec_y = layer(vec_x)
    print(f't{i}: x={vec_x.round(3)}, y={vec_y.round(3)}, h={vec_h.round(3)}')
