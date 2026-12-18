import numpy as np

def new_fc_layer(mat_w, vec_b, af):
    return lambda vec_x: af(mat_w @ vec_x + vec_b)

def new_gate(mat_w_xh, mat_w_hh, vec_b_h, af):
    def gate(vec_x, vec_h):
        return af(mat_w_xh @ vec_x + mat_w_hh @ vec_h + vec_b_h)
    return gate

def new_gru_layer(update_gate, reset_gate, candidate_gate, fc_layer):
    def layer(vec_x, vec_h):
        vec_z = update_gate(vec_x, vec_h)
        vec_r = reset_gate(vec_x, vec_h)
        vec_h_hat = candidate_gate(vec_x, vec_r * vec_h)
        vec_h_new = (1 - vec_z) * vec_h + vec_z * vec_h_hat
        vec_y = fc_layer(vec_h_new)
        return vec_y, vec_h_new
    return layer

sigmoid = lambda vec_x: 1 / (1 + np.exp(-vec_x))
identity = lambda vec_x: vec_x
m = lambda v: np.array([[v]]) # 1×1矩阵
v = lambda v: np.array([v])   # 1维向量

# GRU：手工设置参数，和LSTM的例子做同样的事
gru = new_gru_layer(
    update_gate=new_gate(m(10), m(0), v(-5), sigmoid),  # x=1时才更新
    reset_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1
    candidate_gate=new_gate(m(1), m(0), v(0), np.tanh), # 候选状态
    fc_layer=new_fc_layer(m(1), v(0), identity))

vec_h = v(0)
for t, x in enumerate([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]):
    _, vec_h = gru(v(x), vec_h)
    print(f"t{t}: x={x}, GRU h={vec_h[0]:.3f}")
