import numpy as np

# vec_x => vec_y
def new_fc_layer(mat_w, vec_b, af):
    return lambda vec_x: af(mat_w @ vec_x + vec_b)

# vec_x, vec_h => vec_h'
def new_gate(mat_w_xh, mat_w_hh, vec_b_h, af):
    def gate(vec_x, vec_h):
        return af(mat_w_xh @ vec_x + mat_w_hh @ vec_h + vec_b_h)
    return gate

def new_lstm_layer(forget_gate, input_gate, output_gate, candidate_gate,
                   fc_layer):
    def layer(vec_x, vec_h, vec_c):
        vec_f = forget_gate(vec_x, vec_h)
        vec_i = input_gate(vec_x, vec_h)
        vec_o = output_gate(vec_x, vec_h)
        vec_c_hat = candidate_gate(vec_x, vec_h)
        vec_c_new = vec_f * vec_c + vec_i * vec_c_hat
        vec_h_new = vec_o * np.tanh(vec_c_new)
        vec_y = fc_layer(vec_h_new)
        return vec_y, vec_h_new, vec_c_new
    return layer

sigmoid = lambda vec_x: 1 / (1 + np.exp(-vec_x))
identity = lambda vec_x: vec_x
m = lambda v: np.array([[v]]) # 1×1矩阵
v = lambda v: np.array([v])   # 1维向量

# 简单RNN：只有一个门，新状态 = tanh(x + 0.5h)
rnn_gate = new_gate(m(1), m(0.5), v(0), np.tanh)

# LSTM：手工设置参数，让各个门的开关一目了然
lstm = new_lstm_layer(
    forget_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1：不忘
    input_gate=new_gate(m(10), m(0), v(-5), sigmoid),    # x=1时才打开
    output_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1
    candidate_gate=new_gate(m(1), m(0), v(0), np.tanh),  # 候选记忆
    fc_layer=new_fc_layer(m(1), v(0), identity))

vec_h_rnn = v(0)
vec_h, vec_c = v(0), v(0)
for t, x in enumerate([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]):
    vec_h_rnn = rnn_gate(v(x), vec_h_rnn)
    _, vec_h, vec_c = lstm(v(x), vec_h, vec_c)
    print(f"t{t}: x={x}, RNN h={vec_h_rnn[0]:.3f}, LSTM c={vec_c[0]:.3f}")
