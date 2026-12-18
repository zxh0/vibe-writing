import numpy as np

def softmax(vec_x):
    vec_e = np.exp(vec_x - vec_x.max())
    return vec_e / vec_e.sum()

# 打分、Softmax、加权求和
def attend(vec_q, mat_h):
    vec_s = mat_h @ vec_q  # 每一行和vec_q做点积，得到一组分数
    vec_a = softmax(vec_s) # 分数变成权重，加起来等于1
    vec_c = vec_a @ mat_h  # 按权重把每一行加起来
    return vec_a, vec_c

# 编码器读了三个字符，每一步留下一个隐藏状态（每行一个）
mat_h = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])

# 解码器当前的状态：和第二个隐藏状态最像
vec_q = np.array([-1.0, 2.0])

vec_a, vec_c = attend(vec_q, mat_h)
print(vec_a.round(3))
print(vec_c.round(3))
