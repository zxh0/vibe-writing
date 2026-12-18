import numpy as np

def softmax(mat_x): # 按行做Softmax
    mat_e = np.exp(mat_x - mat_x.max(axis=1, keepdims=True))
    return mat_e / mat_e.sum(axis=1, keepdims=True)

def calc_qkv(mat_w_q, mat_w_k, mat_w_v, mat_x):
    mat_q = mat_x @ mat_w_q
    mat_k = mat_x @ mat_w_k
    mat_v = mat_x @ mat_w_v
    return mat_q, mat_k, mat_v

def calc_score(mat_q, mat_k, mat_v, sqrt_d_k):
    mat_score = mat_q @ mat_k.T / sqrt_d_k
    return softmax(mat_score)

def calc_self_attention(mat_w_q, mat_w_k, mat_w_v, sqrt_d_k, mat_x):
    mat_q, mat_k, mat_v = calc_qkv(mat_w_q, mat_w_k, mat_w_v, mat_x)
    mat_score = calc_score(mat_q, mat_k, mat_v, sqrt_d_k)
    return mat_score @ mat_v

def new_head(mat_w_q, mat_w_k, mat_w_v, sqrt_d_k):
    return lambda mat_x: calc_self_attention(
        mat_w_q, mat_w_k, mat_w_v, sqrt_d_k, mat_x)

def new_multi_head(heads, mat_w_o):
    def multi_head(mat_x):
        mat_z_list = [head(mat_x) for head in heads]
        mat_z = np.concatenate(mat_z_list, axis=1)
        return mat_z @ mat_w_o
    return multi_head

def positional_encoding(n, d): # 第i行是第i个位置的位置向量
    mat_pe = np.zeros((n, d))
    for i in range(n):
        for j in range(0, d, 2):
            mat_pe[i, j] = np.sin(i / 10000 ** (j / d))
            mat_pe[i, j + 1] = np.cos(i / 10000 ** (j / d))
    return mat_pe

def layer_norm(mat_x): # 第五章的层归一化，每一行单独做
    mu = mat_x.mean(axis=1, keepdims=True)
    s = mat_x.std(axis=1, keepdims=True)
    return (mat_x - mu) / (s + 1e-5)

def new_feed_forward(mat_w1, vec_b1, mat_w2, vec_b2): # 两层MLP
    def feed_forward(mat_x):
        mat_h = np.maximum(0, mat_x @ mat_w1 + vec_b1)  # ReLU
        return mat_h @ mat_w2 + vec_b2
    return feed_forward

def new_encoder_layer(multi_head, feed_forward):
    def encoder_layer(mat_x):
        mat_x = layer_norm(mat_x + multi_head(mat_x))       # 残差 + 归一化
        return layer_norm(mat_x + feed_forward(mat_x))     # 残差 + 归一化
    return encoder_layer

def causal_mask(n): # 对角线右上方是负无穷大，其余是0
    return np.triu(np.full((n, n), -np.inf), k=1)

def calc_masked_score(mat_q, mat_k, sqrt_d_k):
    n = len(mat_q)
    mat_score = mat_q @ mat_k.T / sqrt_d_k + causal_mask(n)
    return softmax(mat_score)

# 两个头，词元向量是4维，每个头把它变成2维
np.random.seed(0)
heads = [new_head(np.random.randn(4, 2), np.random.randn(4, 2),
                  np.random.randn(4, 2), np.sqrt(2)) for _ in range(2)]
multi_head = new_multi_head(heads, np.random.randn(4, 4))

mat_x = np.random.randn(3, 4)  # 三个词元
print(multi_head(mat_x).round(2))
print(multi_head(mat_x[[2, 0, 1]]).round(2))  # 打乱顺序：第三个放到最前面

print(positional_encoding(3, 4).round(2))
print(calc_masked_score(mat_x, mat_x, 2).round(2))
