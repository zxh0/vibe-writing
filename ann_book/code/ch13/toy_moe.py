import numpy as np

def softmax(vec_x):
    vec_e = np.exp(vec_x - vec_x.max())
    return vec_e / vec_e.sum()

def new_expert(mat_w): # 每个专家就是一个小小的全连接层
    return lambda vec_x: np.maximum(0, mat_w @ vec_x)

def new_moe(experts, mat_w_router, k):
    def moe(vec_x):
        vec_s = softmax(mat_w_router @ vec_x) # 路由器给每个专家打分
        vec_top = np.argsort(vec_s)[-k:]      # 挑出分数最高的k个专家
        vec_a = vec_s[vec_top] / vec_s[vec_top].sum() # 这k个专家的权重
        vec_y = sum(a * experts[i](vec_x) for i, a in zip(vec_top, vec_a))
        return vec_y, sorted(vec_top.tolist())
    return moe

# 8个专家，每次只用2个
np.random.seed(0)
experts = [new_expert(np.random.randn(4, 4)) for _ in range(8)]
moe = new_moe(experts, np.random.randn(8, 4), k=2)

for vec_x in [np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])]:
    vec_y, chosen = moe(vec_x)
    print(f"x={vec_x}, experts={chosen}, y={vec_y.round(2)}")
