# uv run python ch14/numpy_mlp.py
import numpy as np
from torchvision import datasets

# =========================
# 1. 超参数（和第三章的mlp.py一样）
# =========================
batch_size = 64
learning_rate = 0.01
epochs = 5
np.random.seed(0) # 固定随机种子，每次运行的结果都一样

# =========================
# 2. 数据（MNIST，只借用torchvision来读文件，之后全是NumPy）
# =========================
train = datasets.MNIST(root="./data", train=True, download=True)
test = datasets.MNIST(root="./data", train=False)
x_train = train.data.numpy().reshape(-1, 28 * 28) / 255.0  # 每行一张图片
y_train = train.targets.numpy()
x_test = test.data.numpy().reshape(-1, 28 * 28) / 255.0
y_test = test.targets.numpy()

# =========================
# 3. 模型（多层感知机：784 -> 300 -> 100 -> 10）
# =========================
def init_layer(n_in, n_out): # 和PyTorch的nn.Linear一样的初始化方法
    bound = 1 / np.sqrt(n_in)
    mat_w = np.random.uniform(-bound, bound, (n_in, n_out))
    vec_b = np.random.uniform(-bound, bound, n_out)
    return mat_w, vec_b

mat_w1, vec_b1 = init_layer(784, 300)
mat_w2, vec_b2 = init_layer(300, 100)
mat_w3, vec_b3 = init_layer(100, 10)
params = [mat_w1, vec_b1, mat_w2, vec_b2, mat_w3, vec_b3]

def forward(mat_x): # 前向：逐层计算，并记下中间结果，反向时要用
    mat_z1 = mat_x @ mat_w1 + vec_b1
    mat_h1 = np.maximum(0, mat_z1)      # ReLU
    mat_z2 = mat_h1 @ mat_w2 + vec_b2
    mat_h2 = np.maximum(0, mat_z2)      # ReLU
    mat_z3 = mat_h2 @ mat_w3 + vec_b3   # 输出层，不加激活函数
    return mat_z1, mat_h1, mat_z2, mat_h2, mat_z3

def softmax(mat_z): # 按行做Softmax
    mat_e = np.exp(mat_z - mat_z.max(axis=1, keepdims=True))
    return mat_e / mat_e.sum(axis=1, keepdims=True)

# 反向：从损失开始，逐层往回求导
def backward(mat_x, vec_y, mat_z1, mat_h1, mat_z2, mat_h2, mat_z3):
    n = len(mat_x)
    mat_p = softmax(mat_z3)
    loss = -np.log(mat_p[np.arange(n), vec_y]).mean()  # 交叉熵
    mat_dz3 = mat_p.copy()
    mat_dz3[np.arange(n), vec_y] -= 1   # Softmax + 交叉熵的导数
    mat_dz3 /= n
    mat_dw3, vec_db3 = mat_h2.T @ mat_dz3, mat_dz3.sum(axis=0)
    mat_dh2 = mat_dz3 @ mat_w3.T
    mat_dz2 = mat_dh2 * (mat_z2 > 0)    # ReLU的导数：大于0是1，否则是0
    mat_dw2, vec_db2 = mat_h1.T @ mat_dz2, mat_dz2.sum(axis=0)
    mat_dh1 = mat_dz2 @ mat_w2.T
    mat_dz1 = mat_dh1 * (mat_z1 > 0)
    mat_dw1, vec_db1 = mat_x.T @ mat_dz1, mat_dz1.sum(axis=0)
    return loss, [mat_dw1, vec_db1, mat_dw2, vec_db2, mat_dw3, vec_db3]

# =========================
# 4. 训练
# =========================
print(f"Parameters: {sum(p.size for p in params):,}")
for epoch in range(epochs):
    order = np.random.permutation(len(x_train))  # 每轮打乱顺序
    total_loss, steps = 0, 0
    for i in range(0, len(x_train), batch_size):
        idx = order[i:i + batch_size]
        mat_x, vec_y = x_train[idx], y_train[idx]
        loss, grads = backward(mat_x, vec_y, *forward(mat_x))
        for p, g in zip(params, grads):
            p -= learning_rate * g                   # 梯度下降
        total_loss, steps = total_loss + loss, steps + 1
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/steps:.4f}")

# =========================
# 5. 测试
# =========================
predicted = forward(x_test)[-1].argmax(axis=1)
print(f"Test Accuracy: {100 * (predicted == y_test).mean():.2f}%")
