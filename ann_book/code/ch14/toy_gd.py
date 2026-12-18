import numpy as np

# 五个点，都在第一章那条直线 y = 3x + 4 上
vec_x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
vec_y = 3 * vec_x + 4

w, b = 0.0, 0.0    # 从一条随便猜的直线开始
learning_rate = 0.05

for step in range(1, 501):
    vec_y_hat = w * vec_x + b                  # 前向：算出预测值
    vec_e = vec_y_hat - vec_y                  # 每个点差了多少
    loss = (vec_e ** 2).mean()                 # 均方误差
    dw = (2 * vec_e * vec_x).mean()            # 损失对w的导数
    db = (2 * vec_e).mean()                    # 损失对b的导数
    w, b = w - learning_rate * dw, b - learning_rate * db  # 往下坡走一步
    if step in (1, 2, 3, 10, 50, 100, 500):
        print(f"step {step:3d}: w={w:.3f}, b={b:.3f}, loss={loss:.4f}")
