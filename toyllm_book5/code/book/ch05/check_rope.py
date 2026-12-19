"""自己写的RoPE和PyTorch核对：逐位相同吗？离精确的答案有多远？

    python book/ch05/check_rope.py

decode（9个头、1个词元，位置128）和prefill（9个头、128个词元，位置从0
开始）两种形状，fp32和fp16。输入和引擎里一样，是(T, 9, 64)的数组转置
过来的视图。五种算法：PyTorch原来的写法；自己写的，照PyTorch舍入
（exact）；自己写的，默认（用FMA，只舍入一次）；不合并访存的版本
（exact）；不读表、在kernel里现算角度的版本。以fp64下用精确的角度算出
的结果为准。
"""

import torch

import kernels
import model as M
from gpu import pad

THETA, D, MAX_LEN = 100000.0, 64, 2048


def tables(dtype, device="cuda"):
    """和model.py建表的算法一样：fp32下算角度，再转成模型的精度。"""
    inv_freq = 1.0 / THETA ** (
        torch.arange(0, D, 2, dtype=torch.int64).float() / D)
    angles = torch.outer(torch.arange(MAX_LEN).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(device, dtype), angles.sin().to(device, dtype)


def exact_rope(x, pos):
    """fp64，角度也在fp64下算。"""
    T = x.shape[1]
    inv_freq = 1.0 / THETA ** (torch.arange(0, D, 2, dtype=torch.float64)
                               / D)
    angles = torch.outer(torch.arange(pos, pos + T, dtype=torch.float64),
                         inv_freq).to(x.device)
    angles = torch.cat((angles, angles), dim=-1)
    M.USE_KERNELS = False
    return M.rope(x.double(), angles.cos(), angles.sin())


def compare(dtype, T, pos):
    x = torch.randn(T, 9, D, device="cuda").to(dtype).transpose(0, 1)
    cos, sin = tables(dtype)
    c, s = cos[pos:pos + T], sin[pos:pos + T]
    truth = exact_rope(x, pos)
    M.USE_KERNELS = False
    ref = M.rope(x, c, s)
    outs = [("PyTorch", ref),
            ("自己写的，exact", kernels.rope(x, c, s, exact=True)),
            ("自己写的，默认", kernels.rope(x, c, s)),
            ("不合并，exact", kernels.rope(x, c, s, exact=True,
                                         coalesced=False)),
            ("现算角度", kernels.rope_compute(x, pos, THETA))]
    print(f"\n{str(dtype)[6:]}，(9, {T}, 64)，位置从{pos}开始，"
          f"一共{x.numel():,}个数")
    print(pad("算法", 18) + "和PyTorch不同    平均误差    最大误差")
    for name, out in outs:
        diff = int((out != ref).sum())
        err = (out.double() - truth).abs()
        print(f"{pad(name, 18)}{diff:>13,}{err.mean().item():>12.2e}"
              f"{err.max().item():>12.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        compare(dtype, 1, 128)
        compare(dtype, 128, 0)


if __name__ == "__main__":
    main()
