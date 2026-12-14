"""第三章：KV缓存有多大，以及按最大长度预留会浪费多少。

模型参数取自各模型在Hugging Face上的config.json（2026年12月读）。
每个数都按bf16算，一个数2字节。

用法：python3 kv_size.py
"""
import random

BYTES = 2
KV_MEMORY = 60 * 2**30   # 假设一张卡上留给KV缓存的显存：60GiB

# 名字: (层数, KV头数, 每个头的维度)，K和V各存一份
MHA_GQA = {
    "vicuna-7b-v1.5（MHA）": (32, 32, 128),
    "Qwen2.5-7B（GQA）": (28, 4, 128),
    "Qwen2.5-72B（GQA）": (80, 8, 128),
}
# DeepSeek-V3的MLA：每层每个token只存一个512维的压缩向量，
# 外加64维给RoPE用的K，K和V共用
DSV3_LAYERS, DSV3_LATENT, DSV3_ROPE = 61, 512, 64
# 如果不压缩：128个头，每个头的K是128+64维，V是128维
DSV3_HEADS, DSV3_K, DSV3_V = 128, 128 + 64, 128


def per_token():
    sizes = {name: 2 * layers * heads * dim * BYTES
             for name, (layers, heads, dim) in MHA_GQA.items()}
    sizes["DeepSeek-V3（MLA）"] = (DSV3_LAYERS * (DSV3_LATENT + DSV3_ROPE)
                                   * BYTES)
    sizes["DeepSeek-V3（假如不压缩）"] = (DSV3_LAYERS * DSV3_HEADS
                                         * (DSV3_K + DSV3_V) * BYTES)
    return sizes


def width(text):
    """终端里的显示宽度：中文字符占两格。"""
    return sum(2 if ord(c) > 127 else 1 for c in text)


def table():
    print("一  每个token的KV缓存，以及60GiB能装多少")
    head = "模型"
    print(f"{head}{' ' * (26 - width(head))}{'每token':>12}"
          f"{'4k上下文':>11}{'能装token':>13}")
    for name, size in per_token().items():
        pad = 26 - width(name)
        print(f"{name}{' ' * pad}{size / 1024:>9,.1f}KiB"
              f"{size * 4096 / 2**20:>9,.0f}MiB"
              f"{KV_MEMORY // size:>14,}")


def waste():
    print("\n二  按最大长度预留 vs 按页分配（1000个请求，最大长度8192）")
    rng = random.Random(2026)
    lengths = [min(8192, max(1, int(rng.lognormvariate(6.5, 1.0))))
               for _ in range(1000)]
    used = sum(lengths)
    reserved = 8192 * len(lengths)
    print(f"  实际用到的token：{used:,}，平均每个请求{used / 1000:.0f}个")
    print(f"  按最大长度预留：{reserved:,}，"
          f"浪费{1 - used / reserved:.1%}")
    for page in (16, 256):
        paged = sum(-(-n // page) * page for n in lengths)
        print(f"  每页{page:>3}个token：{paged:,}，"
              f"浪费{1 - used / paged:.1%}")


if __name__ == "__main__":
    table()
    waste()
