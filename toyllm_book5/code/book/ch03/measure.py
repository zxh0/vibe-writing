"""量实际：每个算子在GPU上真正要多久，和count.py估的上限比。

    python book/ch03/measure.py --json /path/to/measure.json

decode的形状（T=1，缓存里129个词元），fp32和fp16各一遍。每个算子单独拿出来，
用model.py里同一个函数、模型里真实的权重，录进CUDA Graph里重放，量到的是
GPU执行它本身的时间，不含CPU发kernel的开销。再把一整步decode录进CUDA Graph，
和平常那样一个一个发的比。最后量两个“屋顶”：拷贝的带宽，以及一个大矩阵乘法
能达到的算力。
"""

import argparse
import json

import torch

import model as M
from count import PEAK, SIZE, ops
from gpu import default_device, graph_time, med, pad, rpad, time_host, us

CONTEXT = 128


def op_calls(m, dev, dtype):
    """每个算子一个无参数的函数，形状和decode时一样。"""
    cfg, w = m.cfg, m.w
    L = CONTEXT + 1
    p = "model.layers.0."
    r = lambda *s: torch.randn(*s, device=dev, dtype=dtype)    # noqa: E731
    x, x_f = r(1, cfg.dim), r(1, cfg.ffn_dim)
    q, k = r(cfg.n_heads, 1, cfg.head_dim), r(cfg.n_kv_heads, 1, cfg.head_dim)
    K = r(cfg.n_kv_heads, L, cfg.head_dim)
    V = r(cfg.n_kv_heads, L, cfg.head_dim)
    cache = torch.zeros(cfg.n_kv_heads, m.max_len, cfg.head_dim,
                        device=dev, dtype=dtype)
    cos, sin = m.cos[CONTEXT:L], m.sin[CONTEXT:L]
    ids = torch.tensor([42], device=dev)
    emb = w["model.embed_tokens.weight"]
    lin = {name: w[p + key] for name, key in (
        ("linear q", "self_attn.q_proj.weight"),
        ("linear k", "self_attn.k_proj.weight"),
        ("linear v", "self_attn.v_proj.weight"),
        ("linear o", "self_attn.o_proj.weight"),
        ("linear gate", "mlp.gate_proj.weight"),
        ("linear up", "mlp.up_proj.weight"),
        ("linear down", "mlp.down_proj.weight"))}
    calls = {
        "embedding": lambda: M.embedding(ids, emb),
        "rms_norm": lambda: M.rms_norm(x, w[p + "input_layernorm.weight"],
                                       cfg.eps),
        "rope q": lambda: M.rope(q, cos, sin),
        "rope k": lambda: M.rope(k, cos, sin),
        "cache_write": lambda: M.cache_write(cache, k, CONTEXT),
        "attention": lambda: M.attention(q, K, V),
        "silu_mul": lambda: M.silu_mul(x_f, x_f),
        "add": lambda: M.add(x, x),
        "lm_head": lambda: M.lm_head(x, emb),
    }
    for name, wt in lin.items():
        xin = x_f if name == "linear down" else x
        calls[name] = (lambda xin=xin, wt=wt: M.linear(xin, wt))
    return calls


def step_times(m, dev):
    """一整步decode：平常那样一个一个发，和录进CUDA Graph里重放。"""
    cache = m.new_cache()
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, m.cfg.vocab, (CONTEXT,), generator=g).to(dev)
    m.forward(prompt, cache)
    one = torch.tensor([42], device=dev)

    def step():
        cache.length = CONTEXT                  # 每次都写同一个位置
        m.forward(one, cache)
    eager = med(time_host(step, dev, reps=20))
    graph = graph_time(step, dev, n=1, reps=20)
    return eager, graph


def roofs(dev, dtype):
    """拷贝512MiB的带宽；4096x4096矩阵乘法的算力。"""
    x = torch.empty(128 << 20, device=dev)
    y = torch.empty_like(x)
    bw = 2 * x.numel() * 4 / graph_time(lambda: y.copy_(x), dev, n=5)
    a = torch.randn(4096, 4096, device=dev, dtype=dtype)
    flops = 2 * 4096**3 / graph_time(lambda: a @ a, dev, n=5)
    return bw, flops


def matmul_by_T(m, dev, name, bw, peak):
    """gate那个线性层（576到1536），一次喂T个词元：T越大，算术强度越高。"""
    W = m.w["model.layers.0.mlp.gate_proj.weight"]
    d, f, size = m.cfg.dim, m.cfg.ffn_dim, SIZE[name]
    print(f"\nlinear gate（{d}到{f}），一次喂T个词元")
    print(rpad("T", 6) + rpad("强度", 8) + rpad("上限", 10) + rpad("实测", 10)
          + rpad("实测/上限", 10) + rpad("TFLOPS", 9))
    rows = []
    for T in (1, 4, 16, 64, 256, 1024, 4096):
        x = torch.randn(T, d, device=dev, dtype=m.dtype)
        flops = 2 * T * d * f
        nbytes = (T * d + d * f + T * f) * size
        lo = max(nbytes / bw, flops / peak)
        t = graph_time(lambda: M.linear(x, W), dev, n=10)
        rows.append({"T": T, "flops": flops, "bytes": nbytes, "bound": lo,
                     "seconds": t})
        print(f"{T:>6}{flops / nbytes:>8.1f}{us(lo):>10}{us(t):>10}"
              f"{t / lo:>9.1f}x{flops / t / 1e12:>9.2f}")
    return rows


def run(dev, name):
    dtype = getattr(torch, name)
    m = M.Model(device=dev, dtype=dtype)
    calls = op_calls(m, dev, dtype)
    bw_meas, flops_meas = roofs(dev, dtype)
    bw, peak = 239e9, PEAK[name]
    print(f"\n{dev}，{name}，decode（T=1，L={CONTEXT + 1}）")
    print(f"实测屋顶：拷贝带宽 {bw_meas / 1e9:.0f}GB/s，"
          f"4096x4096矩阵乘法 {flops_meas / 1e12:.2f}TFLOPS")
    print(pad("算子", 13) + rpad("次数", 4) + rpad("上限/次", 10)
          + rpad("实测/次", 10) + rpad("实测/上限", 10) + rpad("合计实测", 10))
    rows, est, bound = [], 0.0, 0.0
    for op, count, flops, elems in ops(m.cfg, 1, CONTEXT + 1):
        lo = max(elems * SIZE[name] / bw, flops / peak)
        t = graph_time(calls[op], dev)
        est += count * t
        bound += count * lo
        rows.append({"op": op, "count": count, "flops": flops,
                     "bytes": elems * SIZE[name], "bound": lo, "seconds": t})
        print(f"{op:<13}{count:>4}{us(lo):>10}{us(t):>10}{t / lo:>9.1f}x"
              f"{us(count * t):>10}")
    gemm = matmul_by_T(m, dev, name, bw, peak)
    eager, graph = step_times(m, dev)
    print(f"\n一步decode的上限（各算子之和）    {us(bound)}")
    print(f"各算子单独实测，按次数加起来      {us(est)}")
    print(f"整步录进CUDA Graph重放            {us(graph)}")
    print(f"平常那样一个一个发                {us(eager)}")
    return {"dtype": name, "bw": bw_meas, "flops": flops_meas, "ops": rows,
            "gemm": gemm, "bound": bound, "sum": est, "graph": graph,
            "eager": eager}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtypes", default="float32,float16")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = [run(args.device, d) for d in args.dtypes.split(",")]
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"\n存到了 {args.json}")


if __name__ == "__main__":
    main()
