"""第十三章：引擎里的kernel全部换成Triton写的。

TRITON_OPS里列出的函数名走Triton：逐元素和归约的在triton_kernels.py里，
linear、lm_head（decode时的矩阵乘向量）和attention在triton_matmul.py里。
默认全部打开，这时一步decode里除了取嵌入和写缓存，都是Triton写的；设成
空集，就是第11章全用CUDA的引擎，设成CH12，就是第12章的。

其余的开关和第11章一样：USE_KERNELS设成False，或者在CPU上，全部走
PyTorch原来的写法；PYTORCH_OPS里列出的名字仍然走PyTorch，默认放了
"gemm"，prefill时的线性层走cuBLAS，去掉它，就看TRITON_OPS里有没有
"gemm"，决定走Triton还是CUDA；FUSE合并qkv、gate_up以及残差加法和
RMSNorm；GraphDecoder把一步decode录进CUDA Graph。EXACT和几个ATTN_开关
只对CUDA版起作用。
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

import kernels

try:
    import triton_kernels as tk
    import triton_matmul as tm
except ImportError:            # 没装Triton（比如在Mac上）：只能走别的写法
    tk = tm = None

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "SmolLM2-135M"
USE_KERNELS = True     # False：全部走PyTorch原来的写法
PYTORCH_OPS = {"gemm"}  # 列在这里的函数名，仍然走PyTorch原来的写法
CH12 = {"silu_mul", "silu_mul_cat", "rope", "rms_norm", "add_rms_norm",
        "softmax"}
TRITON_OPS = CH12 | {"linear", "lm_head", "gemm", "attention"}  # 走Triton
EXACT = False          # True：像PyTorch那样舍入，和PyTorch逐位相同
RMS_KIND = "block"     # rms_norm："block"一个block一行，"warp"一个warp一行
SOFTMAX_KIND = "online"  # softmax："online"读两遍，"three"读三遍
GEMV_KIND = "vec"      # 矩阵乘向量："vec"向量化，"warp"，"thread"
GEMM_KIND = "auto"     # 矩阵乘矩阵：fp16用Tensor Core，其余用两级分块
ATTN_GQA = True        # 注意力：一个block算共用键值的一组查询头
ATTN_CHUNK = 256       # decode时每个block管几个键，0表示不分段
ATTN_AUTO = True       # True：decode时按缓存长度选，不看上面两个
SHORT_CACHE = 256      # 缓存不超过这么长时，算短的
FUSE = True            # 合并qkv、gate_up，以及残差加法和RMSNorm


def ours(name, x):
    """这一次的name要不要用自己写的kernel。"""
    return USE_KERNELS and name not in PYTORCH_OPS and x.is_cuda


def by_triton(name):
    return tk is not None and name in TRITON_OPS


# ---- 算子 ---------------------------------------------------------------
# 每个函数就是清单上的一项。形状里T是这一次喂进来的词元数，
# prefill时是提示词的长度，decode时是1；L是KV缓存里已有的长度。

def embedding(ids, w):
    """(T,) -> (T, 576)：按词元编号取出嵌入矩阵的行。"""
    return w[ids]


def rms_norm(x, w, eps):
    """(T, 576) -> (T, 576)。和transformers一样，先升到fp32算，再降回来。"""
    if ours("rms_norm", x):
        if by_triton("rms_norm"):
            return tk.rms_norm(x, w, eps)
        return kernels.rms_norm(x, w, eps, kind=RMS_KIND)
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dtype)


def linear(x, w):
    """(T, in) -> (T, out)。权重按(out, in)存放，所以是x乘w的转置。"""
    if ours("linear", x) and x.shape[0] == 1:
        if by_triton("linear"):
            return tm.gemv(x, w)
        return kernels.gemv(x, w, kind=GEMV_KIND)
    if ours("linear", x) and ours("gemm", x):
        if by_triton("gemm"):
            return tm.gemm(x, w)
        return kernels.gemm(x, w, kind=GEMM_KIND)
    return F.linear(x, w)


def rope(x, cos, sin):
    """(H, T, 64) -> (H, T, 64)：前32维和后32维两两配对旋转。"""
    if ours("rope", x):
        if by_triton("rope"):
            return tk.rope(x, cos, sin)
        return kernels.rope(x, cos, sin, exact=EXACT)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def cache_write(cache, x, pos):
    """把这一次的(3, T, 64)写进缓存的[pos, pos+T)，返回已有的(3, L, 64)。
    pos也可以是显存里的张量（录CUDA Graph时），这时返回整个缓存。"""
    if torch.is_tensor(pos):
        cache.index_copy_(1, pos, x)
        return cache
    T = x.shape[1]
    cache[:, pos:pos + T] = x
    return cache[:, :pos + T]


def attention(q, k, v, length=None):
    """q是(9, T, 64)，k和v是(3, L, 64)，返回(9, T, 64)。length不是None时，
    k和v是整个缓存，真正的长度是显存里的length（只有自己写的kernel支持）。

    9个查询头共用3组键值，每组给3个查询头用（GQA）。
    q的最后一个词元在位置L-1，第i个在位置L-T+i，它只能看到位置不超过
    自己的那些键，这就是因果掩码。decode时T=1，什么都不用遮。
    """
    H, T, d = q.shape
    if ours("attention", q):
        if by_triton("attention"):
            return tm.attention(q, k, v, 1 / d ** 0.5, length=length)
        gqa, chunk = ATTN_GQA, ATTN_CHUNK
        if ATTN_AUTO and T == 1:
            short = length is None and k.shape[1] <= SHORT_CACHE
            gqa, chunk = (False, 0) if short else (True, 64)
        return kernels.attention(q, k, v, 1 / d ** 0.5, gqa=gqa,
                                 chunk=chunk, length=length)
    assert length is None, "缓存长度在显存里时，要用自己写的注意力"
    L = k.shape[1]
    group = H // k.shape[0]
    k = k.repeat_interleave(group, dim=0)                 # (9, L, 64)
    v = v.repeat_interleave(group, dim=0)
    scores = q @ k.transpose(1, 2)                        # (9, T, L)
    probs = softmax(scores, 1 / d ** 0.5)
    return probs @ v                                      # (9, T, 64)


def softmax(scores, scale):
    """注意力分数(9, T, L) -> 概率(9, T, L)：先乘scale，T > 1时加因果掩码，
    再在fp32下做softmax。d = 64时scale是1/8，乘1/8和除以8的结果逐位相同。"""
    if ours("softmax", scores):
        if by_triton("softmax"):
            return tk.softmax(scores, scale)
        return kernels.softmax(scores, scale, kind=SOFTMAX_KIND)
    T, L = scores.shape[1:]
    scores = scores * scale
    if T > 1:
        mask = torch.ones(T, L, dtype=torch.bool, device=scores.device)
        mask = mask.triu(L - T + 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores.float(), dim=-1).to(scores.dtype)


def silu_mul(gate, up):
    """(T, 1536) -> (T, 1536)：SwiGLU里门控的那一半。"""
    if ours("silu_mul", gate):
        if by_triton("silu_mul"):
            return tk.silu_mul(gate, up)
        return kernels.silu_mul(gate, up, twice=EXACT)
    return F.silu(gate) * up


def add(x, h):
    """残差连接。"""
    return x + h


def add_rms_norm(x, d, w, eps):
    """残差连接加上紧跟着的RMSNorm，返回(x + d, RMSNorm(x + d))。"""
    if ours("add_rms_norm", x):
        # x原地加上d
        if by_triton("add_rms_norm"):
            return x, tk.add_rms_norm(x, d, w, eps)
        return x, kernels.add_rms_norm(x, d, w, eps)
    x = add(x, d)
    return x, rms_norm(x, w, eps)


def silu_mul_cat(gu):
    """(T, 3072) -> (T, 1536)：gate和up合成一个线性层以后的门控。"""
    if ours("silu_mul_cat", gu):
        if by_triton("silu_mul_cat"):
            return tk.silu_mul_cat(gu)
        return kernels.silu_mul_cat(gu, twice=EXACT)
    g, u = gu.chunk(2, dim=-1)
    return silu_mul(g, u)


def lm_head(x, w):
    """(T, 576) -> (T, 49152)：和嵌入共用一个矩阵。"""
    if ours("lm_head", x) and x.shape[0] == 1:
        if by_triton("lm_head"):
            return tm.gemv(x, w)
        return kernels.gemv(x, w, kind=GEMV_KIND)
    if ours("lm_head", x) and ours("gemm", x):
        if by_triton("gemm"):
            return tm.gemm(x, w)
        return kernels.gemm(x, w, kind=GEMM_KIND)
    return F.linear(x, w)


# 清单的顺序，trace_decode.py按这个顺序给每个函数贴标签
OPS = ["embedding", "rms_norm", "linear", "rope", "cache_write",
       "attention", "silu_mul", "add", "add_rms_norm", "silu_mul_cat",
       "lm_head"]


# ---- 模型 ---------------------------------------------------------------

class Config:
    def __init__(self, path):
        c = json.loads(Path(path).read_text())
        self.dim = c["hidden_size"]                       # 576
        self.n_layers = c["num_hidden_layers"]            # 30
        self.n_heads = c["num_attention_heads"]           # 9
        self.n_kv_heads = c["num_key_value_heads"]        # 3
        self.head_dim = self.dim // self.n_heads          # 64
        self.ffn_dim = c["intermediate_size"]             # 1536
        self.vocab = c["vocab_size"]                      # 49152
        self.eps = c["rms_norm_eps"]                      # 1e-5
        self.rope_theta = c["rope_theta"]                 # 100000
        assert c["tie_word_embeddings"]


class KVCache:
    """预先分配好最大长度的缓存，每层一对(3, max_len, 64)。"""

    def __init__(self, cfg, max_len, device, dtype):
        shape = (cfg.n_kv_heads, max_len, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype)
                  for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype)
                  for _ in range(cfg.n_layers)]
        self.length = 0


class Model:
    def __init__(self, model_dir=MODEL_DIR, device="cpu",
                 dtype=torch.float32, max_len=2048):
        model_dir = Path(model_dir)
        self.cfg = cfg = Config(model_dir / "config.json")
        self.device, self.dtype, self.max_len = device, dtype, max_len
        w = load_file(model_dir / "model.safetensors")    # 文件里是bf16
        self.w = {k: v.to(device=device, dtype=dtype) for k, v in w.items()}
        # 合并用的权重：q、k、v拼成(960, 576)，gate、up拼成(3072, 576)
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.w[p + "qkv"] = torch.cat(
                [self.w[a + n + "_proj.weight"] for n in "qkv"])
            self.w[p + "gate_up"] = torch.cat(
                [self.w[m + "gate_proj.weight"], self.w[m + "up_proj.weight"]])

        # RoPE的cos和sin表，在fp32下算好再转成模型的精度
        d = cfg.head_dim
        inv_freq = 1.0 / cfg.rope_theta ** (
            torch.arange(0, d, 2, dtype=torch.int64).float() / d)
        angles = torch.outer(torch.arange(max_len).float(), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)      # (max_len, 64)
        self.cos = angles.cos().to(device=device, dtype=dtype)
        self.sin = angles.sin().to(device=device, dtype=dtype)

    def new_cache(self):
        return KVCache(self.cfg, self.max_len, self.device, self.dtype)

    @torch.inference_mode()
    def forward(self, ids, cache, pos=None):
        """ids是(T,)，返回(T, 49152)的logits，并把这T个词元记进缓存。
        pos是显存里的位置(1,)时（只用于decode），位置和缓存长度都从显存里
        读，cache.length不变，这样一步decode可以录进CUDA Graph。"""
        cfg, w = self.cfg, self.w
        T = ids.shape[0]
        length = None
        if pos is None:
            pos = cache.length
            cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
            cache.length = pos + T
        else:
            cos, sin = self.cos[pos], self.sin[pos]       # (1, 64)
            length = (pos + 1).int()
        H, Hkv, d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

        x = embedding(ids, w["model.embed_tokens.weight"])
        h = rms_norm(x, w["model.layers.0.input_layernorm.weight"], cfg.eps)
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            # 注意力
            if FUSE:
                qkv = linear(h, w[p + "qkv"])             # (T, 960)
                q, k, v = qkv.split([H * d, Hkv * d, Hkv * d], dim=1)
            else:
                q = linear(h, w[p + "self_attn.q_proj.weight"])
                k = linear(h, w[p + "self_attn.k_proj.weight"])
                v = linear(h, w[p + "self_attn.v_proj.weight"])
            q = q.view(T, H, d).transpose(0, 1)
            k = k.view(T, Hkv, d).transpose(0, 1)
            v = v.view(T, Hkv, d).transpose(0, 1)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            k = cache_write(cache.k[i], k, pos)
            v = cache_write(cache.v[i], v, pos)
            o = attention(q, k, v, length)                # (9, T, 64)
            o = o.transpose(0, 1).reshape(T, cfg.dim)
            o = linear(o, w[p + "self_attn.o_proj.weight"])
            x, h = self.add_norm(x, o, w[p + "post_attention_layernorm.weight"])
            # 前馈网络
            if FUSE:
                a = silu_mul_cat(linear(h, w[p + "gate_up"]))
            else:
                g = linear(h, w[p + "mlp.gate_proj.weight"])
                u = linear(h, w[p + "mlp.up_proj.weight"])
                a = silu_mul(g, u)
            o = linear(a, w[p + "mlp.down_proj.weight"])
            # 残差加法，再接下一层开头的RMSNorm（最后一层接最后的RMSNorm）
            nxt = (f"model.layers.{i + 1}.input_layernorm.weight"
                   if i + 1 < cfg.n_layers else "model.norm.weight")
            x, h = self.add_norm(x, o, w[nxt])
        return lm_head(h, w["model.embed_tokens.weight"])

    def add_norm(self, x, o, wn):
        if FUSE:
            return add_rms_norm(x, o, wn, self.cfg.eps)
        x = add(x, o)
        return x, rms_norm(x, wn, self.cfg.eps)


class GraphDecoder:
    """把一步decode连同取argmax录进CUDA Graph，以后每步只重放一次。

    下一个词元的编号ids和它的位置pos都放在显存里：每次重放，图里的kernel
    读它们、算出下一个词元写回ids、再把pos加一。CPU这边每步只发一条命令。
    """

    def __init__(self, model, cache, first_id, pos):
        self.model, self.cache = model, cache
        dev = model.device
        with torch.inference_mode():
            self.ids = torch.tensor([first_id], device=dev)
            self.pos = torch.tensor([pos], device=dev)
            # 预热：先在旁路上跑几遍，再恢复ids和pos（缓存里第pos个位置
            # 写进去的东西，正式的第一步会重写）
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.step()
                    self.ids.fill_(first_id)
                    self.pos.fill_(pos)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.step()

    def step(self):
        logits = self.model.forward(self.ids, self.cache, pos=self.pos)
        self.ids.copy_(logits[-1].argmax().view(1))
        self.pos += 1


# ---- 生成 ---------------------------------------------------------------

def load_tokenizer(model_dir=MODEL_DIR):
    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


def generate(model, prompt_ids, n):
    """贪婪解码：先把提示词一次喂完（prefill），再一次喂一个（decode）。"""
    cache = model.new_cache()
    ids = torch.tensor(prompt_ids, device=model.device)
    out = []
    for _ in range(n):
        logits = model.forward(ids, cache)
        next_id = int(logits[-1].argmax())
        out.append(next_id)
        ids = torch.tensor([next_id], device=model.device)
    return out


def generate_graph(model, prompt_ids, n):
    """和generate一样的贪婪解码，但decode的每一步都重放CUDA Graph。
    只能在GPU上、用自己写的注意力。"""
    cache = model.new_cache()
    ids = torch.tensor(prompt_ids, device=model.device)
    first = int(model.forward(ids, cache)[-1].argmax())
    out = torch.empty(n, dtype=torch.long, device=model.device)
    out[0] = first
    dec = GraphDecoder(model, cache, first, len(prompt_ids))
    for t in range(1, n):
        dec.graph.replay()                     # 算出第t个词元，写进dec.ids
        out[t:t + 1].copy_(dec.ids)
    return out.tolist()

