"""第十章：注意力也换成了自己写的CUDA kernel，一个kernel算完。

在GPU上，silu_mul、rope、rms_norm、注意力，以及decode时的linear和lm_head
（矩阵乘向量），都调用kernels.py编译出来的kernel。prefill时的线性层，第九章
自己写的矩阵乘矩阵比cuBLAS慢，所以PYTORCH_OPS默认放了"gemm"，仍走cuBLAS。
注意力换成自己写的以后，softmax这个函数只在注意力走PyTorch时才用到。
在CPU上，或者把USE_KERNELS设成False，全部走PyTorch原来的写法，方便对比。
PYTORCH_OPS里列出的名字，即使USE_KERNELS为True，也走PyTorch原来的写法：
函数名之外，"gemm"表示多个词元时的线性层。EXACT设成True，silu_mul和rope
像PyTorch那样舍入；其余几个求和的顺序和PyTorch不同，做不到逐位相同。
RMS_KIND、SOFTMAX_KIND、GEMV_KIND、GEMM_KIND、ATTN_GQA、ATTN_CHUNK选各自
用哪一种kernel。

模型的每一步计算都写成一个模块级的小函数（embedding、rms_norm、linear……），
Model只负责按顺序调用它们。后面的章节要换掉哪一步，只换那一个函数。
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

import kernels

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "SmolLM2-135M"
USE_KERNELS = True     # False：全部走PyTorch原来的写法
PYTORCH_OPS = {"gemm"}  # 列在这里的函数名，仍然走PyTorch原来的写法
EXACT = False          # True：像PyTorch那样舍入，和PyTorch逐位相同
RMS_KIND = "block"     # rms_norm："block"一个block一行，"warp"一个warp一行
SOFTMAX_KIND = "online"  # softmax："online"读两遍，"three"读三遍
GEMV_KIND = "vec"      # 矩阵乘向量："vec"向量化，"warp"，"thread"
GEMM_KIND = "auto"     # 矩阵乘矩阵：fp16用Tensor Core，其余用两级分块
ATTN_GQA = True        # 注意力：一个block算共用键值的一组查询头
ATTN_CHUNK = 256       # decode时每个block管几个键，0表示不分段


def ours(name, x):
    """这一次的name要不要用自己写的kernel。"""
    return USE_KERNELS and name not in PYTORCH_OPS and x.is_cuda


# ---- 算子 ---------------------------------------------------------------
# 每个函数就是清单上的一项。形状里T是这一次喂进来的词元数，
# prefill时是提示词的长度，decode时是1；L是KV缓存里已有的长度。

def embedding(ids, w):
    """(T,) -> (T, 576)：按词元编号取出嵌入矩阵的行。"""
    return w[ids]


def rms_norm(x, w, eps):
    """(T, 576) -> (T, 576)。和transformers一样，先升到fp32算，再降回来。"""
    if ours("rms_norm", x):
        return kernels.rms_norm(x, w, eps, kind=RMS_KIND)
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dtype)


def linear(x, w):
    """(T, in) -> (T, out)。权重按(out, in)存放，所以是x乘w的转置。"""
    if ours("linear", x) and x.shape[0] == 1:
        return kernels.gemv(x, w, kind=GEMV_KIND)
    if ours("linear", x) and ours("gemm", x):
        return kernels.gemm(x, w, kind=GEMM_KIND)
    return F.linear(x, w)


def rope(x, cos, sin):
    """(H, T, 64) -> (H, T, 64)：前32维和后32维两两配对旋转。"""
    if ours("rope", x):
        return kernels.rope(x, cos, sin, exact=EXACT)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def cache_write(cache, x, pos):
    """把这一次的(3, T, 64)写进缓存的[pos, pos+T)，返回已有的(3, L, 64)。"""
    T = x.shape[1]
    cache[:, pos:pos + T] = x
    return cache[:, :pos + T]


def attention(q, k, v):
    """q是(9, T, 64)，k和v是(3, L, 64)，返回(9, T, 64)。

    9个查询头共用3组键值，每组给3个查询头用（GQA）。
    q的最后一个词元在位置L-1，第i个在位置L-T+i，它只能看到位置不超过
    自己的那些键，这就是因果掩码。decode时T=1，什么都不用遮。
    """
    H, T, d = q.shape
    if ours("attention", q):
        return kernels.attention(q, k, v, 1 / d ** 0.5, gqa=ATTN_GQA,
                                 chunk=ATTN_CHUNK)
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
        return kernels.silu_mul(gate, up, twice=EXACT)
    return F.silu(gate) * up


def add(x, h):
    """残差连接。"""
    return x + h


def lm_head(x, w):
    """(T, 576) -> (T, 49152)：和嵌入共用一个矩阵。"""
    if ours("lm_head", x) and x.shape[0] == 1:
        return kernels.gemv(x, w, kind=GEMV_KIND)
    if ours("lm_head", x) and ours("gemm", x):
        return kernels.gemm(x, w, kind=GEMM_KIND)
    return F.linear(x, w)


# 清单的顺序，trace_decode.py按这个顺序给每个函数贴标签
OPS = ["embedding", "rms_norm", "linear", "rope", "cache_write",
       "attention", "silu_mul", "add", "lm_head"]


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
    def forward(self, ids, cache):
        """ids是(T,)，返回(T, 49152)的logits，并把这T个词元记进缓存。"""
        cfg, w = self.cfg, self.w
        T, pos = ids.shape[0], cache.length
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]

        x = embedding(ids, w["model.embed_tokens.weight"])
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            # 注意力
            h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"])
            k = linear(h, w[p + "self_attn.k_proj.weight"])
            v = linear(h, w[p + "self_attn.v_proj.weight"])
            q = q.view(T, cfg.n_heads, cfg.head_dim).transpose(0, 1)
            k = k.view(T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
            v = v.view(T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            k = cache_write(cache.k[i], k, pos)
            v = cache_write(cache.v[i], v, pos)
            o = attention(q, k, v)                        # (9, T, 64)
            o = o.transpose(0, 1).reshape(T, cfg.dim)
            x = add(x, linear(o, w[p + "self_attn.o_proj.weight"]))
            # 前馈网络
            h = rms_norm(x, w[p + "post_attention_layernorm.weight"],
                         cfg.eps)
            g = linear(h, w[p + "mlp.gate_proj.weight"])
            u = linear(h, w[p + "mlp.up_proj.weight"])
            x = add(x, linear(silu_mul(g, u), w[p + "mlp.down_proj.weight"]))
        cache.length = pos + T

        x = rms_norm(x, w["model.norm.weight"], cfg.eps)
        return lm_head(x, w["model.embed_tokens.weight"])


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
