"""第十四章：给第1章的引擎接上torch.compile。

plain.py是第1章的引擎，一个字没改。这里只把一步decode重新写了一遍，
让所有张量的形状在每一步都一样，编译一次就能一直用下去：

    缓存    每次都把整个缓存交给注意力，不再按当前长度切片
    位置    放在显存里的pos，不再是Python的整数
    掩码    还没写到的键，分数换成负无穷

算子仍然是plain.py里的那几个函数，这里没有一个手写的kernel。
"""

import torch

import plain as P


def cache_write(cache, x, pos):
    """把这个词元的(3, 1, 64)写进缓存的第pos个位置，返回整个缓存。"""
    cache.index_copy_(1, pos, x)
    return cache


def attention(q, k, v, pos):
    """和plain.attention的decode一样，只是k、v是整个缓存(3, max_len, 64)，
    位置在pos后面的键还没写过，要遮掉。"""
    H, _, d = q.shape
    group = H // k.shape[0]
    k = k.repeat_interleave(group, dim=0)                 # (9, max_len, 64)
    v = v.repeat_interleave(group, dim=0)
    scores = q @ k.transpose(1, 2) / d ** 0.5             # (9, 1, max_len)
    unseen = torch.arange(k.shape[1], device=q.device) > pos
    scores = scores.masked_fill(unseen, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return probs @ v                                      # (9, 1, 64)


def step(model, cache, ids, pos):
    """一步decode。ids和pos都是显存里的(1,)，返回logits和下一个词元。"""
    cfg, w = model.cfg, model.w
    cos, sin = model.cos[pos], model.sin[pos]             # (1, 64)
    x = P.embedding(ids, w["model.embed_tokens.weight"])
    for i in range(cfg.n_layers):
        p = f"model.layers.{i}."
        # 注意力
        h = P.rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
        q = P.linear(h, w[p + "self_attn.q_proj.weight"])
        k = P.linear(h, w[p + "self_attn.k_proj.weight"])
        v = P.linear(h, w[p + "self_attn.v_proj.weight"])
        q = q.view(1, cfg.n_heads, cfg.head_dim).transpose(0, 1)
        k = k.view(1, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
        v = v.view(1, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
        q, k = P.rope(q, cos, sin), P.rope(k, cos, sin)
        k = cache_write(cache.k[i], k, pos)
        v = cache_write(cache.v[i], v, pos)
        o = attention(q, k, v, pos).transpose(0, 1).reshape(1, cfg.dim)
        x = P.add(x, P.linear(o, w[p + "self_attn.o_proj.weight"]))
        # 前馈网络
        h = P.rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.eps)
        g = P.linear(h, w[p + "mlp.gate_proj.weight"])
        u = P.linear(h, w[p + "mlp.up_proj.weight"])
        x = P.add(x, P.linear(P.silu_mul(g, u),
                              w[p + "mlp.down_proj.weight"]))
    x = P.rms_norm(x, w["model.norm.weight"], cfg.eps)
    logits = P.lm_head(x, w["model.embed_tokens.weight"])
    return logits, logits[-1].argmax().view(1)


class Decoder:
    """编译好的一步decode，连同它用的缓存。

    mode是torch.compile的模式：None只融合kernel，一个一个发；
    "reduce-overhead"再把整步录进CUDA Graph；"max-autotune"还会试着用
    Triton写矩阵乘法，和cuBLAS比，挑快的。mode="eager"表示不编译。
    """

    def __init__(self, model, mode=None, max_len=256):
        self.model = model
        self.cache = P.KVCache(model.cfg, max_len, model.device, model.dtype)
        self.ids = torch.zeros(1, dtype=torch.long, device=model.device)
        self.pos = torch.zeros(1, dtype=torch.long, device=model.device)
        self.step = step
        if mode != "eager":
            # 权重和缓存的地址一直不变。告诉编译器，否则CUDA Graph每次
            # 重放之前，都要把它们当成新的输入处理
            for t in (*model.w.values(), model.cos, model.sin,
                      *self.cache.k, *self.cache.v):
                torch._dynamo.mark_static_address(t)
            self.step = torch.compile(step, mode=mode, fullgraph=True)

    @torch.no_grad()
    def prefill(self, prompt_ids):
        """提示词不编译，用第1章的引擎，结果写进同一个缓存。返回首个词元。"""
        self.cache.length = 0
        ids = torch.tensor(prompt_ids, device=self.model.device)
        first = self.model.forward(ids, self.cache)[-1].argmax()
        self.ids.copy_(first)
        self.pos.fill_(len(prompt_ids))
        return int(first)

    @torch.no_grad()
    def decode(self):
        """算出下一个词元，写进self.ids，返回logits。"""
        torch.compiler.cudagraph_mark_step_begin()     # 上一步的输出可以覆盖了
        logits, next_id = self.step(self.model, self.cache, self.ids, self.pos)
        self.ids.copy_(next_id)
        self.pos += 1
        return logits

    def generate(self, prompt_ids, n):
        """贪婪解码，和plain.generate的结果应该一样。"""
        assert len(prompt_ids) + n <= self.cache.k[0].shape[1]
        out = torch.empty(n, dtype=torch.long, device=self.model.device)
        out[0] = self.prefill(prompt_ids)
        for t in range(1, n):
            self.decode()
            out[t:t + 1].copy_(self.ids)
        return out.tolist()
