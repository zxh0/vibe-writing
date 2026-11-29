"""第十一章 · LoRA：冻结原来的权重，旁边加一条低秩支路

一个线性层原来是 y = x Wᵀ，W是(out, in)。LoRA不动W，旁边加两个小矩阵：

    A  (r, in)    先把x压到r维
    B  (out, r)   再放大回out维

    y = x Wᵀ + (α/r) · x Aᵀ Bᵀ

训练时只有A、B有梯度。B从0开始，所以刚挂上时，模型和原来一模一样。
训完以后，W + (α/r)·BA 还是一个(out, in)的矩阵，合并进去，模型就又变回
普通的线性层，存盘、推理都不用改。

    add_lora     把模型里指定名字的线性层换成LoRALinear，冻结其余参数
    merge_lora   把BA加回W，换回nn.Linear
    save_adapter / load_adapter   只存、只读A和B，外加r、α和加在哪些层
"""

import json
import math

import torch
from safetensors.torch import load_file, save_file
from torch import nn

# 简写 → 模型里线性层的名字
TARGETS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj",
           "gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r, alpha):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        # A随机：每一行是x要投影的一个方向。B为0：一开始支路的输出是0。
        self.A = nn.Parameter(torch.randn(r, in_f, device=dev)
                              / math.sqrt(in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def delta(self):
        """支路等价的那个(out, in)矩阵。"""
        return (self.B @ self.A) * self.scale


def lora_layers(model):
    """[(名字, LoRALinear), ...]"""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, LoRALinear)]


def add_lora(model, r=8, alpha=16, targets="q,k,v,o,gate,up,down"):
    """冻结整个模型，再把targets里的线性层换成LoRALinear。"""
    names = {TARGETS[t] for t in targets.split(",")}
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if name in names:
                    setattr(parent, name, LoRALinear(child, r, alpha))
    model.lora = {"r": r, "alpha": alpha, "targets": targets}
    return model


@torch.no_grad()
def merge_lora(model):
    """W ← W + (α/r)·BA，再把LoRALinear换回普通的nn.Linear。"""
    for name, m in lora_layers(model):
        m.base.weight += m.delta().to(m.base.weight.dtype)
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], m.base)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def save_adapter(model, out_dir):
    """只存A和B：adapter.safetensors，外加adapter.json。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, m in lora_layers(model):
        state[f"{name}.A"] = m.A.detach().float().cpu().contiguous()
        state[f"{name}.B"] = m.B.detach().float().cpu().contiguous()
    save_file(state, out_dir / "adapter.safetensors")
    (out_dir / "adapter.json").write_text(json.dumps(model.lora) + "\n")


@torch.no_grad()
def load_adapter(model, adapter_dir):
    """给一个普通模型挂上存好的LoRA；已经挂了同样形状的，就只换A和B。"""
    cfg = json.loads((adapter_dir / "adapter.json").read_text())
    if not lora_layers(model):
        add_lora(model, cfg["r"], cfg["alpha"], cfg["targets"])
    assert model.lora == cfg, (model.lora, cfg)
    state = load_file(adapter_dir / "adapter.safetensors")
    for name, m in lora_layers(model):
        m.A.copy_(state[f"{name}.A"])
        m.B.copy_(state[f"{name}.B"])
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
