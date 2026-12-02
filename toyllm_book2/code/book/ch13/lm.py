"""第十三章 · 打分器的核心：给一段续写算对数概率，或者让模型写

三个模型都用transformers读：SmolLM2-135M、Qwen3-0.6B，还有我们自己的
模型（第四章存的目录本来就是transformers认的Llama格式）。分词都直接用
目录里的tokenizer.json。这一章不讲模型怎么算，只讲分数怎么算，所以用
现成的。

    score      上文context之后接各个候选continuation，每个候选算一次
               log p(候选 | 上文)，即候选里每个词元的对数概率之和
    next_logp  上文之后，下一个词元是某几个词元的对数概率（字母选择题用）
    generate   贪婪解码写一段，遇到停止串就截断（生成题用）
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


class LM:
    def __init__(self, model_dir, device="cpu"):
        model_dir = Path(model_dir)
        self.device = device
        self.name = (model_dir.parent.name if model_dir.name == "model"
                     else model_dir.name)
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32).to(device).eval()
        cfg = json.loads((model_dir / "config.json").read_text())
        self.eos = cfg["eos_token_id"]
        self.max_len = min(cfg["max_position_embeddings"], 4096)
        tc = model_dir / "tokenizer_config.json"
        self.chat_template = (json.loads(tc.read_text()).get("chat_template")
                              if tc.exists() else None)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def split(self, context, continuation):
        """把上文和续写一起分词，再从中间切开。

        分开分词，边界上的词元可能和一起分时不一样（比如上文末尾的空格，
        一起分时会和续写的第一个词粘成一个词元）。所以整段一起分，上文占
        前面几个词元，剩下的都算续写。上文末尾的空格挪到续写开头，免得
        被单独切出来。
        """
        n = len(context) - len(context.rstrip(" "))
        if n:
            context, continuation = context[:-n], context[-n:] + continuation
        whole = self.encode(context + continuation)
        k = len(self.encode(context))
        return whole[:k], whole[k:]

    def pad_left(self, rows):
        """左边补齐。位置编号要从每行真正的第一个词元数起，所以单独给出。"""
        T = max(len(r) for r in rows)
        ids = torch.full((len(rows), T), self.eos)
        mask = torch.zeros((len(rows), T), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, T - len(r):] = torch.tensor(r)
            mask[i, T - len(r):] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def last_logits(self, rows, k):
        """几段长短不一的词元，左边补齐一起算，只要每行最后k个位置的logits。

        只算最后几个位置，是因为输出层很贵：Qwen3的词表有15万多个词元，
        输出层占了全模型四分之一的计算，几百个位置全算一遍，又慢又占内存。
        """
        ids, mask = self.pad_left(rows)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self.model(input_ids=ids, attention_mask=mask,
                         position_ids=pos, logits_to_keep=k)
        return out.logits.float()

    def score(self, context, continuations):
        """每个候选的(对数概率之和, 词元数)。"""
        pairs = [self.split(context, c) for c in continuations]
        rows = [(ctx + cont)[-self.max_len:] for ctx, cont in pairs]
        k = max(len(cont) for _, cont in pairs) + 1
        logp = F.log_softmax(self.last_logits(rows, k), dim=-1).cpu()
        out = []
        for i, (_, cont) in enumerate(pairs):
            # 左边补齐以后，每行都在最右边结束。倒数第j个输出预测倒数
            # 第j-1个词元；续写的n个词元由倒数第n+1到倒数第2个输出预测。
            n = len(cont)
            pos = torch.arange(k - n - 1, k - 1)
            out.append((logp[i, pos, torch.tensor(cont)].sum().item(), n))
        return out

    def next_logp(self, context, candidates):
        """上文之后，下一个词元分别是candidates（词元id）的对数概率。"""
        ids = self.encode(context)[-self.max_len:]
        logp = F.log_softmax(self.last_logits([ids], 1)[0, -1], dim=-1).cpu()
        return [logp[c].item() for c in candidates]

    @torch.no_grad()
    def generate(self, prompts, max_new, stop=()):
        """贪婪解码。prompts是几段文字，左边补齐，一起写。"""
        ids, mask = self.pad_left([self.encode(p) for p in prompts])
        T = ids.shape[1]
        out = self.model.generate(input_ids=ids, attention_mask=mask,
                                  max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=self.eos, eos_token_id=self.eos,
                                  top_p=None, top_k=None, temperature=None)
        texts = []
        for row in out[:, T:].tolist():
            text = self.tok.decode(row, skip_special_tokens=True)
            for s in stop:
                text = text.split(s)[0]
            texts.append(text)
        return texts
