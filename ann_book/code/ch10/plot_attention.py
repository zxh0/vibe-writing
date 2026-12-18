# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""第十章 · 画注意力热力图

先运行 `uv run python ch10/seq2seq_attn.py`，它会把一个例子的注意力权重
存到 `ch10/attention.json`。
画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch10/plot_attention.py

图写到本书的`images/ch10/attention.png`。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parents[2] / "images" / "ch10"

data = json.loads((HERE / "attention.json").read_text())
inp, out, w = data["input"], data["output"], data["weights"]
fig, ax = plt.subplots(figsize=(0.32 * len(inp) + 1.4, 0.32 * len(out) + 1.2),
                       dpi=200)
ax.imshow(w, cmap="Blues", vmin=0, vmax=1, aspect="equal")
ax.set_xticks(range(len(inp)), list(inp))  # 空格的刻度就是空白
ax.set_yticks(range(len(out)), list(out))
ax.tick_params(length=0)
ax.set_xlabel("输入")
ax.set_ylabel("输出")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "attention.png")
print(OUT / "attention.png")
