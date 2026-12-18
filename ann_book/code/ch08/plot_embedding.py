# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""第八章 · 把四个手工造的词嵌入画成三维空间里的点

画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch08/plot_embedding.py

图写到本书的`images/ch08/embedding.png`。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[2] / "images" / "ch08" / "embedding.png"

WORDS = {
    "cat": (0.9, 0.1, 0.8),
    "dog": (0.8, 0.2, 0.9),
    "one": (0.1, 0.9, 0.0),
    "two": (0.2, 0.8, 0.1),
}

fig = plt.figure(figsize=(6, 5.4), dpi=200)
ax = fig.add_subplot(projection="3d")
for word, (x, y, z) in WORDS.items():
    color = "#d62728" if word in ("cat", "dog") else "#1f77b4"
    ax.scatter(x, y, z, s=60, color=color, depthshade=False)
    ax.plot([x, x], [y, y], [0, z], color=color, lw=0.8, ls="--")
    dz = -0.12 if word == "one" else 0.05  # one和two挨得太近，标签一上一下
    ax.text(x + 0.03, y, z + dz, word, fontsize=13)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_zlim(0, 1)
ax.set_xlabel("像动物", labelpad=6)
ax.set_ylabel("像数字", labelpad=6)
ax.set_zlabel("适合当宠物", labelpad=6)
ax.view_init(elev=22, azim=-55)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print(OUT)
