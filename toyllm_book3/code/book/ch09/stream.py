"""第九章：假装模型在说话，按固定节奏一帧一帧地喂给界面。

真跑一次网络请求，每次的节奏都不一样，没法比较「全量重画」和「差分重画」。
所以这一章的实验用一段写死的文本，按固定的步子切开：一帧来三五个字，
状态栏每帧动一下。字数、帧数、节奏都在这里定，重跑结果一样。
"""

# 一段模型的正文（中文，正好用来试两格宽的显示）
TEXT = (
    "这个 bug 出在 median 函数上。列表长度是偶数时，它取了中间两个元素里"
    "靠右的那个两次，所以 (3+7)/2 被算成了 (7+7)/2。改成取 xs[mid-1] 和 "
    "xs[mid] 再平均，测试就过了。顺手把空列表的情况也补上了，返回 None，"
    "调用方原来就在判 None，不用改。"
)

# 一轮工具输出：真产品会把它折起来，只留头尾
TOOL_OUT = [
    "$ python3 -m pytest -q",
    "....F.",
    "--- FAIL: test_median_even ---",
    "E   assert 7.0 == 5.0",
    "tests/test_stats.py:12: AssertionError",
    "1 failed, 5 passed in 0.04s",
]

SPIN = "|/-\\"

# 面板里已经有的内容：上一轮对话和折叠过的工具输出。
# 没有它，前几帧面板大半是空的，全量重画看着也不贵，比较就不公平了。
SEED = [
    ("", "› 修一下 stats.py 里 median 的 bug"),
    ("bold", "我先跑一遍测试，看是哪一条挂了。"),
    ("dim", "$ python3 -m pytest -q  →  1 failed, 5 passed in 0.04s"),
    ("dim", "$ sed -n '8,14p' stats.py  →  8  def median(xs):"),
    ("", "找到两处：偶数长度时取了中间靠右的元素两次，空列表没有处理。"),
    ("dim", "（工具输出 6 行，已折叠成 2 行）"),
    ("bold", "改完了，现在再跑一遍测试。"),
]


def frames(text=TEXT, per_frame=3):
    """把正文切成帧，一帧 (样式, 这一段文字, 已用的词元数)。"""
    for i in range(0, len(text), per_frame):
        piece = text[i:i + per_frame]
        yield piece, i // per_frame + 1


def status(i, tokens):
    """状态栏：转圈、在干什么、用了多少词元、走了多久。

    时间用帧数乘 50 毫秒算，不用真的等，重跑能对上。
    """
    return f"{SPIN[i % 4]} 正在生成 · {tokens} 词元 · {i * 0.05:.2f}s"
