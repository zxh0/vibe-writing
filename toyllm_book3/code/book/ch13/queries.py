"""第十三章：八道检索题。答案都在前十二章的代码里，每道题有一个唯一文件。

`needle`是答案里应当出现的关键字，`judge()`只看两件事：文件对不对、
关键字有没有。这两条都能机械检查，省得每跑一次都要人读一遍。
"""

QUERIES = [
    {
        "id": "q1",
        "chunk": "收到第{chunks}个chunk后主动断开",
        "q": "`--cancel-after` 让客户端收到第几个chunk后断开，打印的提示是什么？",
        "path": "ch06/stream.py",
        "needle": ["收到", "chunk"],
        "why": "取消分支里那句f-string",
    },
    {
        "id": "q2",
        "chunk": "{\"type\": \"tool_result\", \"tool_use_id\"",
        "q": "`MessagesProvider` 的哪个方法把多个 tool_result 合并成一条用户消息？",
        "path": "ch07/adapters.py",
        "needle": ["tool_results", "tool_result"],
        "why": "MessagesProvider的方法",
    },
    {
        "id": "q3",
        "chunk": "i -= 1",
        "q": "压缩对话时，`cut_point()` 如果落在 tool 消息上，往哪个方向退？",
        "path": "ch12/context.py",
        "needle": ["i -= 1", "i-=1", "往前"],
        "why": "cut_point的while循环",
    },
    {
        "id": "q4",
        "chunk": "changed = [i for i in range",
        "q": "`App.emit()` 里怎么决定哪几行要重写？",
        "path": "ch09/tui.py",
        "needle": ["prev", "changed"],
        "why": "App.emit里的changed列表",
    },
    {
        "id": "q5",
        "chunk": "target.relative_to(WORKSPACE)",
        "q": "`inside()` 用哪两个 Path 方法判断路径越界？",
        "path": "ch05/agent.py",
        "needle": ["resolve", "relative_to"],
        "why": "inside()两行关键",
    },
    {
        "id": "q6",
        "chunk": "MAX_LINE_CHARS = 2000",
        "q": "读文件工具单行最多给多少字符？",
        "path": "ch04/agent.py",
        "needle": ["2000", "MAX_LINE_CHARS"],
        "why": "文件开头那个常量",
    },
    {
        "id": "q7",
        "chunk": "TICK = 0.12",
        "q": "等待动画每多少秒换一帧，四个帧分别是什么？",
        "path": "ch08/spin.py",
        "needle": ["0.12", "TICK", "|/-"],
        "why": "TICK和FRAMES",
    },
    {
        "id": "q8",
        "chunk": "not content.startswith(\"error\")",
        "q": "裁剪旧的工具结果时，哪些结果不会被裁？",
        "path": "ch12/context.py",
        "needle": ["error", "400"],
        "why": "crop的shrinkable条件",
    },
]


def judge(answer, query):
    """返回(文件对不对, 关键字有没有)。文件名单独出现也算。"""
    text = (answer or "").lower()
    path = query["path"].lower()
    name = path.rsplit("/", 1)[-1]
    file_ok = path in text or name in text
    key_ok = any(n.lower() in text for n in query["needle"])
    return file_ok, key_ok
