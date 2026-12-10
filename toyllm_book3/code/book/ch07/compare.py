"""第七章：同一个问题，三套协议各跑几遍，看它们在线上差多少。

比三件事：首字延迟、事件个数、用量字段的取值。问题固定，不带工具，
避免模型随机走不同的路；每套协议跑三遍取中位数。

再比一件事：同一套工具定义（一个bash），三套协议的输入词元各是多少。
工具定义在不同协议里的写法不同，占的词元也不同。

用法：
    python3 compare.py            # 结果写到 data/results.json
"""
import json
import statistics
import time

import adapters

QUESTION = "用三句话说明什么是上下文窗口。"
TOOLS = [{
    "name": "bash",
    "description": "Run one shell command in the workspace and return its output.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}},
                   "required": ["command"]},
}]

ROUNDS = 3


def one(provider_name, tools):
    """跑一轮，返回这次关心的几个数。"""
    p = adapters.make(provider_name)
    p.setup("You are a coding agent.", tools)
    turn = p.ask(QUESTION)
    return {"provider": provider_name, "tools": bool(tools),
            "first": round(turn.first or 0, 3), "total": round(turn.total, 3),
            "events": turn.events, "usage": turn.usage,
            "thinking_chars": len(turn.thinking), "text_chars": len(turn.text),
            "finish": turn.finish}


def main():
    rows = []
    for name in ("chat", "messages", "responses"):
        for tools in (False, True):
            for _ in range(ROUNDS):
                row = one(name, TOOLS if tools else [])
                rows.append(row)
                print(name, "tools" if tools else "no-tools",
                      row["first"], row["total"], row["events"],
                      row["usage"], row["thinking_chars"])
    json.dump(rows, open("data/results.json", "w"), ensure_ascii=False, indent=1)

    print("\n=== 中位数 ===")
    for name in ("chat", "messages", "responses"):
        for tools in (False, True):
            sel = [r for r in rows if r["provider"] == name and r["tools"] == tools]
            med = {k: statistics.median([r[k] for r in sel])
                   for k in ("first", "total", "events")}
            inp = statistics.median([r["usage"]["input"] for r in sel])
            out = statistics.median([r["usage"]["output"] for r in sel])
            think = statistics.median([r["usage"]["thinking"] for r in sel])
            print(f"{name:9s} tools={tools!s:5s} 首字{med['first']:.2f}s "
                  f"整轮{med['total']:.2f}s 事件{med['events']:.0f} "
                  f"输入{inp:.0f} 输出{out:.0f} 思考{think:.0f}")


if __name__ == "__main__":
    main()
