"""第七章：同一句话，三套协议各流一次，记下每个碎片到达的时刻。

用途是画图：三条时间线并排，看得出三家的碎片粒度不同，思考与正文的分界也不同。

用法（在本目录下）：
    python3 streams.py      # 结果写到 data/streams.json
"""
import json
import time

import adapters

QUESTION = "用四句话说明什么是上下文窗口，每句一行。"


def run(name):
    marks = []

    def sink(kind, piece):
        marks.append((time.monotonic(), kind))

    p = adapters.make(name, sink=sink)
    p.setup("You are a coding agent.", [])
    turn = p.ask(QUESTION)
    t0 = marks[0][0] if marks else 0
    events = [[round(t - t0, 4), kind] for t, kind in marks]
    print(f"{name:9s} 事件{len(events):4d} 首字{turn.first:.2f}s 整轮{turn.total:.2f}s "
          f"输出{turn.usage['output']} 思考{turn.usage['thinking']}")
    return {"events": events, "first": turn.first, "total": turn.total,
            "usage": turn.usage, "chars": len(turn.text)}


if __name__ == "__main__":
    out = {name: run(name) for name in ("chat", "messages", "responses")}
    json.dump(out, open("data/streams.json", "w"), ensure_ascii=False, indent=1)
    print("wrote data/streams.json")
