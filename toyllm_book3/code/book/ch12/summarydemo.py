"""第十二章：压缩一次，看看摘要里剩下了什么。

跑六轮真实的活儿，然后强制压缩一次，把摘要原文存下来，
再拿任务里的几条硬规矩逐条去摘要里找：找到了，说明没丢；找不到，就是丢了。
结果写进 data/summary.txt。
"""
import json
import os

import agent
import bench
import context

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

# 任务里的硬规矩，压缩之后还该在摘要里或者最近几轮里找得到
RULES = ["空输入", "docs/api.md", "make check", "并列", "unittest"]


def main():
    os.makedirs(OUT, exist_ok=True)
    cwd = bench.fresh_ws("summary")
    messages = [{"role": "system", "content": agent.system_prompt(cwd, True)},
                {"role": "user", "content": bench.TASK}]
    state = {"note": ""}
    for rnd in range(1, 7):
        data = agent.turn(messages)
        msg = data["choices"][0]["message"]
        record = {"role": "assistant", "content": msg.get("content") or "",
                  "reasoning_content": msg.get("reasoning_content") or ""}
        if msg.get("tool_calls"):
            record["tool_calls"] = msg["tool_calls"]
        messages.append(record)
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = agent.call_tool(cwd, name, args, state)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        print(f"第 {rnd} 轮，历史 {len(messages)} 条，"
              f"输入 {data['usage']['prompt_tokens']} 词元", flush=True)

    before = context.size_of(messages)
    new, replaced, summary = context.compact(messages, agent.summarize, keep_recent=4)
    after = context.size_of(new)
    kept = {rule: (rule in summary) for rule in RULES}

    lines = [f"压缩前 {len(messages)} 条消息、{before} 字符；"
             f"换掉 {replaced} 条，留下 {len(new)} 条、{after} 字符", "",
             "摘要原文：", summary, "",
             "任务里的硬规矩还在不在摘要里："]
    for rule, ok in kept.items():
        lines.append(f"  {rule}: {'在' if ok else '不在——得看最近几轮还记不记得'}")
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
