"""第七章：数一数同一句话在三套协议里各被拆成多少个事件，都是些什么事件。

数的是线上的原样事件，不是拼好的碎片：Chat Completions全叫chunk，
Messages有八种名字，Responses有十一种。粒度不同，客户端要写的分支就不同。

用法（在本目录下）：
    python3 events.py       # 结果写到 data/events.json
"""
import json
import os
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")

QUESTION = "用四句话说明什么是上下文窗口，每句一行。"


def open_stream(path, body):
    headers = {"Content-Type": "application/json"}
    if path.startswith("/anthropic"):
        headers["x-api-key"] = KEY
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=headers)
    return urllib.request.urlopen(req)


def count(path, body, name_field="type"):
    counts = {}
    with open_stream(path, body) as resp:
        for lane in resp:
            line = lane.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                counts["[DONE]"] = counts.get("[DONE]", 0) + 1
                continue
            ev = json.loads(payload)
            kind = ev.get(name_field) or "chunk"
            counts[kind] = counts.get(kind, 0) + 1
    return counts


if __name__ == "__main__":
    out = {}
    out["chat"] = count("/chat/completions",
                        {"model": MODEL, "max_tokens": 512, "stream": True,
                         "messages": [{"role": "user", "content": QUESTION}]})
    out["messages"] = count("/anthropic/v1/messages",
                            {"model": MODEL, "max_tokens": 512, "stream": True,
                             "messages": [{"role": "user", "content": QUESTION}]})
    out["responses"] = count("/responses",
                             {"model": MODEL, "max_output_tokens": 512,
                              "stream": True, "input": QUESTION})
    json.dump(out, open("data/events.json", "w"), ensure_ascii=False, indent=1)
    for name, counts in out.items():
        total = sum(counts.values())
        print(f"{name:9s} 共{total:4d} 个事件，{len(counts)} 种：{counts}")
