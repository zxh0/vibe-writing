"""第七章：探一家的接口目录，看它开了几扇门、哪扇是它自己的形状。

正文里“三扇聊天门加一扇补全门”的说法来自这个脚本的输出。每个请求都很小，
只为了让服务端回一个形状，不看内容。

用法：
    python3 doors.py > data/doors.txt

环境变量和前面几章一样：OPENAI_BASE_URL、OPENAI_API_KEY、MODEL。
"""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")

CHAT = "/chat/completions"
MSG = "/anthropic/v1/messages"
RESP = "/responses"
FIM = "/beta/completions"


def post(path, body, extra=None):
    """发一个最小的请求，回状态码和解析后的对象。"""
    head = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
    head.update(extra or {})
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=head)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw[:200]


def show(path, body, extra=None):
    status, data = post(path, body, extra)
    print(f"== POST {path}")
    top = ", ".join(list(data)[:8]) if isinstance(data, dict) else str(data)[:80]
    print(f"{status} 顶层键：{top}")
    return status, data


chat_body = {"model": MODEL, "messages": [{"role": "user", "content": "说 OK"}],
             "max_tokens": 8}
msg_body = {"model": MODEL, "max_tokens": 8,
            "messages": [{"role": "user",
                          "content": [{"type": "text", "text": "说 OK"}]}]}
resp_body = {"model": MODEL, "input": "说 OK", "max_tokens": 24}
fim_body = {"model": MODEL, "prompt": "def add(a, b):\n",
            "suffix": "\n    return a + b\n", "max_tokens": 8}

# 1. 模型清单里写着兼容层自己的短处
req = urllib.request.Request(BASE + "/models",
                             headers={"Authorization": "Bearer " + KEY})
with urllib.request.urlopen(req, timeout=60) as r:
    models = json.loads(r.read().decode())
print("== GET /models")
print(f"200 模型：{', '.join(m['id'] for m in models['data'])}")
for m in models["data"]:
    caps = m.get("api_capabilities") or {}
    print(f"{m['id']} 的 api_capabilities：{json.dumps(caps, ensure_ascii=False)}")

# 2. 三扇聊天门
_, d = show(CHAT, chat_body)
print(f"   choices[0] 的键：{', '.join(d['choices'][0])}")
_, d = show(MSG, msg_body, {"anthropic-version": "2023-06-01"})
print(f"   content 块的类型：{[b.get('type') for b in d.get('content', [])]}")
_, d = show(RESP, resp_body)
print(f"   output 条目的类型：{[i.get('type') for i in d.get('output', [])]}")

# 3. 第四扇门：纯文本补全，不是聊天接口
s, d = show(FIM, fim_body)
if s == 200:
    print(f"   choices[0] 的键：{', '.join(d['choices'][0])}")
    print(f"   choices[0].text = {d['choices'][0]['text']!r}")

# 4. 不带 /beta 前缀去敲补全接口，服务端自己会说清楚
s, d = show("/completions", {"model": MODEL, "prompt": "hi", "max_tokens": 1})
if isinstance(d, dict) and "error" in d:
    print(f"   错误原文：{d['error'].get('message', '')[:120]}")
