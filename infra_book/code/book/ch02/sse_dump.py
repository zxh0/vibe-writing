"""第二章：抓一次原始的流式响应，连同响应头和每一行的到达时间。

不解析、不拼接，服务端推回来的每一行（包括空行和注释行）都原样记下，
再统计相邻两个data行之间隔了多久。

用法（只用标准库，任何OpenAI兼容的接口都行）：
    export OPENAI_BASE_URL=https://api.deepseek.com
    export OPENAI_API_KEY=...
    export MODEL=deepseek-flash
    python3 sse_dump.py
结果打印出来，同时写到data/sse.json。
"""
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ["MODEL"]
PROMPT = "用三句话介绍一下长城。"
SHOW = 8    # 开头和结尾各打印多少行原文
WIDTH = 60  # 每行原文截断到多少字符，正文的代码块要放进80列


def render(record):
    """把一次抓包的结果排成正文里要贴的那段文字。"""
    status = record["status"]
    headers = record["headers"]
    lines = record["lines"]
    t_head = record["t_head"]
    out = [f"HTTP {status}，响应头在{t_head:.3f}秒时到达"]
    for k, v in headers.items():
        line = f"  {k}: {v}"
        if len(line) <= 78 or "," not in v:
            out.append(line)
            continue
        # 太长的头在逗号处折行，缩进对齐到值的开头
        indent = " " * (len(k) + 4)
        parts = [p.strip() for p in v.split(",")]
        cur = f"  {k}: "
        for i, part in enumerate(parts):
            piece = part + ("," if i < len(parts) - 1 else "")
            if len(cur) + len(piece) > 78 and cur.strip():
                out.append(cur.rstrip())
                cur = indent
            cur += piece
        out.append(cur)

    out.append(f"\n一共{len(lines)}行，开头{SHOW}行：")
    for t, line in lines[:SHOW]:
        out.append(f"  {t:7.3f}s  {line.rstrip()[:WIDTH]!r}")
    out.append(f"结尾{SHOW}行：")
    for t, line in lines[-SHOW:]:
        out.append(f"  {t:7.3f}s  {line.rstrip()[:WIDTH]!r}")

    data_t = [t for t, line in lines if line.startswith("data:")]
    gaps = [b - a for a, b in zip(data_t, data_t[1:])]
    if gaps:
        out.append(f"\ndata行{len(data_t)}个，第一个在{data_t[0]:.3f}秒，"
                   f"间隔中位数{statistics.median(gaps) * 1000:.1f}毫秒，"
                   f"最大{max(gaps) * 1000:.1f}毫秒")
    others = [line for _, line in lines
              if line.strip() and not line.startswith("data:")]
    out.append(f"既不是空行也不是data的行：{len(others)}个")
    return "\n".join(out)


def main():
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 300,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY})
    t0 = time.perf_counter()
    lines = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        status = resp.status
        headers = dict(resp.headers.items())
        t_head = time.perf_counter() - t0
        for raw in resp:
            lines.append((time.perf_counter() - t0, raw.decode()))

    record = {"meta": {"base_url": BASE_URL, "model": MODEL, "prompt": PROMPT,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S %z")},
              "status": status, "t_head": t_head, "headers": headers,
              "lines": lines}
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "sse.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(render(record))


if __name__ == "__main__":
    main()
