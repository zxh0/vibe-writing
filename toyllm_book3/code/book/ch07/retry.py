"""第七章：出错了怎么办。一个会随机抽搐的服务器，加上一个会退避的客户端。

抽搐是写死的：第一次429带Retry-After: 2，第二次429，再一次503，然后正常。
这样跑出来的重试间隔是真的量出来的，不是算出来的。

用法：
    python3 retry.py            # 跑一遍，打印每次尝试的时刻和间隔
    python3 retry.py --no-jitter  # 对照组：不加随机抖动
"""
import email.utils
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8766
# (状态码, Retry-After)。第一次说 2 秒，比客户端自己猜的 1 秒长，
# 这样从间隔就能看出它有没有听服务器。
FAILS = [(429, "2"), (429, None), (503, None)]
seen = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        seen.append(time.monotonic())
        n = len(seen) - 1
        if n < len(FAILS):
            code, after = FAILS[n]
            data = json.dumps({"error": {"message": f"injected {code}",
                                         "type": "server_error"}}).encode()
            self.send_response(code)
            if after is not None:
                self.send_header("Retry-After", after)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        data = json.dumps({"ok": True, "attempt": n + 1}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def parse_retry_after(value):
    """Retry-After 允许两种写法：秒数，或者 HTTP 日期。统一折成秒。"""
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)


def backoff(attempt, retry_after, jitter=True):
    """第attempt次失败了，等多久再试。

    服务器给了 Retry-After 就按它等，抖动只往后加，绝不提前：
    “等两秒”是下限，不是“平均两秒”。
    没给就自己猜：1、2、4、8秒，封顶30秒，再乘 0.5 到 1.0 的随机数。
    抖动是必须的：一批客户端同时被限流，没有抖动就会在同一毫秒一起重试。
    """
    if retry_after is not None:
        return retry_after + random.uniform(0, 0.5) if jitter else retry_after
    base = min(2 ** attempt, 30)
    return base * (0.5 + random.random() / 2) if jitter else base


def ask(url, jitter=True, max_attempts=6):
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(url, data=b"{}",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                return attempt + 1, json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                raise
            after = parse_retry_after(e.headers.get("Retry-After"))
            wait = backoff(attempt, after, jitter)
            told = "" if after is None else f"（Retry-After={after:g}）"
            print(f"  第{attempt + 1}次 {e.code}，等{wait:.2f}秒{told}")
            time.sleep(wait)
        except urllib.error.URLError as e:
            # 连接没建起来、超时、半路断开：没有响应，也先退避再试
            if attempt == max_attempts - 1:
                raise
            wait = backoff(attempt, None, jitter)
            print(f"  第{attempt + 1}次 没有响应（{e.reason}），等{wait:.2f}秒")
            time.sleep(wait)


if __name__ == "__main__":
    jitter = "--no-jitter" not in sys.argv
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    t0 = time.monotonic()
    attempts, body = ask(f"http://127.0.0.1:{PORT}/v1/chat/completions", jitter)
    print(f"成功：第{attempts}次，总共{time.monotonic() - t0:.2f}秒，"
          f"抖动{'开' if jitter else '关'}")
    print(f"服务器看到的请求时刻：{[round(t - t0, 2) for t in seen]}")
    srv.shutdown()
