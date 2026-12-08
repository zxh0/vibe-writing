"""第七章：出错了怎么办。一个会随机抽搐的服务器，加上一个会退避的客户端。

抽搐是写死的：前两次429（第二次带Retry-After），一次503，然后正常。
这样跑出来的重试间隔是真的量出来的，不是算出来的。

用法：
    python3 retry.py            # 跑一遍，打印每次尝试的时刻和间隔
    python3 retry.py --no-jitter  # 对照组：不加随机抖动
"""
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8766
FAILS = [(429, 1), (429, 2), (503, 0)]     # (状态码, Retry-After)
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
            if after:
                self.send_header("Retry-After", str(after))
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


def backoff(attempt, retry_after, jitter=True):
    """第attempt次失败了，等多久再试。

    指数退避：1、2、4、8秒，封顶30秒。抖动是必须的：一批客户端同时被限流，
    没有抖动就会在同一时刻一起重试，把服务器再打一遍。
    服务器给了Retry-After就听它的，那比我们自己猜准。
    """
    if retry_after:
        base = float(retry_after)
    else:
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
            wait = backoff(attempt, e.headers.get("Retry-After"), jitter)
            print(f"  第{attempt + 1}次 {e.code}，等{wait:.2f}秒")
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
