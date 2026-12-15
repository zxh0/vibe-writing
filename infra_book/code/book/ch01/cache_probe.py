# 缓存门槛探针：短提示词要多长才会命中硬盘缓存，命中量是64还是128的粒度。
# 同一段提示词连发三次，看 prompt_cache_hit_tokens；第二次之后应该命中。
#
# 用法：
#   export OPENAI_BASE_URL=https://api.deepseek.com
#   export OPENAI_API_KEY=...
#   export MODEL=deepseek-flash
#   python3 cache_probe.py | tee data/cache_probe.txt
#
# 注意：
#  * 只在能访问API的机器上跑，一次跑完，输出原样存进 data/；
#  * 每种长度连发三次，中间隔6秒，让缓存来得及落盘（文档说落盘是秒级）；
#  * prompt_tokens 由服务端返回，比按词数估算可靠，正文引用的是它；
#  * 单次运行的数字会抖，结论只看“从哪一档开始命中”。
import json
import os
import random
import time
import urllib.error
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ.get("MODEL", "deepseek-flash")
WORDS = ("apple river stone cloud green paper window music orange silver garden "
         "bridge yellow forest letter candle market summer winter ocean pencil "
         "mirror rocket violin castle").split()
LENGTHS = (100, 150, 200, 250, 300, 400, 500, 600)   # 大致每档的词数
SENDS = 3


def send(prompt):
    """发一次请求，返回 usage；失败时把错误记下来继续。"""
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5, "stream": False}
    req = urllib.request.Request(
        BASE + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["usage"]
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:                                  # noqa: BLE001
        return {"error": repr(e)}


def main():
    random.seed(7)
    print(f"base={BASE} model={MODEL}")
    for words in LENGTHS:
        text = " ".join(random.choice(WORDS) for _ in range(words))
        prompt = f"Here is a list of words:\n{text}\n\nSummarize in five words."
        for i in range(SENDS):
            u = send(prompt)
            if "error" in u:
                print(f"{words:4d}词 第{i + 1}次  error={u['error']}")
                continue
            print(f"{words:4d}词 第{i + 1}次  prompt={u['prompt_tokens']:6d} "
                  f"hit={u.get('prompt_cache_hit_tokens')} "
                  f"miss={u.get('prompt_cache_miss_tokens')}")
            if i < SENDS - 1:
                time.sleep(6)


if __name__ == "__main__":
    main()
