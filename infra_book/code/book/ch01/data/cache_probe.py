# 临时探针（2026-12-14），不属于正文脚本，只用来确认短提示词的缓存命中门槛。
# 同一段提示词连发四次，观察 prompt_cache_hit_tokens。
import json, os, random, time, urllib.request
KEY = os.environ["OPENAI_API_KEY"]
W = ("apple river stone cloud green paper window music orange silver garden "
     "bridge yellow forest letter candle market summer winter ocean pencil "
     "mirror rocket violin castle").split()


def run(prompt, label):
    body = {"model": "deepseek-flash",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5, "stream": False}
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        u = json.loads(r.read())["usage"]
    print(f"{label:12s} prompt={u['prompt_tokens']:6d} "
          f"hit={u.get('prompt_cache_hit_tokens')} "
          f"miss={u.get('prompt_cache_miss_tokens')} "
          f"{time.perf_counter() - t0:.2f}s")


random.seed(7)
for words in (100, 1000):
    p = f"Here is a list of words:\n{' '.join(random.choice(W) for _ in range(words))}\n\nSummarize in five words."
    run(p, "cold")
    run(p, "immediate")
    time.sleep(6)
    run(p, "after 6s")
    time.sleep(1)
    run(p, "again")
