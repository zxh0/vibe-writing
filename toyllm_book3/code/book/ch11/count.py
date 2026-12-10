"""第十一章：量记忆的词元成本。

同一份系统提示词，加上不同长度、不同层数的项目记忆，各发一次请求，
`max_tokens`设成 1，读响应里的`prompt_tokens`。跨厂商之间有几个百分点的偏差，
同一张表里彼此可比。

用法：python3 count.py
输出：data/counts.json
"""
import json
import os
import shutil
import tempfile
import urllib.request

import agent
import memory

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, "workspace")
LONG = os.path.join(HERE, "AGENTS.long.md")


def measure(text):
    """把一段文本当系统消息发一次，读服务端报的 prompt_tokens。"""
    body = {"model": agent.MODEL,
            "messages": [{"role": "system", "content": text},
                         {"role": "user", "content": "."}],
            "max_tokens": 1}
    req = urllib.request.Request(agent.BASE_URL + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + agent.API_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["usage"]["prompt_tokens"]


def copy_ws():
    d = tempfile.mkdtemp(prefix="ch11-count-")
    for name in os.listdir(WS):
        src, dst = os.path.join(WS, name), os.path.join(d, name)
        shutil.copytree(src, dst) if os.path.isdir(src) else shutil.copy(src, dst)
    os.system(f"cd {d} && git init -q && git add -A && "
              f"git -c user.email=a@b -c user.name=a commit -qm init")
    return d


def nested_ws():
    """把 demo/ 搬进去：根、svc、svc/api 各一份，看三层拼起来多少词元。"""
    d = copy_ws()
    os.remove(os.path.join(d, "AGENTS.md"))      # 免得把上面那份短记忆也算进来
    shutil.copytree(os.path.join(HERE, "demo"), os.path.join(d, "demo"))
    return os.path.join(d, "demo", "svc", "api")


def long_ws():
    """把 AGENTS.long.md 当成这个工程的项目记忆。"""
    d = copy_ws()
    shutil.copy(LONG, os.path.join(d, "AGENTS.md"))
    return d


def capped(d):
    """把记忆撑到 memory.py 的预算上限，看边界在哪。"""
    text = open(LONG, encoding="utf-8").read()
    while len(text.encode()) < memory.BUDGET:
        text += "\n" + open(LONG, encoding="utf-8").read()
    open(os.path.join(d, "AGENTS.md"), "w", encoding="utf-8").write(
        text.encode()[:memory.BUDGET].decode("utf-8", "ignore"))
    return d


def main():
    rows = []
    ws = copy_ws()

    def add(name, cwd, with_memory, note):
        text = agent.system_prompt(cwd, with_memory)
        n = measure(text)
        rows.append({"name": name, "bytes": len(text.encode()), "tokens": n, "note": note})
        print(f"{name:<14} 提示词 {len(text.encode()):>6} 字节  {n:>5} 词元  {note}")

    add("无记忆", ws, False, "第十章那份正式版提示词")
    add("短记忆", ws, True, f"本工程 AGENTS.md，{os.path.getsize(os.path.join(WS, 'AGENTS.md'))} 字节")
    add("三层", nested_ws(), True, "demo/ 里三份，共 81 字节")
    add("长记忆", long_ws(), True, f"AGENTS.long.md，{os.path.getsize(LONG)} 字节")
    add("预算上限", capped(copy_ws()), True, f"撑到 memory.py 的 {memory.BUDGET} 字节上限")

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", "counts.json")
    json.dump(rows, open(path, "w"), ensure_ascii=False, indent=1)
    print("wrote data/counts.json")


if __name__ == "__main__":
    main()
