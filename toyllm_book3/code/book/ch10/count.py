"""第十章：把各家的系统提示词数一遍。

词元数不用估算：把这些文本当成 system 消息发一次请求，`max_tokens=1`，
读响应里的 `prompt_tokens`。用的就是这一章跑实验的那个模型的分词器，
跨厂商之间会有几个百分点的偏差，但同一个表里的数字彼此可比。

用法：python3 count.py
输出：data/counts.json
"""
import json
import os
import re
import urllib.request

import agent
import prompts

HERE = os.path.dirname(os.path.abspath(__file__))


def tokens(text):
    """问服务器这段文本有多少个词元。"""
    body = {"model": agent.MODEL,
            "messages": [{"role": "system", "content": text},
                         {"role": "user", "content": "x"}],
            "max_tokens": 1}
    req = urllib.request.Request(agent.BASE_URL + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + agent.API_KEY})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)["usage"]["prompt_tokens"]


def words(text):
    return len(re.findall(r"[A-Za-z][A-Za-z'-]+", text))


def rules(text):
    """数一数那些靠语气加码的词。"""
    return {"MUST": len(re.findall(r"MUST", text)),
            "never": len(re.findall(r"\bnever\b", text, re.I)),
            "always": len(re.findall(r"\balways\b", text, re.I)),
            "CRITICAL/IMPORTANT": len(re.findall(r"CRITICAL|IMPORTANT", text))}


def slices(text, marker):
    """按空行切成段，返回每一段的词元比例，用来看重量压在哪。"""
    parts = [p for p in text.split("\n\n") if p.strip()]
    got = [(p.strip().splitlines()[0][:60], tokens(p)) for p in parts]
    return sorted(got, key=lambda x: -x[1])[:marker]


def main():
    out = {}

    # 1. 官方公开的那几份，整篇数
    for name in ("codex-gpt-5.2.md", "codex-gpt-5.2-codex.md",
                 "codex-gpt-5-codex.md"):
        text = open(os.path.join(HERE, "prompts", name), encoding="utf-8").read()
        out[name] = {"tokens": tokens(text), "chars": len(text),
                     "words": words(text), "rules": rules(text)}

    # 2. mini-swe-agent：系统提示词和第一条用户消息分开数
    yaml = open(os.path.join(HERE, "prompts", "mini-swe-agent.yaml"),
                encoding="utf-8").read()
    sysm = re.search(r"system_template: \|\n(.*?)\n  instance_template: \|", yaml, re.S)
    inst = re.search(r"instance_template: \|\n(.*)$", yaml, re.S)
    if sysm:
        t = sysm.group(1)
        out["mini-swe-agent 系统提示词"] = {"tokens": tokens(t.strip()),
                                            "chars": len(t), "words": words(t),
                                            "rules": rules(t)}
    if inst:
        t = inst.group(1)
        out["mini-swe-agent 第一条用户消息"] = {"tokens": tokens(t.strip()),
                                                "chars": len(t), "words": words(t),
                                                "rules": rules(t)}

    # 3. 这一章自己的三份
    for label, text in (("本书 一句话", prompts.TERSE),
                        ("本书 正式版", prompts.FULL + "\n\n" + agent.env_block("/tmp/x")),
                        ("本书 正式版（改过一句）",
                         prompts.FULL2 + "\n\n" + agent.env_block("/tmp/x"))):
        out[label] = {"tokens": tokens(text), "chars": len(text),
                      "words": words(text), "rules": rules(text)}

    # 4. 四个工具的定义也占地方，这是工具描述那一章留下的账
    tools_json = json.dumps(agent.TOOLS, ensure_ascii=False)
    out["本书 四个工具的定义"] = {"tokens": tokens(tools_json), "chars": len(tools_json),
                                  "words": words(tools_json), "rules": rules(tools_json)}

    # 5. codex 那份的重量分布
    big = open(os.path.join(HERE, "prompts", "codex-gpt-5.2.md"), encoding="utf-8").read()
    out["codex-gpt-5.2 分段"] = slices(big, 8)

    json.dump(out, open(os.path.join(HERE, "data", "counts.json"), "w"),
              ensure_ascii=False, indent=1)

    print(f"{'提示词':<28}{'词元':>7}{'字符':>8}{'英文词':>8}  MUST never always")
    for k, v in out.items():
        if "tokens" not in v:
            continue
        r = v["rules"]
        print(f"{k:<28}{v['tokens']:>7}{v['chars']:>8}{v['words']:>8}"
              f"{r['MUST']:>6}{r['never']:>6}{r['always']:>7}")
    print("\ncodex 通用版里最重的几段：")
    for head, n in out["codex-gpt-5.2 分段"]:
        print(f"  {n:>4} 词元  {head}")


if __name__ == "__main__":
    main()
