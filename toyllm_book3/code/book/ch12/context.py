"""第十二章：上下文的两种整理办法，裁剪与压缩。

两个函数都是纯的：进去一个消息列表，出来一个消息列表，不动文件、不调网络。
`compact` 要一句话，所以把「怎么总结」这一句留给调用方（agent.summarize），
这里只管把切点挑对、把摘要拼回去。

切点是整个文件最要紧的地方。历史里 assistant 的 tool_calls 和后面的 tool 消息
是一对，切在两者中间，保留下来的那段就会以一条没有爹的 tool 消息开头，请求
当场被拒。所以切点只能落在 assistant 上，或者落在 user 上。
"""
import json


def cut_point(messages, keep_recent):
    """找一条能切的位置：前面那段拿去做摘要，后面那段原样保留。

    返回 i 表示 messages[1:i] 是摘要的对象，messages[i:] 原样留着。
    如果算出来的位置落在 tool 消息上，往前退到它对应的 assistant，
    宁肯多摘要一轮，也不让 tool 消息和它的 tool_calls 分家。
    """
    i = max(2, len(messages) - keep_recent)
    while i > 2 and messages[i]["role"] == "tool":
        i -= 1
    return i


def transcript(messages):
    """把一段历史摊平成纯文本，喂给摘要那一次请求。

    只留说话的人和说了什么。tool_calls 的参数单独列出来，因为它们
    是「做过什么事」的唯一记录；reasoning_content 丢掉，太占地方。
    """
    out = []
    for m in messages:
        role = m["role"]
        if role == "tool":
            out.append(f"[工具结果] {m.get('content', '')}")
            continue
        if role == "assistant":
            text = (m.get("content") or "").strip()
            if text:
                out.append(f"[我] {text}")
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                out.append(f"[调用 {fn['name']}] {fn['arguments']}")
            continue
        out.append(f"[{'用户' if role == 'user' else '系统'}] {m.get('content', '')}")
    return "\n".join(out)


def compact(messages, summarize, keep_recent=8):
    """把前面一段换成一页摘要，后面几轮原样保留。

    summarize 收一段文本、回一段文本。返回 (新消息列表, 被换掉的消息条数, 摘要)。
    """
    cut = cut_point(messages, keep_recent)
    if cut <= 2:
        return messages, 0, ""
    head, tail = messages[1:cut], messages[cut:]
    summary = summarize(transcript(head)).strip()
    task = head[0].get("content", "")
    body = (f"<summary>你先前的对话被压缩成了这段摘要，原文已不在上下文里：\n"
            f"{summary}\n</summary>\n\n"
            f"原始任务：{task}")
    new = [messages[0], {"role": "user", "content": body}] + tail
    return new, len(head), summary


def crop(messages, keep_recent=10, min_chars=400):
    """旧的工具结果换成一个占位符。最近几轮不动，短的也不动。

    只裁工具结果，因为它是历史里唯一「可以重跑一遍」的东西：文件内容读过了
    还能再读，命令跑过了还能再跑，而用户说过的话、自己下过的判断、报过的错，
    重跑不回来。
    """
    limit = max(0, len(messages) - keep_recent)
    saved, touched = 0, 0
    out = []
    for i, m in enumerate(messages):
        content = m.get("content") or ""
        shrinkable = (i < limit and m["role"] == "tool" and len(content) > min_chars
                      and not content.startswith("error"))
        if not shrinkable:
            out.append(m)
            continue
        first = content.splitlines()[0][:120] if content else ""
        stub = f"{first}\n... [已裁剪：原来的 {len(content)} 字符，需要时重新读一遍]"
        saved += len(content) - len(stub)
        touched += 1
        out.append(dict(m, content=stub))
    return out, saved, touched


def note_message(note):
    """笔记挂在消息列表末尾，压缩动不到它，因为它不在被换掉的那一段里。"""
    return {"role": "user",
            "content": f"<note>当前计划，每做完一条就更新它：\n{note}\n</note>"}


def with_note(messages, note):
    return messages + [note_message(note)] if note else messages


def size_of(messages):
    """粗估这份历史有多少字符。真正的开销以服务端报的 prompt_tokens 为准。"""
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
