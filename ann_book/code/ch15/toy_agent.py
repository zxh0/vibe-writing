# 工具：程序替模型去做的事
tools = {"sub": lambda a, b: a - b}

def fake_llm(messages): # 假装是大语言模型：看看到目前为止的消息，决定下一步
    if not any(m.startswith("结果：") for m in messages):
        return "调用：sub(2026, 1957)"   # 模型不擅长算数，决定调用工具
    return f"回答：感知机是{messages[-1][3:]}年前提出的。"

def run_tool(call): # 解析“调用：sub(2026, 1957)”，执行对应的工具
    name, args = call[3:].rstrip(")").split("(")
    return tools[name](*[int(a) for a in args.split(",")])

messages = ["问题：感知机是1957年提出的，今年是2026年，它提出多少年了？"]
while True: # 智能体循环：思考 -> 调用工具 -> 看结果，直到给出回答
    reply = fake_llm(messages)
    messages.append(reply)
    if reply.startswith("回答："):
        break
    messages.append(f"结果：{run_tool(reply)}")

print("\n".join(messages))
