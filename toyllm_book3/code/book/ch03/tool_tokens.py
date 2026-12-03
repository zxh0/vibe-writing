# /// script
# requires-python = ">=3.9"
# dependencies = ["transformers", "jinja2"]
# ///
"""第三章：看工具定义和工具调用在token层是什么样子。

云端API把这一步藏在服务器里，所以还是用本地的Qwen3分词器重演。只需要分词器，
不需要模型权重。国内网络可以先设镜像：
    export HF_ENDPOINT=https://hf-mirror.com
用法：
    uv run tool_tokens.py                    # 从Hugging Face下载分词器
    uv run tool_tokens.py path/to/Qwen3-0.6B # 用本地目录
"""
import sys

from transformers import AutoTokenizer

path = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(path)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the working directory.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]

messages = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix the failing test."},
]

# 1. 工具定义放在哪里
with_tools = tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                     add_generation_prompt=True)
without = tok.apply_chat_template(messages, tokenize=False,
                                  add_generation_prompt=True)
print("=== 带tools的提示词 ===")
print(with_tools)
print(f"\n不带tools: {len(tok(without).input_ids)} tokens")
print(f"带tools:   {len(tok(with_tools).input_ids)} tokens")

# 2. 模型“说出”一次调用，在token序列里是什么
call = {"role": "assistant", "content": "", "tool_calls": [{
    "type": "function",
    "function": {"name": "bash", "arguments": {"command": "python3 test_stats.py"}},
}]}
text = tok.apply_chat_template(messages + [call], tools=TOOLS, tokenize=False,
                               add_generation_prompt=False)
print("\n=== assistant发起一次调用的尾部 ===")
print(text[text.rindex("<|im_start|>assistant"):])

# 只看assistant这一条，避开模板说明里的那个<tool_call>
tail = text[text.rindex("<|im_start|>assistant"):]
tail_ids = tok(tail, add_special_tokens=False).input_ids
start = tail_ids.index(tok.convert_tokens_to_ids("<tool_call>"))
print("\n=== 这次调用对应的token（从<tool_call>开始）===")
for i in tail_ids[start:start + 22]:
    print(f"{i:>7}  {tok.convert_ids_to_tokens(i)!r}")

# 3. 工具结果回去时是什么角色
result = {"role": "tool", "content": "exit code: 1\nAssertionError"}
text2 = tok.apply_chat_template(messages + [call, result], tools=TOOLS,
                                tokenize=False, add_generation_prompt=False)
print("\n=== 工具结果回去的样子 ===")
print(text2[text2.rindex("<|im_start|>user"):])
