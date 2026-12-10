"""第七章：一层很薄的适配层，把三套协议压成同一套东西。

Agent那边只看见四样：一段正文、一段思考、若干工具调用、一个结束原因。
这里把 Chat Completions、Anthropic Messages、Responses 三种线上形状翻译成这四样，
再把工具结果翻译回去。翻译表就是这一章的全部内容。

三种协议由同一台服务器同时提供，这一章的实验就是这么做的：
    Chat Completions  POST {base}/chat/completions
    Anthropic Messages POST {base}/anthropic/v1/messages
    Responses         POST {base}/responses

用法见 agent.py，核心只有三句：
    p = make("messages")
    p.setup(system, TOOLS)                 # 工具是内部形状，一套定义，三家翻译
    turn = p.ask("看看目录里有什么")
    turn = p.tool_results([(call, output) for call in turn.calls])
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))


class Turn:
    """一轮回复，形状对三套协议都一样。"""

    def __init__(self):
        self.text = ""            # 正文
        self.thinking = ""        # 思考，协议不提供时是空串
        self.calls = []           # [{"id":..,"name":..,"arguments":{..}}]，参数已解析
        self.finish = "end"       # end / tools / truncated / error
        self.error = ""           # finish 为 error 时，服务端给的原文
        self.usage = {"input": 0, "output": 0, "cached": 0, "thinking": 0}
        self.first = None         # 第一个词元到达的时刻
        self.total = 0.0          # 整轮耗时
        self.events = 0           # 收到多少个流事件，三家粒度不同，只做参考

    def __repr__(self):
        return (f"<Turn {self.finish} text={len(self.text)}字 "
                f"calls={[c['name'] for c in self.calls]} {self.total:.2f}s>")


def _post(path, body):
    headers = {"Content-Type": "application/json"}
    if path.startswith("/anthropic"):
        headers["x-api-key"] = KEY
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=headers)
    return urllib.request.urlopen(req, timeout=120)


def _events(resp):
    """逐条吐SSE事件：Messages有`event:`行，另两家没有，统一成(name, 字典)。"""
    name = ""
    for lane in resp:
        line = lane.decode().rstrip()
        if not line:
            continue
        if line.startswith("event: "):
            name = line[7:]
            continue
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            return
        yield name, json.loads(payload)
        name = ""


# 结束原因的映射表。三套取值一个都不重合，所以必须逐个列出来；
# 没列到的值说明我们没见过它，按 error 处理，不要猜成 end。
CHAT_FINISH = {"stop": "end", "tool_calls": "tools",
               "length": "truncated", "content_filter": "error"}
MSG_FINISH = {"end_turn": "end", "tool_use": "tools",
              "max_tokens": "truncated", "stop_sequence": "end",
              "pause_turn": "error", "refusal": "error"}


def _finish(mapping, value):
    """查表；表里没有的值不猜，记一条日志，交给上层当错误。"""
    if value is None:
        return "end"
    if value not in mapping:
        print(f"[adapter] 未知的结束原因 {value!r}，按 error 处理",
              file=sys.stderr)
        return "error"
    return mapping[value]


class Provider:
    """公共骨架：计时、收流、把第一个词元的时刻记下来。"""

    name = "base"

    def __init__(self, sink=None):
        self.sink = sink or (lambda kind, piece: None)

    def setup(self, system, tools):
        raise NotImplementedError

    def ask(self, text):
        raise NotImplementedError

    def tool_results(self, pairs):
        raise NotImplementedError

    def _stream(self, path, body, handle):
        t0 = time.monotonic()
        turn = Turn()
        turn._slots = {}                     # Chat用index攒参数，别的协议用不到
        turn._sig = ""                       # Messages的思考签名
        with _post(path, body) as resp:
            for name, ev in _events(resp):
                turn.events += 1
                handle(ev, turn, t0)
        turn.total = time.monotonic() - t0
        return turn

    def _emit(self, turn, t0, kind, piece):
        if turn.first is None:
            turn.first = time.monotonic() - t0
        self.sink(kind, piece)


class ChatProvider(Provider):
    """Chat Completions：system是消息列表第一条，工具参数是一段JSON字符串。"""

    name = "chat"

    def setup(self, system, tools):
        self.system = system
        self.tools = [{"type": "function",
                       "function": {"name": t["name"],
                                    "description": t["description"],
                                    "parameters": t["parameters"]}}
                      for t in tools]
        self.messages = [{"role": "system", "content": system}]

    def _body(self):
        return {"model": MODEL, "messages": self.messages, "tools": self.tools,
                "max_tokens": MAX_TOKENS, "stream": True,
                "stream_options": {"include_usage": True}}

    def ask(self, text):
        self.messages.append({"role": "user", "content": text})
        return self._round()

    def _round(self):
        turn = self._stream("/chat/completions", self._body(), self._handle)
        self._commit(turn)
        return turn

    def _handle(self, ev, turn, t0):
        err = ev.get("error")
        if err:                              # 流中间的错，不能当成说完了
            turn.finish = "error"
            turn.error = err.get("message") or json.dumps(err, ensure_ascii=False)
            return
        for choice in ev.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                turn.thinking += delta["reasoning_content"]
                self._emit(turn, t0, "thinking", delta["reasoning_content"])
            if delta.get("content"):
                turn.text += delta["content"]
                self._emit(turn, t0, "text", delta["content"])
            for part in delta.get("tool_calls") or []:
                slot = turn._slots.setdefault(
                    part["index"], {"id": "", "name": "", "buf": []})
                if part.get("id"):
                    slot["id"] = part["id"]
                fn = part.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["buf"].append(fn["arguments"])
                    self._emit(turn, t0, "call", "")
            if choice.get("finish_reason"):
                turn.finish = _finish(CHAT_FINISH, choice["finish_reason"])
        if ev.get("usage"):
            u = ev["usage"]
            cached = u.get("prompt_cache_hit_tokens",
                           (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            turn.usage = {"input": u.get("prompt_tokens", 0),
                          "output": u.get("completion_tokens", 0),
                          "cached": cached, "thinking": think}

    def _commit(self, turn):
        """按Chat的形状存这一轮：参数到这里才解析，之前只是字符串。"""
        turn.calls = [{"id": v["id"], "name": v["name"],
                       "arguments": json.loads("".join(v["buf"]) or "{}")}
                      for _, v in sorted(turn._slots.items())]
        msg = {"role": "assistant", "content": turn.text or None}
        if turn.thinking:
            msg["reasoning_content"] = turn.thinking
        if turn.calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"],
                              "arguments": json.dumps(c["arguments"],
                                                      ensure_ascii=False)}}
                for c in turn.calls]
        self.messages.append(msg)

    def tool_results(self, pairs):
        for call, output in pairs:
            self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                  "content": output})
        return self._round()


class MessagesProvider(Provider):
    """Anthropic Messages：system是顶层参数，内容是块数组，工具参数直接是对象。"""

    name = "messages"

    def setup(self, system, tools):
        self.system = system
        self.tools = [{"name": t["name"], "description": t["description"],
                       "input_schema": t["parameters"]} for t in tools]
        self.messages = []

    def _body(self):
        return {"model": MODEL, "system": self.system, "messages": self.messages,
                "tools": self.tools, "max_tokens": MAX_TOKENS, "stream": True}

    def ask(self, text):
        self.messages.append({"role": "user", "content": text})
        return self._round()

    def _round(self):
        turn = self._stream("/anthropic/v1/messages", self._body(), self._handle)
        self._commit(turn)
        return turn

    def _handle(self, ev, turn, t0):
        kind = ev.get("type")
        if kind == "error":
            turn.finish = "error"
            turn.error = ((ev.get("error") or {}).get("message")
                          or json.dumps(ev, ensure_ascii=False))
        elif kind == "message_start":
            u = (ev.get("message") or {}).get("usage") or {}
            cached = u.get("cache_read_input_tokens", 0)
            # 和 message_delta 一样：input_tokens 不含缓存读和缓存写
            turn.usage = {"input": (u.get("input_tokens", 0) + cached
                                    + u.get("cache_creation_input_tokens", 0)),
                          "output": 0, "cached": cached, "thinking": 0}
        elif kind == "content_block_start":
            block = ev.get("content_block") or {}
            if block.get("type") == "tool_use":
                turn.calls.append({"id": block.get("id"), "name": block.get("name"),
                                   "buf": []})
        elif kind == "content_block_delta":
            delta = ev.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "thinking_delta":
                turn.thinking += delta.get("thinking", "")
                self._emit(turn, t0, "thinking", delta.get("thinking", ""))
            elif dtype == "text_delta":
                turn.text += delta.get("text", "")
                self._emit(turn, t0, "text", delta.get("text", ""))
            elif dtype == "input_json_delta":
                turn.calls[-1]["buf"].append(delta.get("partial_json", ""))
                self._emit(turn, t0, "call", "")
            elif dtype == "signature_delta":
                turn._sig = delta.get("signature", "")
        elif kind == "message_delta":
            stop = (ev.get("delta") or {}).get("stop_reason")
            turn.finish = _finish(MSG_FINISH, stop)
            u = ev.get("usage") or {}
            # message_delta 里的字段是可选的，缺了就保留 message_start 的值。
            # 原生 Anthropic 这里通常只带 output_tokens，整份覆盖会把输入清零。
            if "input_tokens" in u:
                turn.usage["input"] = (u["input_tokens"]
                                       + u.get("cache_read_input_tokens", 0)
                                       + u.get("cache_creation_input_tokens", 0))
            if "cache_read_input_tokens" in u:
                turn.usage["cached"] = u["cache_read_input_tokens"]
            if "output_tokens" in u:
                turn.usage["output"] = u["output_tokens"]
            details = u.get("output_tokens_details") or {}
            if "thinking_tokens" in details:
                turn.usage["thinking"] = details["thinking_tokens"]

    def _commit(self, turn):
        blocks = []
        if turn.thinking:
            blocks.append({"type": "thinking", "thinking": turn.thinking,
                           "signature": turn._sig})
        if turn.text:
            blocks.append({"type": "text", "text": turn.text})
        for call in turn.calls:
            call["arguments"] = json.loads("".join(call.pop("buf")) or "{}")
            blocks.append({"type": "tool_use", "id": call["id"],
                           "name": call["name"], "input": call["arguments"]})
        self.messages.append({"role": "assistant", "content": blocks})

    def tool_results(self, pairs):
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": output}
            for call, output in pairs]})
        return self._round()


class ResponsesProvider(Provider):
    """Responses：input是条目数组，工具调用是独立的output item，无状态时要整份发回。"""

    name = "responses"

    def setup(self, system, tools):
        self.system = system
        self.tools = [{"type": "function", "name": t["name"],
                       "description": t["description"],
                       "parameters": t["parameters"]} for t in tools]
        self.items = []

    def _body(self):
        return {"model": MODEL, "instructions": self.system, "input": self.items,
                "tools": self.tools, "max_output_tokens": MAX_TOKENS,
                "stream": True, "store": False}

    def ask(self, text):
        self.items.append({"role": "user", "content": text})
        return self._round()

    def _round(self):
        return self._stream("/responses", self._body(), self._handle)

    def _handle(self, ev, turn, t0):
        kind = ev.get("type") or ""
        if kind == "response.output_text.delta":
            turn.text += ev.get("delta", "")
            self._emit(turn, t0, "text", ev.get("delta", ""))
        elif kind == "response.reasoning_text.delta":
            turn.thinking += ev.get("delta", "")
            self._emit(turn, t0, "thinking", ev.get("delta", ""))
        elif kind == "response.output_item.added":
            item = ev.get("item") or {}
            if item.get("type") == "function_call":
                turn.calls.append({"id": item.get("call_id"),
                                   "name": item.get("name"), "buf": []})
        elif kind == "response.function_call_arguments.delta":
            turn.calls[-1]["buf"].append(ev.get("delta", ""))
            self._emit(turn, t0, "call", "")
        elif kind == "response.output_item.done":
            item = ev.get("item") or {}
            if item.get("type") in ("reasoning", "message", "function_call"):
                self.items.append(item)      # 服务端不留状态，条目得自己攒
            if item.get("type") == "function_call":
                for call in turn.calls:
                    if call["id"] == item.get("call_id"):
                        call["arguments"] = json.loads(item.get("arguments") or "{}")
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            resp = ev.get("response") or {}
            if kind == "response.failed":
                turn.finish = "error"
                turn.error = ((resp.get("error") or {}).get("message")
                              or json.dumps(resp, ensure_ascii=False))
            elif kind == "response.incomplete":
                # 被截断也分两种：撞了长度上限，还是被内容过滤器掐了
                reason = (resp.get("incomplete_details") or {}).get("reason")
                turn.finish = "truncated" if reason == "max_output_tokens" else "error"
                if turn.finish == "error":
                    turn.error = "incomplete: " + str(reason)
            else:
                turn.finish = "tools" if turn.calls else "end"
            u = resp.get("usage") or {}
            turn.usage = {
                "input": u.get("input_tokens", 0),
                "output": u.get("output_tokens", 0),
                "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                "thinking": (u.get("output_tokens_details") or {})
                .get("reasoning_tokens", 0)}

    def tool_results(self, pairs):
        for call, output in pairs:
            self.items.append({"type": "function_call_output",
                               "call_id": call["id"], "output": output})
        return self._round()


PROVIDERS = {"chat": ChatProvider, "messages": MessagesProvider,
             "responses": ResponsesProvider}


def make(name, sink=None):
    return PROVIDERS[name](sink)
