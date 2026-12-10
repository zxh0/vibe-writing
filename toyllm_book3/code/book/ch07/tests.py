"""第七章：适配层和退避的合成事件测试。不连网，不花钱。

这些用例盯的是正文里点名的几个坑：
- 只带 output_tokens 的 message_delta 不能把输入清零
- 没见过的结束原因不能当成 end
- 流中间的 error 事件要留下痕迹
- Retry-After 是下限，抖动只往后加

用法：
    python3 tests.py
"""
import email.utils
from datetime import datetime, timedelta, timezone

import adapters
import retry


def test_message_delta_keeps_input():
    """原生 Anthropic 的 message_delta 只带 output_tokens。"""
    p = adapters.MessagesProvider()
    t = adapters.Turn()
    p._handle({"type": "message_start", "message": {"usage": {
        "input_tokens": 679, "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 0, "output_tokens": 3}}}, t, 0)
    p._handle({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
               "usage": {"output_tokens": 15}}, t, 0)
    assert t.usage == {"input": 2679, "output": 15,
                       "cached": 2000, "thinking": 0}, t.usage


def test_message_start_counts_cache():
    """message_start 的 input_tokens 不含缓存读和缓存写。"""
    p = adapters.MessagesProvider()
    t = adapters.Turn()
    p._handle({"type": "message_start", "message": {"usage": {
        "input_tokens": 140, "cache_read_input_tokens": 512,
        "cache_creation_input_tokens": 8}}}, t, 0)
    assert t.usage["input"] == 660, t.usage


def test_unknown_finish_is_error():
    p = adapters.ChatProvider()
    t = adapters.Turn()
    p._handle({"choices": [{"delta": {},
                            "finish_reason": "content_filter"}]}, t, 0)
    assert t.finish == "error", t.finish


def test_pause_turn_is_error():
    p = adapters.MessagesProvider()
    t = adapters.Turn()
    p._handle({"type": "message_delta",
               "delta": {"stop_reason": "pause_turn"},
               "usage": {"output_tokens": 1}}, t, 0)
    assert t.finish == "error", t.finish


def test_error_events():
    t = adapters.Turn()
    adapters.ChatProvider()._handle({"error": {"message": "boom"}}, t, 0)
    assert t.finish == "error" and "boom" in t.error, (t.finish, t.error)

    t = adapters.Turn()
    adapters.MessagesProvider()._handle(
        {"type": "error", "error": {"message": "boom"}}, t, 0)
    assert t.finish == "error" and "boom" in t.error, (t.finish, t.error)

    t = adapters.Turn()
    adapters.ResponsesProvider()._handle(
        {"type": "response.failed",
         "response": {"error": {"message": "boom"}, "usage": {}}}, t, 0)
    assert t.finish == "error" and "boom" in t.error, (t.finish, t.error)


def test_incomplete_reason():
    """撞长度上限算截断，被内容过滤器掐了算错误。"""
    for reason, want in (("max_output_tokens", "truncated"),
                         ("content_filter", "error")):
        t = adapters.Turn()
        adapters.ResponsesProvider()._handle(
            {"type": "response.incomplete",
             "response": {"incomplete_details": {"reason": reason},
                          "usage": {}}}, t, 0)
        assert t.finish == want, (reason, t.finish)


def test_retry_after_seconds_and_date():
    assert retry.parse_retry_after("2") == 2
    assert retry.parse_retry_after(None) is None
    future = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=30))
    assert 20 < retry.parse_retry_after(future) <= 30
    # 已经过去的日期等价于“立刻重试”，不能崩
    assert retry.parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0


def test_retry_after_is_a_floor():
    """抖动只往后加；“等两秒”不能等成 1.14 秒。"""
    waits = [retry.backoff(0, 2, jitter=True) for _ in range(200)]
    assert min(waits) >= 2, min(waits)
    assert max(waits) <= 2.5, max(waits)
    assert retry.backoff(0, 2, jitter=False) == 2


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    if failed:
        raise SystemExit(f"{failed} 个用例失败")
    print("所有测试通过")
