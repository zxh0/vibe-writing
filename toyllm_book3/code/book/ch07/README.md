# 第七章代码

* `wire.py`：把同一轮对话按三套协议各发一遍，原样打印请求和响应。`chat`、`messages`是两个非流式例子，`chat-stream`、`msg-stream`看流式事件，`chat-tools`、`msg-tools`看工具调用的形状，`tool-round`看工具结果怎么发回去。
* `doors.py`：敲`/models`看`api_capabilities`，再试`/beta/completions`的FIM；输出在`data/doors.txt`。
* `adapters.py`：适配层。一个`Turn`加三个`Provider`，把 Chat Completions、Messages、Responses 压成同一套形状。
* `tests.py`：不连网的合成事件测试。只带`output_tokens`的`message_delta`、未知结束原因、流中间的`error`、`Retry-After`的两种写法，都在这里。
* `agent.py`：循环。`--provider chat|messages|responses`选协议，其余和第三、六章一样，只留一个`bash`。
* `gateway.py`：本地网关。说 Chat Completions，转身用 Messages 问上游，证明“兼容”只是线上形状。
* `stateful.py`：四个探针，看`store`和`previous_response_id`到底兑现了什么；输出在`data/stateful.txt`。
* `thinking.py`：七种问法，量每家的思考开关和输入词元；结果在`data/thinking.json`。
* `runs.py`：同一个修bug任务，三套协议各跑一次，写`data/runs.json`和`data/runs.txt`，是“代码效果”那张表的数据来源。
* `compare.py`：同一个问题、三套协议、各三遍，量首字延迟、事件数、用量；结果在`data/results.json`。
* `events.py`：数一次回答在三套协议里被拆成多少个事件、都是些什么事件；结果在`data/events.json`。
* `tokens.py`：用量口径的对照。同一套工具定义，小工具与大工具各量一次，抄服务端原样报的数字，不加换算；结果在`data/tokens.json`。
* `streams.py`：记下三条流里每个碎片的到达时刻；结果在`data/streams.json`。
* `retry.py`：一个会抽搐的服务器加一个会退避的客户端，量重试间隔；输出在`data/retry.txt`。
* `plots.py`：把`data/events.json`画成`images/ch07/events.png`（PEP 723，`uv run plots.py`）。

三套协议由同一个端点提供，密钥和地址还是`code/book/.env`那一套：

```bash
set -a; . ../.env; set +a
python3 wire.py messages
python3 wire.py msg-stream
python3 wire.py tool-round
python3 doors.py > data/doors.txt
python3 tests.py
```

`agent.py`要在工作目录里跑，它执行的是当前目录下的命令：

```bash
cp -r ../ch06/demo /tmp/demo7 && cd /tmp/demo7
python3 /path/to/agent.py --provider messages \
  "Run python3 test_stats.py in the current directory and fix it."
```

网关要开两个终端：

```bash
python3 gateway.py
# 另一个终端，在 demo 目录里
OPENAI_BASE_URL=http://127.0.0.1:8765/v1 python3 /path/to/agent.py \
  --provider chat "同样的任务"
```

量数据的几个脚本各跑一遍，结果写进`data/`：
`results.json`、`events.json`、`streams.json`、`tokens.json`、`thinking.json`、
`stateful.txt`、`runs.json`：

```bash
python3 compare.py
python3 events.py
python3 streams.py
python3 tokens.py
python3 thinking.py
python3 stateful.py
python3 runs.py
python3 retry.py > data/retry.txt
uv run plots.py
```
