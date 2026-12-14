# 第四章代码

* `route_sim.py`：几种路由策略的模拟。8台机器各有一个按LRU淘汰的前缀缓存，请求来自多轮对话（其中1%是Agent），比较随机、二选一、按会话固定、缓存优先、缓存+均衡五种策略的缓存命中率、忙碌程度和排队时间。不调用任何API，只用标准库，随机数种子固定，输出是确定的。

```bash
cd infra_book/code/book/ch04
python3 route_sim.py | tee data/route_sim.txt
```

在一台2019款Intel MacBook Pro上大约要跑25秒。正文里的输出就是`data/route_sim.txt`。改了脚本或参数就重跑，并把正文里的输出和引用的数字一起换掉。

这一章没有待补的项目。
