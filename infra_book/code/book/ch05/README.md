# 第五章代码

* `pd_sim.py`：混部（prefill优先、分块预填充）和PD分离（三种配比）的模拟。8张卡，一步的时间由读权重的固定开销、prefill的token数、decode的上下文总长三部分组成，系数只求量级合理，不对应任何真实硬件。按五种到达速率，分别用宽松和严格两种标准统计达标的请求占比。不调用任何API，只用标准库，随机数种子固定，输出是确定的。

```bash
cd infra_book/code/book/ch05
python3 pd_sim.py | tee data/pd_sim.txt
```

在一台2019款Intel MacBook Pro上大约要跑25秒。正文里的输出就是`data/pd_sim.txt`。改了脚本或参数就重跑，并把正文里的输出和引用的数字一起换掉。

正文里另有两笔账是手算的，没有单独的脚本：DeepSeek的prefill和decode节点数（用第一章的token总量除以每节点吞吐），以及KV缓存的搬运时间（用第三章`kv_size.py`的每token大小，除以Mooncake README里的带宽）。

这一章没有待补的项目。
