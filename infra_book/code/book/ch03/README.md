# 第三章代码

两个脚本都不调用任何API，只用标准库，本机直接运行，输出是确定的（随机数种子固定）。正文里的两段输出就是`data/`下的这两个文件。

* `batching_sim.py`：静态批处理和连续批处理的模拟。不跑模型，只数“格子”：一步能同时算32个请求的一个token，比较一样长和长短不一两种情况下的总步数、利用率和平均完成时间。
* `kv_size.py`：按bf16计算几个模型每个token的KV缓存有多大、60GiB能装多少token；再模拟按最大长度预留和按页分配各浪费多少。模型参数取自Hugging Face上的`config.json`（2026年12月读）：`lmsys/vicuna-7b-v1.5`、`Qwen/Qwen2.5-7B-Instruct`、`Qwen/Qwen2.5-72B-Instruct`、`deepseek-ai/DeepSeek-V3`。

```bash
cd infra_book/code/book/ch03
python3 batching_sim.py | tee data/batching_sim.txt
python3 kv_size.py | tee data/kv_size.txt
```

改了脚本就重跑，并把正文里对应的输出和引用的数字一起换掉。



## 待核实

### 待补#ch03-1：Character.AI的推理优化博客

* 原地址<https://research.character.ai/optimizing-inference/>已经跳转到博客首页，文章本身没找到。如果你能打开这篇“Optimizing AI Inference at Character.AI”（2024年6月前后发布），把网址给我，或者把正文复制回来。
* 要的内容：多查询注意力、跨层共享KV缓存、局部注意力分别把KV缓存缩小了多少，缓存命中率，以及整体服务成本下降了多少倍。
