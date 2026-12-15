# 第八章代码

* `chips.py`：几种芯片的FP8稠密算力、HBM容量和带宽，以及由此算出的算力带宽比、decode要多大的批才能让计算单元吃饱、放下DeepSeek-V3的6710亿参数（FP8）至少要几张卡。不调用任何API，只做算术，只用标准库。

```bash
cd infra_book/code/book/ch08
python3 chips.py | tee data/chips.txt
```

正文里的输出就是`data/chips.txt`。各芯片的数字来源（2026年12月读）：

* H100 SXM：<https://www.nvidia.com/en-us/data-center/h100/>，FP8 3,958 TFLOPS标注为稀疏，取一半；
* GB200：<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>，一个超级芯片FP8 20 PFLOPS（稀疏，脚注说稠密是一半）、372GB、16TB/s，含2个GPU，再取一半；
* TPU v5p、v6e、TPU7x：<https://docs.cloud.google.com/tpu/docs/tpu7x>的规格表（HBM以GiB计，脚本换成GB）；v5p的FP8和BF16是同一个数；
* Trainium2：<https://aws.amazon.com/ec2/instance-types/trn2/>，一台Trn2实例16个芯片共20.8 FP8 PFLOPS、46TB/s，除以16；每芯片96GB取自页面的表；页面没说算力是稠密还是稀疏。

改了数字就重跑，并把正文里的输出和引用的数字一起换掉。



## 已补上的来源

### #ch08-1：出口管制的规则（已补，2026年12月15日）

`bis.gov`这次能打开，但旧新闻稿的URL已经失效；从它链到的《联邦公报》原文更可靠，于是取了全文页，摘录存成`data/bis_rules.md`，注明URL、条号和读的日期。补进正文的是两处：

* 2022年10月7日宣布的规则（87 FR 62186）：新增3A090和4A090，划线是聚合双向带宽600GB/s以上、且位宽乘TOPS达到4800以上，两个条件同时满足；
* 2023年10月17日宣布、11月17日生效的规则（88 FR 73458）：改用总处理性能和性能密度两个指标，性能密度是为了堵住“买一堆小芯片拼起来”的绕法。

英伟达的部分此前已补（2026年12月14日）：2025年4月15日的8-K、5月28日和8月27日的财报材料，摘录在`data/nvidia_h20_sec.md`。H20的官方规格仍然没有找到，正文没有写具体数字，只把它当作“算力被限制、带宽和容量还在”的例子，并标明这是推断。

这一章没有待补的项目了。



## 一手的芯片来源（2026年12月15日补）

原文摘录存在`data/ironwood_rainier.md`。复核时改了一处：“训练和推理都用”说的是Claude所在的全部Trainium2（超过100万块），不是专指Project Rainier那近50万块，第八、九章的说法都已改正。

`blog.google`和`aboutamazon.com`这次能打开，第八章原先靠Google Cloud文档和Anthropic公告转引的两件事，换成了一手来源：

* Ironwood：<https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/>，2025年4月9日（4月23日更新）。补进正文的是“第一个专为推理设计的TPU”、两种Pod规模（256和9216个芯片）、42.5 EFLOPS、每瓦性能是Trillium的两倍、9216个芯片的Pod接近10兆瓦、液冷。显存192GB和带宽7.37TB/s与文档的192GiB、7.38TB/s是一个数，取整不同，`chips.py`仍用文档的数字。
* Project Rainier：<https://www.aboutamazon.com/news/aws/aws-project-rainier-ai-trainium-chips-compute-cluster>，2025年6月24日（10月29日更新）。近50万块Trainium2、Anthropic在用的超过100万块。正文只用来核对“几十万个芯片”这个说法，没有展开。
