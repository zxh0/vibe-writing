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



## 待核实

### #ch08-1：出口管制的规则（H20部分已补）

英伟达的部分已经补上（2026年12月14日）：2025年4月15日的8-K、5月28日和8月27日的财报材料，摘录存在`data/nvidia_h20_sec.md`。要点是2025年4月的许可要求按显存带宽和互连带宽划线，正文据此给“带宽不受限的卡适合decode”那句推断加了限定。H20的官方规格没有找到，正文没有写具体数字。

还缺BIS的两份新闻稿（`bis.gov`那天先能打开，随后被本机代理拒绝）。请把下面两份的相关段落拷回来，存成`data/export_control.md`，注明URL和读的日期：

* BIS 2022年10月7日关于先进计算和半导体出口管制的新闻稿：管制的对象和目的；
* BIS 2023年10月17日更新规则的新闻稿：用来划线的指标（总处理性能TPP和性能密度）以及想堵住的漏洞。
