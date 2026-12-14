# 第九章代码

* `fat_tree.py`：按交换机的端口数（InfiniBand常见的64口、以太网常见的128口），算两层胖树、8平面两层胖树、三层胖树能接多少张卡，要多少台交换机和链路，每张卡摊到多少，最远经过几台交换机。只做算术，只用标准库。64口这一组的结果和《Insights into DeepSeek-V3》（arXiv:2505.09343）表3里的端点数、交换机数、链路数一致。

```bash
cd infra_book/code/book/ch09
python3 fat_tree.py | tee data/fat_tree.txt
```

正文里的输出就是`data/fat_tree.txt`。改了脚本就重跑，并把正文里的输出和引用的数字一起换掉。

正文里还有一笔手算的账：把DeepSeek-V3的671GB权重（FP8）按3FS一个客户端节点40GiB/s的峰值读一遍，约16秒。

这一章没有待补的项目。
