# 自己动手写LLM算子

<BookSubtitle book="kernels" />

::: warning 施工中（WIP）
书名待定，正文还在写。前十四章（GPU部分：CUDA C++、Triton和`torch.compile`）已有初稿，目录里能点开的就是已经发布的。源文件和随书代码在仓库的
[toyllm_book5/](https://github.com/zxh0/vibe-writing/tree/main/toyllm_book5) 下，大纲见
[outline.md](https://github.com/zxh0/vibe-writing/blob/main/toyllm_book5/outline.md)。
:::

![自己动手写LLM算子](/kernels/cover.webp)

## 这本书想做什么

用PyTorch写一个推理引擎，搬上GPU只要几行：把张量放到`cuda`上，换成半精度。引擎快了很多，可是快在哪里，GPU上到底跑了些什么，从代码里完全看不出来。`x.to("cuda")`这一句背后，PyTorch替我们挑好了几百个kernel，每个都是别人写好、调好的。

这本书把这一层拆开。办法还是toyllm系列的老办法：从一个能跑的东西出发，一次换掉一块，每换一块都和原来的答案核对。第一章用PyTorch的基本运算写一个最小的引擎，先列出它在GPU上调用了哪些kernel，再一个一个换成自己写的：先用CUDA C++，把线程、访存、共享内存、Tensor Core讲清楚；再用Triton写一遍；最后把同一个模型搬到TPU上，用JAX和Pallas再写一遍。

在这里，PyTorch不是障碍，而是现成的正确答案：每个自己写的算子，都和PyTorch自带的那个比结果、比速度。所有实验都只用Colab的免费T4和TPU v5e。

## 目录

<BookToc book="kernels" />
