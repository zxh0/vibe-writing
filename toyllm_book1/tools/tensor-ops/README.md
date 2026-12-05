# 张量操作可视化

把PyTorch张量的常见操作画出来：点一个操作，上面的张量跟着变。一维画成一排方块，二维画成一张表，
三维画成一个可以拖动旋转的“魔方”，四维以上拆成一排魔方。

打开 `index.html` 即可，没有构建步骤，也没有任何依赖。

## 怎么看

- **颜色跟着元素走**：新建的张量是 `torch.arange(n)`，每个元素按它最初的位置上色。`permute`、`transpose`、
  `view` 之后，看颜色挪到了哪里，就知道元素被搬到了哪里。变化有动画。
- **底层存储**：卡片下半部分是张量背后那块一维内存。上面同时列出 `shape`、`stride`、`offset`、
  `is_contiguous()`，以及这一步是“视图”（和上一步共用同一块存储）还是“新存储”（数据被复制或重新算出）。
- **悬停**：鼠标放到一个元素上，显示它的下标和它在存储里的位置
  （offset + i×stride[0] + j×stride[1] + …），存储里对应的那一格也会框出来；反过来悬停存储里的一格，
  张量里所有指向它的位置都会亮起来（`expand` 之后会有好几个）。
- **维度的颜色**：shape 里每个数字的颜色和图上那条轴的刻度颜色一致。最后一维横着，倒数第二维竖着，
  倒数第三维往纵深方向。

## 有哪些操作

- **视图**（不复制数据）：`view`、`transpose`、`permute`、`unsqueeze`、`squeeze`、`expand`、索引 `x[i]`、切片 `x[a:b:s]`
- **变形与复制**：`reshape`、`flatten`、`contiguous`、`flip`、`roll`、`repeat`、`cat`、`stack`、`tril`、`triu`
- **归约与计算**：`sum`、`mean`、`max`、`argmax`、`softmax`、`cumsum`、`x @ x.mT`、`x > c`、`masked_fill`

点一个按钮，先用默认参数做一次；之后在下面改参数，结果会直接替换这一步。参数不合法时，
显示的是PyTorch会报的那条错误，比如对 `transpose` 之后的张量做 `view`。

页面最下面是这一串操作对应的Python代码，点一行回到那一步，“复制代码”可以拿去在Python里核对。

## 和PyTorch不一样的地方

- 为了画得下，元素个数限制在512个以内。
- `cat` 和 `stack` 都拿 `x` 自己和自己拼。
- `mean`、`softmax` 遇到整数张量时，代码里会自动加 `.float()`。
- `view` 判断能否不复制，用的是PyTorch的 `computeStride` 同样的算法，所以 `transpose` 之后某些形状
  也能 `view`（只要不跨越不连续的维度）。
