# 随书代码

《自己动手写LLM算子》的代码，每章一个目录：`book/ch01/`、`book/ch02/`……每章在上一章的基础上改，自成一体。

本地只做正确性检查（作者的机器是Intel Mac，没有CUDA也没有TPU）：

    ./download_model.sh            # 下载SmolLM2-135M，约272MB
    uv sync --group dev
    uv run python book/ch01/check_hf.py
    uv run python book/ch01/generate.py

测速都在Colab上做，每章的`colab.ipynb`打开就能跑，跑出来的原始输出放在`data/chNN/t4/`或`data/chNN/v5e/`下。
