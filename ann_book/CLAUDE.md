# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

《人人能懂的人工神经网络》(ANN for the Rest of Us) — an accessible introduction to artificial neural networks for general readers, first draft complete, now under revision (the title page says so outright).

The premise, from `chapters/_preface.md`: 只要掌握中学阶段的基础数学知识，普通读者也完全能读懂人工神经网络. Two structural decisions follow from it, and the manuscript must honour both:

1. **History is the thread.** The book is 一部“人工神经网络的简史” — it walks forward from the 1940s artificial neuron through the perceptron, MLP, CNN, the 2012 deep-learning boom, RNN, LSTM, embeddings, Seq2Seq, attention, Transformer, GPT/BERT and LLMs. Chapter order *is* the historical order; a concept is introduced where history introduced it, not where a textbook would.
2. **Training is a black box.** Backpropagation, loss functions, and gradients are deferred to 第十四章 by design (the preface's 把训练过程当黑盒 section frames each topic as a game BOSS that must not be too hard too early). Earlier chapters state results and their consequences, never derivations.

See also the repo-wide conventions in `../CLAUDE.md` — notation, the prose/formula linters, and the Simplified-Chinese rules apply here too.

## Layout

| Path | Role |
|------|------|
| `chapters/_front.md` | 扉页 — title, English subtitle, version stamp, disclaimer, cover image |
| `chapters/_preface.md`, `chapters/chNN_slug.md` | **the manuscript source** — 前言, then one file per chapter, `chNN` matching 第N章, e.g. `ch01_neuron.md`; `afterword.md` and appendices `x_a_scientists.md` … `x_d_glossary.md` after them. Edit these. |
| `Book.md` | **generated** single-file manuscript. Never edit by hand. |
| `../scripts/merge.py` | the generator — see below |
| `outline.md` | the working plan agreed with the author on 2026-12-18 (chapter-by-chapter outline, conventions, work order); not part of the book, deleted once the book is done |
| `code/chNN/` | Python examples, one directory per chapter that has code |
| `draw/chNN.drawio` | draw.io sources, one per chapter (`_pre.drawio` for the preface), named the way `../scripts/export_drawio.py chNN` expects; `images/chNN/` holds the exported PNGs (gitignored) |
| `aigc/` | AI-generated art: the cover (`front.webp`) and one opening picture per chapter (`chNN.webp`, embedded right under the chapter title with a `>` caption) |

```bash
python3 ../scripts/merge.py            # regenerate Book.md
python3 ../scripts/merge.py -o /tmp/out.md
python3 ../scripts/merge.py --check    # exit 1 if Book.md is out of sync with chapters/ (version stamp ignored)
```

`merge.py` concatenates 扉页、前言、各章、后记、附录（每类里按文件名排）and, on the way through: inserts the page-break `<div>` between chapters, rewrites every relative asset path `../` → `./` (covering `../images/` and the cover's `../aigc/`), inserts the 自动生成 banner under the H1, and stamps `版本：vYYYY.MM.DD` with today's date. So **chapter files must not contain the page-break div or the banner**, and asset paths in `chapters/` are always written `../images/...` / `../aigc/...`.

## Chapters

前言, 第零章–第十五章, 后记, and appendices A–D. The structure was reworked with the author on 2026-12-18 (see `outline.md`): a new ch05 on the deep-learning boom (AlexNet, ResNet, residual connections, normalization), LSTM moved before embeddings to follow the timeline, and a new ch13 on LLMs ending with DeepSeek. The diffusion chapter (old ch14) was dropped the same day at the author's request (a separate book on diffusion may follow), so backprop is ch14 and applications ch15. Chapters 0–4 are the author's own and done; 6 is the author's text, finished by Claude on 2026-12-18 (TODOs cleared, real `char_rnn.py` output, an RNN history section, rewritten summary); 7 was rewritten by Claude on 2026-12-18 from the rough draft (gates, LSTM gate by gate, GRU, hand-set toy demo of long memory, char-level LSTM/GRU vs ch06's RNN, history; the word-level `word_lstm.py`/`word_gru.py` moved to `code/ch08/`); 8 is an AI first draft, brought in line with the new chapter order by Claude on 2026-12-18 (opening/closing bridges, the word-level demo is now `word_lstm.py` with Word2Vec-initialised embeddings and real output, code widths fixed, a matplotlib embedding plot); it still awaits the author's rewrite and three drawio figures plus two website screenshots marked TODO; 5 was written by Claude on 2026-12-18 and awaits the author's read-through (its summary figure is still a TODO); 9 was written by Claude on 2026-12-18 from its skeleton (`seq2seq.py --task date|copy`: date translation reaches 99.95%, digit copying collapses with length to show the bottleneck; the sequence-shapes figure is a TODO for the author); 10 was written by Claude on 2026-12-18 (`seq2seq_attn.py` adds Luong dot-product attention to ch09's model: copying 30+ digits goes 0% → 95.67%; `plot_attention.py` draws the heatmap from the `attention.json` it saves; the look-back figure is a TODO for the author); 11 was written by Claude on 2026-12-18 around the author's Q/K/V/score/attention figures and toy code (`toy_attention.py` extended with positional encoding, encoder layer and causal mask; `transformer.py` wraps `nn.Transformer` and copies 100% of digit strings; the QKV drawio page now holds both vector and matrix forms, so `qkv2.png` is gone; multi-head, encoder-layer and overall-architecture figures are TODOs for the author); 12 was written by Claude on 2026-12-18 (pre-training and fine-tuning, GPT-1, BERT, `mini_gpt.py` a char-level decoder-only Transformer compared with ch06–07's RNN/LSTM/GRU, GPT-2; its two figures are TODOs for the author); 13 was written by Claude on 2026-12-18 (scaling laws, GPT-3, InstructGPT/ChatGPT, MoE with `toy_moe.py`, reasoning models, DeepSeek-V3/R1; `plot_params.py` charts parameter counts; the RLHF pipeline figure is a TODO for the author); 14 was written by Claude on 2026-12-18 (loss functions, gradient descent with `toy_gd.py` and `plot_gd.py`, chain rule, backprop, `numpy_mlp.py` hand-written backprop matching ch03's PyTorch MLP at 91.73% vs 91.82%, vanishing gradients, overfitting; the forward/backward figure is a TODO for the author); 15 was written by Claude on 2026-12-18 (prompts, RAG with `toy_rag.py`, tool calling and agents with `toy_agent.py`, MCP, Skills; two flow figures are TODOs for the author). The afterword has a full draft, with three TODOs left for the author (personal reflections, what was revised and checked, sign-off). Chapters whose neighbours changed carry a `（TODO：章序调整后……）` note where their opening or closing bridge needs rewriting.

| # | Topic | | # | Topic |
|---|-------|-|---|-------|
| 00 | 基础知识 (math prerequisites) | | 09 | 编解码结构 (Seq2Seq) |
| 01 | 人工神经元 | | 10 | 注意力机制 |
| 02 | 单层神经网络 (perceptron) | | 11 | Transformer架构 |
| 03 | 多层神经网络 (MLP) | | 12 | GPT和BERT |
| 04 | 卷积神经网络 (CNN) | | 13 | 大语言模型 (scaling, ChatGPT, MoE, reasoning, DeepSeek) |
| 05 | 深度学习的崛起 (AlexNet, ResNet) | | 14 | 反向传播 |
| 06 | 循环神经网络 (RNN) | | 15 | 应用 (RAG / Agent / MCP / Skills) |
| 07 | 长短期记忆网络 (LSTM, GRU) | | | |
| 08 | 词元和词嵌入 | | | |

Running tasks tie the parts together: MNIST in part 1 (ch02–ch05), continuing tiny Shakespeare in part 2 and ch12, and a synthetic date-format translation task (plus digit copying) in ch09–ch11, generated on the fly, no download.

Appendices: A 科学家, B 论文, C 可视化工具, D 术语列表.

Chapter file conventions:

- Heading levels start at `#` (`# 第一章：人工神经元`), the same as the other books: `merge.py` demotes every chapter heading one level, so the only H1 in `Book.md` is the book title. Sections are `##`, subsections `###`.
- Every chapter ends with a `## 本章小结` section.
- **Appendix D (术语列表) is the authority on English→Chinese terminology.** Check it before introducing a new term, and add the term to it when you do.
- Plotted figures (charts, not diagrams) have no drawio page: their source is a `plot_*.py` in that chapter's code directory, declaring matplotlib with PEP 723, run as `uv run chNN/plot_x.py` from `code/` (no `python`), e.g. `code/ch05/plot_imagenet.py` → `images/ch05/imagenet.png`.
- Diagrams exported from draw.io are embedded as `<img src="../images/chNN/x.png" alt="x" width="N" />`, N being half the PNG's pixel width (`check-prose` rule 图片宽度; its `fix.py` rewrites N after a re-export). Migrated from `style="zoom:50%"` on 2026-12-18. Plain screenshots (Desmos plots and the like) use ordinary `![alt](../images/chNN/x.png)`.

## Code (`code/`)

uv-managed, Python 3.12+. Dependencies are `torch==2.2.2`, `torchvision==0.17.2`, `numpy<2`, `gensim`, `tiktoken`. The pins are not arbitrary: the author's Mac is x86_64, PyTorch stopped shipping wheels for it after 2.2.2, and that build needs NumPy 1.x. Downloads (`uv sync`, MNIST on first run) must bypass Claude Code's proxy: prefix with `env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy`. MNIST lands in `code/data/`, which is gitignored.

Every runnable PyTorch example follows one skeleton (settled 2026-12-18, ch02–ch04 done): a first-line `# uv run python chNN/x.py` comment, then five banner sections `1. 超参数`（ending with `torch.manual_seed(0)`）/ `2. 数据` / `3. 模型` / `4. 训练`（prints the parameter count, then one loss line per epoch）/ `5. 测试`（or 生成）. CPU only, no `device` handling. The seed makes the numbers quoted in the chapter reproducible, so after changing an example, re-run it and re-quote its output.

Run from inside `code/`, because that is how the manuscript cites them — the runnable examples carry their own invocation as a comment in the code block, e.g. `# uv run python ch02/perceptron.py`:

```bash
cd code
uv run python ch02/perceptron.py
```

The preface (公式、图表、代码) splits the examples into two kinds, and the distinction is load-bearing:

- **玩具代码** — `toy_*.py`. Short, plain-Python illustrations of a concept, meant to be read like 带有逻辑的示意图 rather than run. These are the files the `check-prose` skill's toy-code rules apply to.
- **可运行示例** — everything else (`perceptron.py`, `mlp.py`, `char_rnn.py`, `lenet5.py`, `word_lstm.py`, …). Real PyTorch that trains a small network on CPU. The book shows only key fragments and points readers at the repo for the rest. Not subject to the toy-code rules.

`check-prose` also verifies that a code block quoted in a chapter is byte-identical to the `.py` file it came from, so edit both sides together.

## Before committing a chapter

```bash
python3 ../.claude/skills/check-formulas/scripts/check.py chapters/ch01_neuron.md
python3 ../.claude/skills/check-prose/scripts/check.py    chapters/ch01_neuron.md
python3 ../scripts/merge.py
```

The online edition is https://zxh0.github.io/vibe-writing/ann, built by the workspace-wide pipeline (`scripts/build-site.mjs` at the repo root, see the root `CLAUDE.md`). Chapters go up one at a time: add the chapter file's name to this book's `published` list there.

Both linters take files, directories, or several paths, and recurse (`chapters/`, `code/`, or the whole book). The `fix.py` next to each `check.py` auto-fixes the mechanical rules; both accept `--dry-run`. They are repo-wide and configured by `../.claude/lint-scope.json` — see the root `CLAUDE.md`.

Note: chapters written before the current notation convention still use plain uppercase for vectors; they are being migrated one chapter at a time, so `check-prose` notation warnings in an old chapter are expected rather than new breakage.
