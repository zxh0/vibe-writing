# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

自己动手写LLM算子 (title provisional, English working title *Write Toy LLM Kernels for GPU and TPU (from Scratch)*) — the fifth toyllm book. Chapter 1 writes a minimal SmolLM2-135M engine from scratch on plain PyTorch tensor ops, lists the kernels PyTorch launches for one decode, and replaces them one by one with hand-written ones: CUDA C++ first, then Triton, then the same model ported to JAX on a TPU v5e with Pallas kernels. Every kernel is checked against PyTorch, alone and inside the engine, and every timing is compared to a roofline estimate made beforehand.

**Still a plan.** Read `README.md` first: its 写作原则 are this book's standing rules (self-contained, one operator per chapter, check everything against PyTorch, predict before measuring, write each operator in CUDA, Triton and Pallas, free Colab hardware only). Its 硬件 table is from memory and must be verified before any number enters a chapter; its 技术选择（待定） and PoC (P0 environment through P4 quotas) sections list what is not decided; do not treat them as decided. `outline.md` is the plan (four parts, 20 chapters; part four, TPU, is about a third of the book by the author's decision). There is no `research.md` yet.

Decided with the author on 2026-12-19: the book belongs to the toyllm series (same method and model as book 1; the xpu books stay about chips and are cited for matmul tiling and TPU design). Also decided that day: **the book is self-contained**. It uses no code from book 1 and must read smoothly for someone who never read it; book 1 may be mentioned where useful, but never required. Do not copy or import anything from `../toyllm_book1/code/`. Both CUDA C++ and Triton are covered; TPU takes about a third.

See also the workspace `../CLAUDE.md`: prose rules and the shared lint skills apply here. Notation follows the toyllm books (Goodfellow: bold uppercase = matrix), so `../.claude/lint-scope.json` disables `符号记法/粗体大写` for this book.

## Layout and status

`chapters/` holds only `_front.md` and `_preface.md`, both frames; chapter files will use the toyllm naming (`chNN_slug.md`, `afterword.md`, `x_a_*.md`). No `draw/`, `images/`, `aigc/` or site entry yet (the `BOOKS` table in `../scripts/build-site.mjs` has no row for this book).

`code/` is one uv project (`pyproject.toml` pins torch<2.3 and numpy<2 for the author's Mac; `transformers<5` is dev-only, used by `check_hf.py` and nowhere in the engine). `./download_model.sh` fetches SmolLM2-135M into `code/models/` (gitignored). Run with `uv run python book/ch01/<script>.py` from `code/`; downloads and `uv sync` must bypass Claude Code's proxy (`env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy`). `code/book/chNN/` holds one self-contained directory per chapter, each built from the previous one.

`code/book/ch01/` (written 2026-12-19, chapter prose not started):

- `model.py`: the engine, about 200 lines. Each step is a module-level function listed in `OPS` (`embedding`, `rms_norm`, `linear`, `rope`, `cache_write`, `attention`, `silu_mul`, `add`, `lm_head`); `Model.forward` calls them through module globals, so `trace_decode.py` can wrap each in `record_function` and later chapters can swap one function. Single sequence, no batch dim: `x` is `(T, 576)`, heads are `(9, T, 64)`. KV cache preallocated to `max_len` (2048). RMSNorm and softmax upcast to fp32 like `transformers`. Verified locally: prefill logits **bit-identical** to `transformers` (eager, fp32, relative error 0.00e+00) and 60 greedy tokens identical.
- `generate.py`: greedy generation on a device/dtype, compared to CPU fp32 (first diverging token, prefill logits error). On the Mac, bf16 matches 21 of 30 tokens, relative error 8.7e-3.
- `check_hf.py`: the `transformers` check above, local only.
- `bench.py`: prefill (128 tokens) and per-step decode, median after warmup, plus a 512 MiB copy for measured bandwidth. Mac CPU fp32: 38.2 ms/step, 16 GB/s.
- `trace_decode.py`: `torch.profiler` over 10 decode steps after a 128-token prompt; per-op table (calls, CPU ms, GPU ms, kernels per step), GPU busy fraction, top 15 kernels, chrome trace. Its CUDA branch has not run yet.
- `probe.py`: environment, `load_inline` compile of a small add kernel, Triton add and a `tl.dot` matmul (2048², fp16) vs torch. CUDA-only; not run yet.
- `colab.ipynb`: runs all of the above on a T4 and zips `/content/results/`; the zip unpacks into `code/book/ch01/t4/`. It sparse-clones the public mirror, so the code must be synced there first.

## Environment constraints

The author's machine is a 2019 Intel MacBook Pro: no CUDA, no TPU, and torch pinned to 2.2.2 (see `../toyllm_book1/code/CLAUDE.md`). Every measurement runs on Colab's free tier, which offers a T4 GPU (sm75: no native bf16, no FlashAttention kernel) and a TPU v5e-1 (seen in Colab's runtime dialog on 2026-12-19). Colab notebooks sparse-clone the public mirror https://github.com/zxh0/vibe-writing, so code must be pushed before a run. Raw run output is kept in the chapter's code directory (`t4/`, `v5e/`) and every number quoted in prose must come from there. Locally, only correctness can be checked: Triton's `TRITON_INTERPRET=1` and Pallas's `interpret=True` (whether both work on this Mac is PoC question P3).
