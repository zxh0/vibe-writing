"""第十三章 · 下载三个测试集，以及两个被测的模型

测试集都是公开的，存到data/bench/：

    MMLU       57个科目的四选一题，测试集14,042道，开发集每科5道
               （cais/mmlu，MIT许可证）
    HellaSwag  给一段情境，从四个结尾里挑最合理的，验证集10,042道
               （Rowan/hellaswag，MIT许可证）
    GSM8K      小学数学应用题，要写出解题过程和答案，测试集1,319道
               （openai/gsm8k，MIT许可证）

模型存到models/：SmolLM2-135M和Qwen3-0.6B，第四章、第十章已经下过的
就跳过。我们自己的模型在runs/pretrain/model/，第六章训的。

运行（总共两三百兆，几分钟）：
    cd code
    env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \\
        uv run python book/ch13/download.py
"""

import urllib.request

from config import DATA, MODELS

HF = "https://huggingface.co"
BENCH = DATA / "bench"
ONE = "00000-of-00001.parquet"
FILES = {
    "mmlu_test.parquet": f"cais/mmlu/resolve/main/all/test-{ONE}",
    "mmlu_dev.parquet": f"cais/mmlu/resolve/main/all/dev-{ONE}",
    "hellaswag_val.parquet": f"Rowan/hellaswag/resolve/main/data/validation-{ONE}",
    "gsm8k_test.parquet": f"openai/gsm8k/resolve/main/main/test-{ONE}",
    "gsm8k_train.parquet": f"openai/gsm8k/resolve/main/main/train-{ONE}",
}
MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json"]
REPOS = {"SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M",
         "Qwen3-0.6B": "Qwen/Qwen3-0.6B"}


def download(url, path):
    """先写到.part，下完再改名，断了重跑会接着下。"""
    if path.exists():
        return
    print(f"下载 {path.name} ...", flush=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
    with urllib.request.urlopen(req) as resp, open(part, "ab") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    part.rename(path)


def main():
    BENCH.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        download(f"{HF}/datasets/{path}", BENCH / name)
        print(f"{name:<24}{(BENCH / name).stat().st_size:>12,} 字节")
    for name, repo in REPOS.items():
        out = MODELS / name
        out.mkdir(parents=True, exist_ok=True)
        for f in MODEL_FILES:
            download(f"{HF}/{repo}/resolve/main/{f}", out / f)
        size = (out / "model.safetensors").stat().st_size
        print(f"{name:<24}{size:>12,} 字节")


if __name__ == "__main__":
    main()
