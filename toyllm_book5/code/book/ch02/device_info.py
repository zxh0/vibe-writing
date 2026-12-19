"""T4长什么样：从PyTorch和nvidia-smi读出这块GPU的各项规格。

    python book/ch02/device_info.py

有些字段只有新版本的torch才有，读不到的就跳过。
"""

import shutil
import subprocess

import torch

from gpu import pad

FIELDS = [
    ("multi_processor_count", "SM个数", ""),
    ("warp_size", "每个warp的线程数", ""),
    ("max_threads_per_multi_processor", "每个SM最多驻留的线程", ""),
    ("max_threads_per_block", "每个block最多的线程", ""),
    ("regs_per_multiprocessor", "每个SM的寄存器（32位）", ""),
    ("shared_memory_per_multiprocessor", "每个SM的共享内存", "KiB"),
    ("shared_memory_per_block", "每个block默认可用的共享内存", "KiB"),
    ("shared_memory_per_block_optin", "每个block最多可申请的共享内存", "KiB"),
    ("L2_cache_size", "L2缓存", "KiB"),
    ("total_memory", "显存", "GiB"),
]


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    p = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability()
    print(f"{p.name}，计算能力{cap[0]}.{cap[1]}（sm{cap[0]}{cap[1]}）")
    for attr, name, unit in FIELDS:
        v = getattr(p, attr, None)
        if v is None:
            continue
        if unit == "KiB":
            v = f"{v // 1024}KiB"
        elif unit == "GiB":
            v = f"{v / 2**30:.1f}GiB"
        print(f"  {pad(name, 30)}{v}")

    if shutil.which("nvidia-smi"):
        q = ("clocks.max.sm,clocks.max.memory,power.limit,"
             "pcie.link.gen.max,pcie.link.width.max")
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()
        sm, mem, power, gen, width = [x.strip() for x in out.split(",")]
        print(f"  {pad('SM最高频率', 30)}{sm}")
        print(f"  {pad('显存最高频率', 30)}{mem}")
        print(f"  {pad('功耗上限', 30)}{power}")
        print(f"  {pad('PCIe', 30)}第{gen}代，x{width}")


if __name__ == "__main__":
    main()
