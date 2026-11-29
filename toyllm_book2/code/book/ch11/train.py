"""第十一章 · 教第七章的模型做加法（或减法）：全量微调，或者LoRA

和第九章的冷启动一样：1到3位数的题，按“a + b = c”的样子回答，只在
回答上算loss，1000步。不同的是可以选怎么训：

    --full          全量微调，所有参数都学，学习率默认1e-4
    不加--full      LoRA，只学A和B，学习率默认1e-3；--r、--alpha、
                    --targets选秩、缩放和加在哪些层

每隔--eval-every步，用固定的题量一次贪婪正确率（1到4位）。训完存两样：
LoRA的A和B（<runs>/<name>/adapter/，几兆），合并以后的完整模型
（<runs>/<name>/model/，第一本的引擎能直接读）。全量微调只存后者。

日志的第一行记下可训练参数有多少、优化器状态有多少；在GPU上还记下
显存的峰值。

运行：
    cd code
    uv run python book/ch11/train.py --name add-lora --device cpu
    # 在T4上（默认值）
    python book/ch11/train.py --name add-full --full \\
        --runs /content/drive/MyDrive/toyllm2/runs
"""

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from adamw import param_groups
from arith import make, question, solution
from chat_template import EOT, ChatTemplate
from config import CODE
from export import load as load_model
from export import save as export_model
from lora import add_lora, count_trainable, merge_lora, save_adapter
from rollout import accuracy, fixed_problems
from schedule import lr_at


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_batch(rng, chat, B, max_digits, op, device):
    """B道题，两个数各取1到max_digits位，拼成对话，补齐到一样长。"""
    seqs = []
    for _ in range(B):
        a, b = make(rng, rng.randint(1, max_digits),
                    rng.randint(1, max_digits), op)
        seqs.append(chat.render([
            {"role": "user", "content": question(a, b, op)},
            {"role": "assistant", "content": solution(a, b, op)}]))
    T = max(len(ids) for ids, _ in seqs)
    rows = torch.full((B, T), EOT)
    learn = torch.zeros((B, T), dtype=torch.bool)
    for i, (ids, mask) in enumerate(seqs):
        rows[i, :len(ids)] = torch.tensor(ids)
        learn[i, :len(ids)] = torch.tensor(mask, dtype=torch.bool)
    x, y = rows[:, :-1], rows[:, 1:].masked_fill(~learn[:, 1:], -100)
    return x.to(device), y.to(device)


def show(acc, label):
    cells = "  ".join(f"{d}位 {v:6.1%}" for d, v in acc.items())
    print(f"{label}  {cells}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="add-lora")
    ap.add_argument("--init", type=Path,
                    default=CODE / "runs" / "sft" / "model")
    ap.add_argument("--runs", type=Path, default=CODE / "runs")
    ap.add_argument("--op", default="+", choices=["+", "-"])
    ap.add_argument("--full", action="store_true", help="全量微调")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=None,
                    help="缩放，默认是2r")
    ap.add_argument("--targets", default="q,k,v,o,gate,up,down")
    ap.add_argument("--max-digits", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None,
                    help="默认：全量1e-4，LoRA 1e-3")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=200,
                    help="每种位数用几道题量正确率")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.full else 1e-3
    if args.alpha is None:
        args.alpha = 2 * args.r

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok_path = args.init / "tokenizer.json"
    chat = ChatTemplate(Tokenizer.from_file(str(tok_path)))
    model = load_model(args.init).to(args.device)
    if not args.full:
        add_lora(model, args.r, args.alpha, args.targets)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=args.lr,
                            betas=(0.9, 0.95), eps=1e-8)
    fp16 = args.device == "cuda"
    amp = (torch.autocast("cuda", dtype=torch.float16) if fp16
           else nullcontext())
    scaler = torch.cuda.amp.GradScaler(enabled=fp16)
    tests = fixed_problems([1, 2, 3, 4], args.eval_n, args.op)

    run_dir = args.runs / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "log.jsonl").open("w")

    def record(rec):
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()

    trainable = count_trainable(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {trainable:,} 个，全部 {total:,} 个", flush=True)
    with amp:
        acc = accuracy(model, chat, tests, args.op)
    show(acc, "第    0步")
    record({"step": 0, "acc": acc, "trainable": trainable, "total": total,
            **{k: str(v) for k, v in vars(args).items()}})
    if fp16:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_time = 0.0
    for step in range(args.steps):
        t1 = time.perf_counter()
        lr = lr_at(step, args.lr, args.warmup, args.steps, args.lr / 10)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_batch(rng, chat, args.batch, args.max_digits, args.op,
                         args.device)
        with amp:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        loss = loss.item()             # 等这一步真的算完，再计时
        train_time += time.perf_counter() - t1
        done = step + 1
        rec = {"step": done, "loss": loss, "lr": lr, "time": train_time}
        if done % 50 == 0 or done == args.steps:
            print(f"第{done:>5}步  loss {loss:.4f}  "
                  f"纯训练{train_time:.0f}秒", flush=True)
        if done % args.eval_every == 0 or done == args.steps:
            with amp:
                rec["acc"] = accuracy(model, chat, tests, args.op)
            show(rec["acc"], f"第{done:>5}步")
        record(rec)

    state = sum(s[k].numel() for s in opt.state.values()
                for k in ("exp_avg", "exp_avg_sq"))
    end = {"train_time": train_time, "wall": time.perf_counter() - t0,
           "opt_state": state}
    if fp16:
        end["peak_mem"] = torch.cuda.max_memory_allocated()
        print(f"显存峰值 {end['peak_mem'] / 2**20:.0f} MiB")
    record(end)
    log.close()
    if not args.full:
        save_adapter(model, run_dir / "adapter")
        merge_lora(model)
    out = run_dir / "model"
    export_model(model, out, tok_path)
    print(f"纯训练{train_time / 60:.1f}分钟，模型目录存到 {out}")


if __name__ == "__main__":
    main()
