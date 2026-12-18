# uv run python ch11/transformer.py [--task date|copy]
import argparse
import datetime
import math
import warnings
import random
import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# 1. 超参数
# =========================
d_model = 64      # 词嵌入和每一层输出的维度
num_heads = 4     # 多头自注意力的头数
num_layers = 2    # 编码器和解码器各叠几层
ff_size = 256     # 前馈网络隐藏层的大小
num_train = 20000  # 训练样本数
num_test = 2000    # 测试样本数
batch_size = 64
learning_rate = 0.001
epochs = 10

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="date", choices=["date", "copy"])
args = parser.parse_args()
warnings.filterwarnings("ignore") # 忽略PyTorch关于性能优化的提示
random.seed(0)
torch.manual_seed(0) # 固定随机种子，每次运行的结果都一样

# =========================
# 2. 数据（现场生成）
#    date：各种写法的日期 -> YYYY-MM-DD
#    copy：一串随机数字 -> 原样抄一遍
# =========================
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth",
            "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
            "thirteenth", "fourteenth", "fifteenth", "sixteenth",
            "seventeenth", "eighteenth", "nineteenth", "twentieth",
            "twenty-first", "twenty-second", "twenty-third",
            "twenty-fourth", "twenty-fifth", "twenty-sixth",
            "twenty-seventh", "twenty-eighth", "twenty-ninth", "thirtieth",
            "thirty-first"]

def random_date():
    start = datetime.date(1950, 1, 1)
    return start + datetime.timedelta(days=random.randrange(36524))

def write_date(d): # 随机挑一种写法
    y, m, dd = d.year, d.month, d.day
    mon, w = MONTHS[m - 1], WEEKDAYS[d.weekday()]
    return random.choice([
        f"{dd} {mon} {y}",                          # 12 March 2014
        f"{mon} {dd}, {y}",                         # March 12, 2014
        f"{dd} {mon[:3]} {y}",                      # 12 Mar 2014
        f"{mon[:3]} {dd}, {y}",                     # Mar 12, 2014
        f"{mon.lower()} {dd} {y}",                  # march 12 2014
        f"{w}, {mon} {dd}, {y}",                    # Wednesday, March 12, 2014
        f"{w[:3]}, {dd} {mon[:3]} {y}",             # Wed, 12 Mar 2014
        f"the {ORDINALS[dd - 1]} of {mon}, {y}",    # the twelfth of March, 2014
        f"{dd:02d}.{m:02d}.{y}",                    # 12.03.2014
        f"{m}/{dd}/{y}",                            # 3/12/2014
        f"{y}年{m}月{dd}日",                         # 2014年3月12日
    ])

def random_digits(): # 5到40个随机数字
    return "".join(random.choices("0123456789", k=random.randint(5, 40)))

def make_samples(n):
    if args.task == "copy":
        return [(s, s) for s in (random_digits() for _ in range(n))]
    dates = [random_date() for _ in range(n)]
    return [(write_date(d), d.isoformat()) for d in dates]

train_samples = make_samples(num_train)
test_samples = make_samples(num_test)

# 输入和输出共用一张字符表，0号留给填充，1号和2号是起始符和结束符
chars = sorted(set("".join(s + t for s, t in train_samples + test_samples)))
vocab = ["<pad>", "<s>", "</s>"] + chars
c2i = {c: i for i, c in enumerate(vocab)}
vocab_size = len(vocab)
max_len = max(len(s) for s, _ in train_samples + test_samples)
print(f"Vocab size: {vocab_size}, Max input length: {max_len}")
for s, t in train_samples[:3]:
    print(f"{s:>40} -> {t}")

def encode_input(s): # 右侧用0填充，所有输入都一样长
    return [c2i[c] for c in s] + [0] * (max_len - len(s))

def encode_batch(samples): # 输出前加<s>，后加</s>，右侧用0填充
    x = [encode_input(s) for s, _ in samples]
    n = max(len(t) for _, t in samples) + 2
    y = [[1] + [c2i[c] for c in t] + [2] + [0] * (n - len(t) - 2)
         for _, t in samples]
    return torch.tensor(x).T, torch.tensor(y).T  # (seq, batch)

# =========================
# 3. 模型（PyTorch自带的Transformer + 嵌入层 + 位置编码）
# =========================
def positional_encoding(max_len, d_model): # 原论文的正弦、余弦位置编码
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
    pe = torch.zeros(max_len, 1, d_model)
    pe[:, 0, 0::2] = torch.sin(pos * div)
    pe[:, 0, 1::2] = torch.cos(pos * div)
    return pe

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, ff_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer("pe", positional_encoding(64, d_model))
        self.transformer = nn.Transformer(
            d_model, num_heads, num_layers, num_layers, ff_size, dropout=0.0)
        self.linear = nn.Linear(d_model, vocab_size)

    def embed(self, x): # 词嵌入 + 位置编码
        return self.embedding(x) + self.pe[:len(x)]

    def forward(self, x, y): # x: (src_seq, batch)，y: (tgt_seq, batch)
        causal = self.transformer.generate_square_subsequent_mask(len(y))
        out = self.transformer(
            self.embed(x), self.embed(y), tgt_mask=causal,
            src_key_padding_mask=(x == 0).T,    # 不看输入里的填充符
            memory_key_padding_mask=(x == 0).T)
        return self.linear(out)

    def translate(self, s): # 测试时把已经生成的部分喂回去，逐个生成
        x = torch.tensor([encode_input(s)]).T
        y, result = [1], ""
        for _ in range(max_len + 1):
            logits = self(x, torch.tensor([y]).T)
            idx = logits[-1, 0].argmax().item()
            if idx == 2:  # 结束符
                break
            y.append(idx)
            result += vocab[idx]
        return result

# =========================
# 4. 训练
# =========================
model = Seq2SeqTransformer(vocab_size, d_model, num_heads, num_layers, ff_size)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss(ignore_index=0) # 填充的位置不算损失
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
for epoch in range(epochs):
    model.train()
    random.shuffle(train_samples)
    total_loss, steps = 0, 0
    for i in range(0, num_train, batch_size):
        x, y = encode_batch(train_samples[i:i + batch_size])
        optimizer.zero_grad()
        logits = model(x, y[:-1])  # 输入<s>和前面的字符，预测下一个字符
        loss = criterion(logits.reshape(-1, vocab_size), y[1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss, steps = total_loss + loss.item(), steps + 1
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/steps:.4f}")

# =========================
# 5. 测试
# =========================
model.eval()
groups = {}  # 按输入长度分组统计准确率
with torch.no_grad():
    for i, (s, t) in enumerate(test_samples):
        result = model.translate(s)
        if i < 8:
            print(f"{s:>40} -> {result} {'✓' if result == t else '✗'}")
        key = min(len(s) // 10 * 10, 30)
        groups.setdefault(key, []).append(result == t)

correct = sum(sum(g) for g in groups.values())
print(f"Accuracy: {correct / num_test:.2%}")
for key in sorted(groups):
    g = groups[key]
    name = f"{key}~{key + 9}" if key < 30 else f"{key}+"
    print(f"  length {name:>5}: {sum(g) / len(g):.2%} ({len(g)})")

