# uv run python ch08/word_lstm.py [--generate] [--greedy] [--temp 0.8] [--top-k 0] [--top-p 0]
import argparse
import re
import torch
import torch.nn as nn
import torch.optim as optim
from gensim.models import Word2Vec

# =========================
# 1. 超参数
# =========================
embed_size = 128   # 词嵌入维度
hidden_size = 256
num_layers = 2
seq_len = 30       # 每段训练文本的词元数
batch_size = 64
learning_rate = 0.003
epochs = 10

parser = argparse.ArgumentParser()
parser.add_argument("--generate", action="store_true") # 跳过训练，直接加载训练好的参数
parser.add_argument("--seed", default="Long, long ago,") # 种子文本
parser.add_argument("--length", type=int, default=80)   # 生成多少个词元
parser.add_argument("--greedy", action="store_true")    # 每次都选概率最大的词元
parser.add_argument("--temp", type=float, default=1.0)  # 温度值
parser.add_argument("--top-k", type=int, default=0)     # 0表示不用Top-K
parser.add_argument("--top-p", type=float, default=0.0) # 0表示不用Top-P
args = parser.parse_args()
ckpt_file = "ch08/word_lstm.pt"
torch.manual_seed(0) # 固定随机种子，每次运行的结果都一样

# =========================
# 2. 数据（迷你莎士比亚文集，按单词切分）
# =========================
def tokenize(text):
    raw = re.findall(r"\n|[A-Za-z']+|[^A-Za-z'\s]", text)
    return ["<nl>" if t == "\n" else t.lower() for t in raw]

def detokenize(tokens): # 把词元拼回文本：单词前加空格，标点不加
    out = ""
    for t in tokens:
        if t == "<nl>":
            out += "\n"
        elif out and out[-1] != "\n" and t[0].isalpha():
            out += " " + t
        else:
            out += t
    return out

text = open("tiny_shakespeare.txt", encoding="utf-8").read()
tokens = tokenize(text)
vocab = sorted(set(tokens))                   # 词表
t2i = {t: i for i, t in enumerate(vocab)}     # 词元 -> 词元ID
vocab_size = len(vocab)
data = torch.tensor([t2i[t] for t in tokens])
print(f"Tokens: {len(tokens):,}, Vocab size: {vocab_size:,}")

def make_batches():   # 把全文切成若干段，每段的目标是“下一个词元”
    n = (len(data) - 1) // (seq_len * batch_size)
    inputs = data[:n * seq_len * batch_size].view(batch_size, -1)
    targets = data[1:n * seq_len * batch_size + 1].view(batch_size, -1)
    for i in range(n):
        s = slice(i * seq_len, (i + 1) * seq_len)
        yield inputs[:, s].T, targets[:, s].T  # (seq, batch)

# =========================
# 3. 模型（嵌入层 + 两层LSTM + 一个全连接层）
# =========================
class WordLSTM(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.LSTM(embed_size, hidden_size, num_layers)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None): # x: (seq, batch)，是一串词元ID
        emb = self.embedding(x)        # 查表：(seq, batch, embed)
        out, hidden = self.rnn(emb, hidden)
        logits = self.linear(out)
        return logits, hidden

# =========================
# 4. 训练
# =========================
model = WordLSTM(vocab_size, embed_size, hidden_size, num_layers)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

if args.generate:
    model.load_state_dict(torch.load(ckpt_file))
else:
    # 先用Word2Vec预训练词嵌入，作为嵌入矩阵的初始值
    lines = [tokenize(line) for line in text.split("\n") if line.strip()]
    w2v = Word2Vec(lines, vector_size=embed_size, window=5, min_count=1,
                   epochs=10, seed=0, workers=1)
    for t, i in t2i.items():
        if t in w2v.wv:
            model.embedding.weight.data[i] = torch.tensor(w2v.wv[t])

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        model.train()
        total_loss, steps, hidden = 0, 0, None
        for x, y in make_batches():
            if hidden is not None:  # 状态接着用，但不再往前追溯
                hidden = tuple(t.detach() for t in hidden)
            optimizer.zero_grad()
            logits, hidden = model(x, hidden)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss, steps = total_loss + loss.item(), steps + 1
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/steps:.4f}")
    torch.save(model.state_dict(), ckpt_file)

# =========================
# 5. 生成
# =========================
def pick(logits): # 从一组分数中选出下一个词元的ID
    if args.greedy:
        return logits.argmax().item()
    logits = logits / args.temp                              # 温度值
    if args.top_k > 0:                                       # Top-K
        kth = torch.topk(logits, args.top_k).values[-1]
        logits[logits < kth] = -float("inf")
    if args.top_p > 0:                                       # Top-P
        sorted_logits, idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(torch.softmax(sorted_logits, 0), 0)
        drop = cum - torch.softmax(sorted_logits, 0) >= args.top_p
        logits[idx[drop]] = -float("inf")
    probs = torch.softmax(logits, 0)
    return torch.multinomial(probs, 1).item()                # 按概率采样

model.eval()
with torch.no_grad():
    seed = tokenize(args.seed)
    seed_ids = torch.tensor([[t2i[t]] for t in seed])        # (seq, 1)
    logits, hidden = model(seed_ids)                         # 种子阶段
    result = seed
    for _ in range(args.length):                             # 生成阶段
        idx = pick(logits[-1, 0])
        result.append(vocab[idx])
        logits, hidden = model(torch.tensor([[idx]]), hidden)

print("=" * 60)
print(detokenize(result))
print("=" * 60)
