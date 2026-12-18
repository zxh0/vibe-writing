# uv run python ch06/char_rnn.py [--generate] [--greedy] [--temp 0.8] [--top-k 0] [--top-p 0]
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# 1. 超参数
# =========================
hidden_size = 256
num_layers = 2
seq_len = 100      # 每段训练文本的字符数
batch_size = 64
learning_rate = 0.003
epochs = 10
ckpt_file = "ch06/char_rnn.pt"

parser = argparse.ArgumentParser()
parser.add_argument("--generate", action="store_true") # 跳过训练，直接加载训练好的参数
parser.add_argument("--seed", default="Long, long ago,") # 种子文本
parser.add_argument("--length", type=int, default=300)  # 生成多少个字符
parser.add_argument("--greedy", action="store_true")    # 每次都选概率最大的字符
parser.add_argument("--temp", type=float, default=1.0)  # 温度值
parser.add_argument("--top-k", type=int, default=0)     # 0表示不用Top-K
parser.add_argument("--top-p", type=float, default=0.0) # 0表示不用Top-P
args = parser.parse_args()
torch.manual_seed(0) # 固定随机种子，每次运行的结果都一样

# =========================
# 2. 数据（迷你莎士比亚文集）
# =========================
text = open("tiny_shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))                     # 字符集
c2i = {c: i for i, c in enumerate(chars)}     # 字符 -> 索引
vocab_size = len(chars)
data = torch.tensor([c2i[c] for c in text])
print(f"Characters: {len(text):,}, Vocab size: {vocab_size}")

def one_hot(indices): # (seq, batch) -> (seq, batch, vocab)
    return nn.functional.one_hot(indices, vocab_size).float()

def make_batches():   # 把全文切成若干段，每段的目标是“下一个字符”
    n = (len(data) - 1) // (seq_len * batch_size)
    inputs = data[:n * seq_len * batch_size].view(batch_size, -1)
    targets = data[1:n * seq_len * batch_size + 1].view(batch_size, -1)
    for i in range(n):
        s = slice(i * seq_len, (i + 1) * seq_len)
        yield inputs[:, s].T, targets[:, s].T  # (seq, batch)

# =========================
# 3. 模型（两层RNN + 一个全连接层）
# =========================
class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers):
        super().__init__()
        self.rnn    = nn.RNN(vocab_size, hidden_size, num_layers)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, x_oh, hidden=None):
        out, hidden = self.rnn(x_oh, hidden)
        logits = self.linear(out)
        return logits, hidden

# =========================
# 4. 训练
# =========================
model = CharRNN(vocab_size, hidden_size, num_layers)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

if args.generate:
    model.load_state_dict(torch.load(ckpt_file))
else:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        model.train()
        total_loss, steps, hidden = 0, 0, None
        for x, y in make_batches():
            if hidden is not None:
                hidden = hidden.detach() # 隐藏状态接着用，但不再往前追溯
            optimizer.zero_grad()
            logits, hidden = model(one_hot(x), hidden)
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
def pick(logits): # 从一组分数中选出下一个字符的索引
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
    seed_ids = torch.tensor([[c2i[c]] for c in args.seed])   # (seq, 1)
    logits, hidden = model(one_hot(seed_ids))                # 种子阶段
    result = args.seed
    for _ in range(args.length):                             # 生成阶段
        idx = pick(logits[-1, 0])
        result += chars[idx]
        logits, hidden = model(one_hot(torch.tensor([[idx]])), hidden)

print("=" * 60)
print(result)
print("=" * 60)
