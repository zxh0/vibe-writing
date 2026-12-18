# uv run python ch12/mini_gpt.py [--generate] [--greedy] [--temp 0.8] [--top-k 0] [--top-p 0]
import argparse
import warnings
import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# 1. 超参数
# =========================
d_model = 128      # 词元向量的维度
num_heads = 4      # 多头自注意力的头数
num_layers = 4     # 叠几层
ff_size = 512      # 前馈网络隐藏层的大小
seq_len = 100      # 每段训练文本的字符数，也是模型能看到的最长上文
batch_size = 64
learning_rate = 0.003
epochs = 10

parser = argparse.ArgumentParser()
parser.add_argument("--generate", action="store_true") # 跳过训练，直接加载训练好的参数
parser.add_argument("--seed", default="Long, long ago,") # 种子文本
parser.add_argument("--length", type=int, default=300)  # 生成多少个字符
parser.add_argument("--greedy", action="store_true")    # 每次都选概率最大的字符
parser.add_argument("--temp", type=float, default=1.0)  # 温度值
parser.add_argument("--top-k", type=int, default=0)     # 0表示不用Top-K
parser.add_argument("--top-p", type=float, default=0.0) # 0表示不用Top-P
args = parser.parse_args()
ckpt_file = "ch12/mini_gpt.pt"
warnings.filterwarnings("ignore") # 忽略PyTorch关于性能优化的提示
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

def make_batches():   # 把全文切成若干段，每段的目标是“下一个字符”
    n = (len(data) - 1) // (seq_len * batch_size)
    inputs = data[:n * seq_len * batch_size].view(batch_size, -1)
    targets = data[1:n * seq_len * batch_size + 1].view(batch_size, -1)
    for i in range(n):
        s = slice(i * seq_len, (i + 1) * seq_len)
        yield inputs[:, s].T, targets[:, s].T  # (seq, batch)

# =========================
# 3. 模型（只用解码器的Transformer）
# =========================
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, ff_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)  # 词嵌入
        self.position = nn.Embedding(seq_len, d_model)      # 位置向量，训练出来
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, ff_size, dropout=0.0, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x): # x: (seq, batch)
        pos = torch.arange(len(x)).unsqueeze(1)
        h = self.embedding(x) + self.position(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(len(x))
        h = self.blocks(h, mask=mask, is_causal=True)  # 只能看前面
        return self.linear(self.norm(h))

# =========================
# 4. 训练
# =========================
model = MiniGPT(vocab_size, d_model, num_heads, num_layers, ff_size)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

if args.generate:
    model.load_state_dict(torch.load(ckpt_file))
else:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        model.train()
        total_loss, steps = 0, 0
        for x, y in make_batches():
            optimizer.zero_grad()
            logits = model(x)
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
    ids = [c2i[c] for c in args.seed]
    for _ in range(args.length): # 每一步都把最近的seq_len个字符整个送进去
        x = torch.tensor([ids[-seq_len:]]).T                 # (seq, 1)
        idx = pick(model(x)[-1, 0])
        ids.append(idx)
    result = "".join(chars[i] for i in ids)

print("=" * 60)
print(result)
print("=" * 60)
