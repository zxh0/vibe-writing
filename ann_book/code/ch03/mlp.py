# uv run python ch03/mlp.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =========================
# 1. 超参数
# =========================
batch_size = 64
learning_rate = 0.01
epochs = 5
torch.manual_seed(0) # 固定随机种子，每次运行的结果都一样

# =========================
# 2. 数据（MNIST，首次运行自动下载）
# =========================
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# =========================
# 3. 模型（多层感知机）
# =========================
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 300) # 第一层：784 -> 300
        self.fc2 = nn.Linear(300, 100)   # 第二层：300 -> 100
        self.fc3 = nn.Linear(100, 10)    # 输出层：100 -> 10
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28) # 展平
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x) # 不需要softmax
        return x

# =========================
# 4. 训练
# =========================
model = MLP()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}")

# =========================
# 5. 测试
# =========================
model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        predicted = model(images).argmax(dim=1)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / len(test_dataset):.2f}%")
