# uv run python ch04/lenet5.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =========================
# 1. 超参数
# =========================
batch_size = 64
learning_rate = 0.001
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
# 3. 模型（LeNet-5）
# =========================
class LeNet5(nn.Module):

    def __init__(self):
        super().__init__()

        # Conv layer 1
        # 1×28×28 -> 6×28×28
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=6,
            kernel_size=5,
            padding=2
        )

        # MaxPool
        # 6×28×28 -> 6×14×14
        self.pool = nn.MaxPool2d(2, 2)

        # Conv layer 2
        # 6×14×14 -> 16×10×10
        self.conv2 = nn.Conv2d(
            in_channels=6,
            out_channels=16,
            kernel_size=5
        )

        # Fully connected layers
        # 16×5×5 = 400
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.conv1(x)) # Conv1
        x = self.pool(x)             # Pool1
        x = self.tanh(self.conv2(x)) # Conv2
        x = self.pool(x)             # Pool2
        x = x.view(-1, 16 * 5 * 5)   # Flatten
        x = self.tanh(self.fc1(x))   # Fully connected
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# =========================
# 4. 训练
# =========================
model = LeNet5()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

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
