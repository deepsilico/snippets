import torch
import torch.nn as nn
import torch.optim as optim
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Define a tiny neural network
class groundNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(1, 4)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(4, 1)

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.linear2(x)
        return x

model = groundNet()

# 2. Create simple data
x = torch.randn(16, 1)
y = 2 * x

# 3. Loss + optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# Store loss
loss_history = []

# 4. Training loop
for step in range(20):
    optimizer.zero_grad()
    y_pred = model(x)
    loss = criterion(y_pred, y)
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    print(f"Step {step:02d} | Loss = {loss.item():.4f}")

# 5. Plot with MSE equation in title
sns.set(style="whitegrid")
plt.figure(figsize=(8, 4))
sns.lineplot(x=list(range(len(loss_history))), y=loss_history, marker="o")
plt.xlabel("Training Step")
plt.ylabel("Loss (MSE)")
plt.title(r"Loss Curve for TinyNet Training  (MSE = $\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$)")
plt.show()
