######## --- REGRESSIYA MASALASINI NEYRON TARMOQLAR BILAN YECHISH ----- #########
# Tarmoq: 2 kirish (x1, x2) -> 2 yashirin neyron (a1, a2) -> 1 chiqish (y_hat)
# 1-qism: bitta namuna, bitta qadam (NumPy, qo'lda)
# 2-qism: barcha namunalar, ko'p epoch (NumPy, qo'lda)
# 3-qism: xuddi shu tarmoq PyTorch bilan

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim



# MA'LUMOT


# Ikki xususiyatli data yaratish
X, y = make_regression(n_samples=100, n_features=2, noise=10, random_state=42)
print(X[:5])

# kiruvchi qiymatlarni standartlashtirish
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = (y - y.mean()) / y.std()
print(X.shape, y.shape)          # (100, 2) (100,)
print(y[:10])

plt.scatter(X[:, 0], y, color="r")
plt.xlabel("x1")
plt.ylabel("y")
plt.title("Ma'lumot")
plt.show()



# 1-QISM: BITTA NAMUNA, BITTA QADAM


np.random.seed(42)
w_11 = np.random.rand()
w_12 = np.random.rand()
w_13 = np.random.rand()
w_14 = np.random.rand()
w_21 = np.random.rand()
w_22 = np.random.rand()
b_11 = np.random.rand()
b_12 = np.random.rand()
b_2 = np.random.rand()

# ---- Oldinga tarqalish (Forward propagation) 
# hozircha aktivatsiya yo'q: g(z) = z
a1 = b_11 + w_11 * X[0, 0] + w_13 * X[0, 1]
a2 = b_12 + w_12 * X[0, 0] + w_14 * X[0, 1]

y_hat_0 = b_2 + a1 * w_21 + a2 * w_22
print("y_hat_0:", y_hat_0, "  haqiqiy y:", y[0])

xatolik = (y_hat_0 - y[0]) ** 2
print("xatolik:", xatolik)

# ---- Orqaga tarqalish (Backpropagation) 
d_J = 2 * (y_hat_0 - y[0])
d_w22 = d_J * a2
d_w21 = d_J * a1
d_b2 = d_J
d_w14 = d_J * w_22 * X[0, 1]
d_w13 = d_J * w_21 * X[0, 1]
d_w12 = d_J * w_22 * X[0, 0]
d_w11 = d_J * w_21 * X[0, 0]
db_11 = d_J * w_21
db_12 = d_J * w_22

# ---- Parametrlarni yangilash 
lr = 0.01
w_11 -= lr * d_w11
w_12 -= lr * d_w12
w_13 -= lr * d_w13
w_14 -= lr * d_w14
w_21 -= lr * d_w21
w_22 -= lr * d_w22
b_11 -= lr * db_11
b_12 -= lr * db_12
b_2 -= lr * d_b2

# ---- Yangilangan parametrlar bilan qayta tekshirish 
a1 = b_11 + w_11 * X[0, 0] + w_13 * X[0, 1]
a2 = b_12 + w_12 * X[0, 0] + w_14 * X[0, 1]
y_hat_0 = b_2 + a1 * w_21 + a2 * w_22
xatolik_yangi = (y_hat_0 - y[0]) ** 2
print("oldin:", xatolik, "  keyin:", xatolik_yangi)


# ============================================
# 2-QISM: BARCHA NAMUNALAR, KO'P EPOCH (NumPy)
# =============================================

# parametrlarni qaytadan boshlaymiz
np.random.seed(42)
w_11 = np.random.rand()
w_12 = np.random.rand()
w_13 = np.random.rand()
w_14 = np.random.rand()
w_21 = np.random.rand()
w_22 = np.random.rand()
b_11 = np.random.rand()
b_12 = np.random.rand()
b_2 = np.random.rand()

lr = 0.01
m = len(X)
loss_history = []
epochs = 300

for epoch in range(epochs):
    dL_dw21 = dL_dw22 = 0.0
    dL_dw11 = dL_dw12 = dL_dw13 = dL_dw14 = 0.0
    dL_db11 = dL_db12 = dL_db2 = 0.0
    loss = 0

    for i in range(m):
        x1 = X[i, 0]
        x2 = X[i, 1]

        # Yashirin qatlam
        a1 = w_11 * x1 + w_13 * x2 + b_11
        a2 = w_12 * x1 + w_14 * x2 + b_12

        # Chiquvchi qatlam
        y_pred = a1 * w_21 + a2 * w_22 + b_2

        # Xatolikni hisoblash
        loss += (y_pred - y[i]) ** 2

        # Orqaga tarqalish (Backpropagation)
        dL_dy = 2 * (y_pred - y[i])
        dL_dw21 += dL_dy * a1
        dL_dw22 += dL_dy * a2
        dL_db2 += dL_dy
        dL_da1 = dL_dy * w_21
        dL_da2 = dL_dy * w_22
        dL_dw11 += dL_da1 * x1
        dL_dw13 += dL_da1 * x2
        dL_db11 += dL_da1
        dL_dw12 += dL_da2 * x1
        dL_dw14 += dL_da2 * x2
        dL_db12 += dL_da2

    # o'rtacha gradient
    dL_dw21 /= m; dL_dw22 /= m
    dL_dw11 /= m; dL_dw13 /= m; dL_dw12 /= m; dL_dw14 /= m
    dL_db2 /= m; dL_db11 /= m; dL_db12 /= m

    # Parametrlarni yangilash
    w_21 -= lr * dL_dw21
    w_22 -= lr * dL_dw22
    b_2 -= lr * dL_db2
    w_11 -= lr * dL_dw11
    w_13 -= lr * dL_dw13
    b_11 -= lr * dL_db11
    w_12 -= lr * dL_dw12
    w_14 -= lr * dL_dw14
    b_12 -= lr * dL_db12

    loss /= m
    loss_history.append(loss)
    if (epoch + 1) % 30 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss:.4f}")

# ---- Grafiklar ----
y_pred_all = (w_11 * X[:, 0] + w_13 * X[:, 1] + b_11) * w_21 \
           + (w_12 * X[:, 0] + w_14 * X[:, 1] + b_12) * w_22 + b_2

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(loss_history)
axes[0].set_xlabel("Itaratsiyalar soni (Epochs)")
axes[0].set_ylabel("O'rtacha kvadrat xatolik (MSE Loss)")
axes[0].set_title("NumPy: xatolikning o'zgarishi")

axes[1].scatter(y, y_pred_all, color="green")
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], "r--")
axes[1].set_xlabel("haqiqiy y")
axes[1].set_ylabel("bashorat")
axes[1].set_title("NumPy: haqiqiy va bashorat")

plt.tight_layout()
plt.show()



# 3-QISM: NEYRON TARMOQNI PYTORCH BILAN QURISH


# PyTorch y ni (n, 1) shaklida kutadi
y_col = y.reshape(-1, 1)

X_train, X_val, y_train, y_val = train_test_split(X, y_col, test_size=0.2, random_state=42)
print(X_train.shape, X_val.shape, y_train.shape, y_val.shape)


# Model arxitekturasi
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.hidden = nn.Linear(2, 2)   # 2 input xususiyat, 2 yashirin neyron
        self.output = nn.Linear(2, 1)   # 2 yashirin neyron -> 1 chiquvchi neyron

    def forward(self, x):
        a = self.hidden(x)
        y_hat = self.output(a)
        return y_hat


torch.manual_seed(42)
model = SimpleNN()
print(model)

# Ma'lumotni tensorga aylantirish
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

# Loss va optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# O'qitish
epochs = 300
train_losses = []
val_losses = []

for epoch in range(epochs):
    model.train()
    y_pred = model(X_train_t)              # forward
    loss = criterion(y_pred, y_train_t)    # loss

    optimizer.zero_grad()                  # eski gradientlarni nolga
    loss.backward()                        # backpropagation
    optimizer.step()                       # w -= lr * gradient

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, y_val_t)

    train_losses.append(loss.item())
    val_losses.append(val_loss.item())

    if (epoch + 1) % 30 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | train loss: {loss.item():.4f} | val loss: {val_loss.item():.4f}")

# Grafik
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.title("PyTorch: xatolikning o'zgarishi")
plt.legend()
plt.show()

# O'rganilgan parametrlar
for name, param in model.named_parameters():
    print(name, param.data.numpy().round(3))

#---------- MURAKKAB DL MODEL

# MA'LUMOT


# Ikku xususiyatli malumatlar yaratish
X, y = make_regression(n_samples=20000, n_features=100, noise=15, random_state=42)

y = y.reshape(-1, 1)
# print(X[:5])
# kiruchi qiymatlarni standartlashtirish
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = (y - y.mean()) / y.std()

print(X.shape, y.shape)

from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_val.shape, y_train.shape, y_val.shape)

# Model arxitekturasi
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.hidden_1 = nn.Linear(100, 1000)  
        self.hidden_2 = nn.Linear(1000, 500)   
        self.hidden_3 = nn.Linear(500, 200)
        self.hidden_4 = nn.Linear(200, 100)    
        self.output = nn.Linear(100, 1)   

    def forward(self, x):
        a1 = self.hidden_1(x)
        a2 = self.hidden_2(a1)
        a3 = self.hidden_3(a2)
        a4 = self.hidden_4(a3)
        y_hat = self.output(a4)
        return y_hat
    
my_model=SimpleNN()
print(my_model)

# Ma'lumotni tensorga aylantirish
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

# Loss va optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(my_model.parameters(), lr=0.01)

# O'qitish
epochs = 300
train_losses = []
val_losses = []

for epoch in range(epochs):
    my_model.train()
    y_pred = my_model(X_train_t)              # forward
    loss = criterion(y_pred, y_train_t)    # loss

    optimizer.zero_grad()                  # eski gradientlarni nolga
    loss.backward()                        # backpropagation
    optimizer.step()                       # w -= lr * gradient

    my_model.eval()
    with torch.no_grad():
        val_pred = my_model(X_val_t)
        val_loss = criterion(val_pred, y_val_t)

    train_losses.append(loss.item())
    val_losses.append(val_loss.item())

    if (epoch + 1) % 30 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | train loss: {loss.item():.4f} | val loss: {val_loss.item():.4f}")

plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.title("PyTorch: xatolikning o'zgarishi")
plt.legend()
plt.show()

# Parametrs count
trainable_params = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
print(trainable_params)


from sklearn.metrics import r2_score
r2 = r2_score(y_val, val_pred)
print(r2)