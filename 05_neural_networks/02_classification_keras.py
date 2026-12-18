import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs     # su'niy klaster ma'lumoti
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

np.random.seed(42)
print("NumPy versiyasi:", np.__version__)

# 300 ta namuna, 2 ta belgisi, 3 ta sinf (klaster)
X, y = make_blobs(
    n_samples=300, n_features=2, centers=3,
    cluster_std=2.4, random_state=42
)

print("X shakli:", X.shape)     # (300,2)
print("y shakli:", y.shape)     # (300)
print("Sinflar:", np.unique(y)) # [0,1,2]
print("\nHar bir sinf namunalar soni:")
for c in np.unique(y):
    print(f" Sinf {c}: {np.sum(y==c)} ta")

# Ma'lumotni vizual ko'rib chiqamiz
colors = ["#0E8C8C", "#E08A1E", "#6C4AB6"]
plt.figure(figsize=(8, 6))
for c in np.unique(y):
    plt.scatter(X[y == c, 0], X[y == c, 1],
                color=colors[c], label=f"Sinf {c}",
                alpha=0.7, edgecolors="white", s=55)
plt.xlabel("Belgi 1 (Feature 1)")
plt.ylabel("Belgi 2 (Feature 2)")
plt.title("Klassifikatsiya ma'lumoti: 3 ta sinf")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Train va test ga ajratamiz
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standartlash: Normallashtirib olish shunda model yaxshi natija beradi
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#   One-hot kodlash funksiyasi
def one_hot(y, n_classes):
    """Butun yorliqlarni one-hot vektorga aylantiradi"""
    encoded = np.zeros((y.shape[0], n_classes))
    encoded[np.arange(y.shape[0]), y] = 1
    return encoded

n_classes = 3
y_train_oh = one_hot(y_train, n_classes)
y_test_oh =one_hot(y_test, n_classes)

print("y_train (butun):", y_train[:5])
print("y-train (one-hot):\n", y_train_oh[:5])

#   ## 2.1. Aktivatsiya funksiyalari: ReLU va Softmax

#   **ReLU** (yashirin qatlam uchun):

#   $$\text{ReLU}(z) = \max(0, z)$$

#   **Softmax** (chiqish qatlami uchun) — har bir sinf ehtimolligini beradi:

#   $$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

#   Softmax'da sonli barqarorlik (numerical stability) uchun maksimal qiymatni ayiramiz.


def rule(z):
    """RELU aktivatsiya funksiyasi"""
    return np.maximum(0,z)

def relu_derivative(z):
    """RELU hosilasi (backprop uchun)"""
    return (z > 0).astype(float)

def softmax(z):
    """Softmax aktivatsiya (har bir qatorni ehtimollikga aylantiradi)"""
    # Barqarorlik uchun maksimalni ayiramiz (owerflow oldini olish uchun)
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# Tekshirib ko'ramiz
test_z = np.array([[2.0, 1.0, 0.1]])
print("Softmax kirishi:", test_z)
print("Softmax chiqishi:", softmax(test_z))
print("Yigindisi (1 bolishi kerak):", softmax(test_z).sum())

#   ## 2.2. Yo'qotish funksiyasi: Cross-Entropy (Krost-entropiya)

#   Ko'p sinfli klassifikatsiya uchun **Cross-Entropy** yo'qotishidan foydalanamiz:

#   $$\text{CE} = -\frac{1}{m} \sum_{i=1}^{m} \sum_{c} y_{i,c} \cdot \log(\hat{y}_{i,c})$$

#   Muhim qulaylik: **Softmax + Cross-Entropy** birgalikda ishlatilganda, gradient juda sodda bo'ladi:

#   $$\frac{\partial \text{CE}}{\partial z} = \hat{y} - y$$

