import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification

# Dataset tayyolash
X,y = make_classification(n_samples=500, n_features=20, n_classes=2, random_state=42)
# X, y = make_classification(n_samples=5, n_features=2, n_informative=2, n_redundant=0, random_state=42)

print("X shakli:", X.shape)
print("y shakli:", y.shape)
print("\nBirinchi 2 ta namuna:\n", X[:2])
print("\nBirinchi 5 ta label:\n", y[:5])

plt.scatter(X[:,0], X[:,1], c=y)
plt.title("Malumotlar tasviri faqat boshlang'ich ikki xususiyat bilan")
plt.show()

x0 = np.ones((len(y), 1))
print("x0 shakli:", x0.shape)
x0[:5]
print("x0:", x0)

X = np.hstack((x0, X))
print("O'zgargan X matritsamiz: ", X.shape)
y = y.reshape(len(y), 1)
print("O'zgargan y matritsamiz", y.shape)

###### ENDI TRAIN VA TESTGA BO'LAMIZ

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

print("X_train shakli: ", X_train.shape)
print("X_test shakli: ", X_test.shape)
print("y_train shakli: ", y_train.shape)
print("y_test shakli: ", y_test.shape)

# Sigmoid function 
def sigmoid(z):
    return 1/(1 + np.exp(-z))

a = sigmoid(0)
print(a)

lr = 0.1
iterations = 1000
Loss = []

m, n = X_train.shape

theta = np.zeros((n, 1))

print(X_train.shape, y_train.shape, theta.shape)

for iter in range(iterations):
    # Feedforward
    Z = np.dot(X_train, theta)
    # Z = X_train @ theta
    h_x = sigmoid(Z)
    error = h_x - y_train
    ## Loss function
    loss = -np.sum((y_train * np.log(h_x) + ((1-y_train) * np.log(1-h_x))))/m
    Loss.append(loss)

    # Gradient descent modelni o'qitish
    # orqaga tarqalish
    theta = theta - (lr * np.dot(X_train.T, error))/m
    if iter%100==0:
        print(f"{iter} iteration: Loss qiymati-> {loss}")

print("==="*10)
print(f"Bizning oxirgi yangilangan parameterimiz vektori: \n {theta}")

plt.plot(Loss)
plt.xlabel("Iterationlar soni")
plt.ylabel("Model xatoligi")
plt.show()

########### BASHORAT QILISH
def prediction(x_test, theta):
    Z = np.dot(x_test, theta)
    h_x = sigmoid(Z)                
    if h_x[0][0] >= 0.5:
        pred = 1
    else:
        pred = 0
    return pred
my_pred = []
for indx in range(len(y_test)):
    label = y_test[indx]
    test_sample = X_test[indx].reshape(1, -1)
    pred = prediction(test_sample, theta)
    my_pred.append(pred)

    print(f"Mening modelim bashorati -> {pred} -----> Asl sinf {label}")

####### Model accuracy
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Compute metrics
pred = np.array(my_pred)
precision = precision_score(y_test, pred, average="macro")
recall = recall_score(y_test, pred,average="macro")
f1 = f1_score(y_test, pred, average="macro")
cm = confusion_matrix(y_test, pred)

print("Precision:", precision)
print("Recall:", recall)
print("F1 score:", f1)
print("Confusion matrix:\n", cm)

print("\nClassification Report:")
print(classification_report(y_test, pred))


################# KO'P SINFLAR UCHUN (MULTICLASS CLASSIFICATION)
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

# Generate a multiclass dataset (3 classes)
X,y = make_classification(
    n_samples=500,
    n_features=2,       # easy to visiualize
    n_informative=2,    # number of informative features
    n_redundant=0,      # no redundant features
    n_classes=3,        # mutliclass here
    n_clusters_per_class=1,
    random_state=42

)

# Plot
plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=y, cmap="viridis", edgecolors="k", s=60)
plt.title("Multiclass dataset generated with make_classification")
plt.xlabel("Xususiyat1")
plt.ylabel("Xususiyat2")
plt.show()

X = np.hstack([np.ones((X.shape[0], 1)), X])    # Adding a columns of ls
print("X yangi shakli: ", X.shape)
print("y yangi shakli: ", y.shape)

# Dateset ni training va test setga bo'lib olamiz
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

print("X_train: ", X_train.shape)
print("X_test: ", X_test.shape)
print("y_train: ", y_train.shape)
print("y_test: ", y_test.shape)

# Sigmoid funksiya
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Xatolik funksiyasi
def loss_function(h,y):
    return -np.mean(y * np.log(h) + (1-y) * np.log(1-h))

# 
def train_one_vs_all(X,y, num_labels, alpha, iterations):
    m,n = X.shape
    theta = np.zeros((num_labels, n))
    all_losses = []

    for c in range(num_labels):
        theta_c = np.zeros((n, 1))
        y_c = np.where(y==c, 1, 0).reshape(-1, 1)
        losses = []

        for i in range(iterations):
            z = np.dot(X, theta_c)
            h = sigmoid(z)
            error = h - y_c
            loss = loss_function(h, y_c)
            losses.append(loss)

            # Gradient descent
            theta_c = theta_c - alpha * (np.dot(X.T, error))/m
            
            if i%100 == 0:
                print(f"{i} iteration , Loss: {loss} ")
            
        theta[c, :] = theta_c.T
        all_losses.append(losses)

    return theta, all_losses

# Making predictions
def predict_one_vs_all(X, theta):
    z = np.dot(X, theta.T)
    h = sigmoid(z)
    return np.argmax(h, axis=1)

# Training logistic regression models for each class
num_labels = 3
alpha = 0.1
iterations = 1000
theta, all_losses = train_one_vs_all(X_train, y_train, num_labels, alpha, iterations)


# Testing the model on new input 

pred = predict_one_vs_all(X_test, theta)    
correct_output = 0
for i in range(len(y_test)):
    if pred[i] == y_test[i]:
        correct_output +=1
    print(f"Prediction: {pred[i]} ---> Terget: {y_test[i]}")

print("==="*10)
print(f"Corect predictions {correct_output} out of {len(y_test)}")

# Plotting
for i in range(num_labels):
    plt.plot(range(iterations), all_losses[i], label=f'Class {i}')

plt.title("Loss vs Iterations for each class")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()
