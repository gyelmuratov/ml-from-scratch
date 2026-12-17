import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Dataset download
from sklearn.datasets import load_iris

# Grafiklar chiroyli ko'rinishi uchun
plt.style.use('seaborn-v0_8-darkgrid')


# Dataset yuklaymiz (Load the dataset)
iris = load_iris()
# X - xususiyatlar matritsasi (features matrix)
# y - maqsadli o'zgaruvchi / sinflar (target/labels)
X = iris.data       # shakli: shape: (150, 4)
y = iris.target     # shakli: shape: (150, )


# ===# =============================================================================
#                IRIS DATASETI: 150 ta gul, 4 ta xususiyat, 3 ta tur
# =============================================================================
#
#            |<---------- X: xususiyatlar, shape = (150, 4) ---------->|<- y: (150,) ->|
#
#    #   | sepal length | sepal width | petal length | petal width |  tur (target)
#        |   X[:, 0]    |   X[:, 1]   |   X[:, 2]    |   X[:, 3]   |       y
#  ------+--------------+-------------+--------------+-------------+-----------------
#     1  |     5.1      |     3.5     |     1.4      |     0.2     |  0  setosa
#     2  |     4.9      |     3.0     |     1.4      |     0.2     |  0  setosa
#     3  |     4.7      |     3.2     |     1.3      |     0.2     |  0  setosa
#    ... |     ...      |     ...     |     ...      |     ...     |  ...
#    50  |     5.0      |     3.3     |     1.4      |     0.2     |  0  setosa
#  - - - + - - - - - - -+- - - - - - -+- - - - - - - + - - - - - - + - - - - - - - -
#    51  |     7.0      |     3.2     |     4.7      |     1.4     |  1  versicolor
#    52  |     6.4      |     3.2     |     4.5      |     1.5     |  1  versicolor
#    53  |     6.9      |     3.1     |     4.9      |     1.5     |  1  versicolor
#    ... |     ...      |     ...     |     ...      |     ...     |  ...
#   100  |     5.7      |     2.8     |     4.1      |     1.3     |  1  versicolor
#  - - - + - - - - - - -+- - - - - - -+- - - - - - - + - - - - - - + - - - - - - - -
#   101  |     6.3      |     3.3     |     6.0      |     2.5     |  2  virginica
#   102  |     5.8      |     2.7     |     5.1      |     1.9     |  2  virginica
#   103  |     7.1      |     3.0     |     5.9      |     2.1     |  2  virginica
#    ... |     ...      |     ...     |     ...      |     ...     |  ...
#   150  |     5.9      |     3.0     |     5.1      |     1.8     |  2  virginica
#
# -----------------------------------------------------------------------------
#  sepal = kosachabarg (pastdagi yashil barg)
#  petal = gultojibarg (rangli barg)
#  Har bir turdan 50 tadan: 1-50 setosa (0), 51-100 versicolor (1), 101-150 virginica (2)
#
#  X[0]     -> 1-gulning 4 ta o'lchovi: [5.1, 3.5, 1.4, 0.2]
#  X[:, 2]  -> barcha 150 gulning petal length ustuni
#  y[0]     -> 1-gulning turi: 0 (setosa)
# =============================================================================


print("Xususiyatlar matritsasi X shakli: ", X.shape)
print("Sinflar vektori y shakli:", y.shape)
print()
print("Xususiyat nomlari (features names):")
for name in iris.feature_names:
    print(" -",name)
print()
print("Sinf nomlari (target names): ", list(iris.target_names))

print("Birinchi 5 ta gul (xususiyatlari):")
print(X[:5])
print()
print("Ularning sinflari (labels):", y[:5])

# 2 ta xususiyat bo'yicha sochilma grafik (scatter plot)
plt.figure(figsize=(9,6))

# Har bir sinfni alohida rang bilan chizamiz
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
for sinf in range(3):
    plt.scatter(
        X[y==sinf, 2],      # petal length (3-ustun, 2-index)
        X[y==sinf, 3],      # petal width   (4-ustun, 3-index)
        c=colors[sinf],
        label=iris.target_names[sinf],
        edgecolor='black',
        s=60
    )

plt.xlabel('Petal length (cm)')
plt.ylabel('Petal width (cm)')
plt.title('Iris dataseti -- sinflar taqsimoti')
plt.legend()
plt.show()

# Tasodifiy bo'lish bir xil bo'lishi uchun urug' (seed) o'rnatamiz
np.random.seed(42)
# Indekslarni aralashtirib yuboramiz (shuffle indices)
n_samples = X.shape[0]        # 150
indekslar = np.random.permutation(n_samples)

# 80%  / 20% bo'lish chegarasini hisoblaymiz
test_hajmi = int(0.2 * n_samples)  # 30 ta namuna test uchun
test_idx = indekslar[:test_hajmi]   # dastlabki 30 ta test
train_idx = indekslar[test_hajmi:]  # qolgan 120 ta train

# Malumotlarni ajratib olamiz
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print(f"O'qitish to'plami (train): {X_train.shape[0]} ta namuna")
print(f"Sinash to'plami (test): {X_test.shape[0]} ta namuna")

# K-NN MODELI
def euclidean_distance(p,q):
    """
    Ikki nuqta orasidagi Ekvlid masofani hisoblaydi.
    (Computers the Euclidean distance between two points)
    Parametrlar (Parametrs)
        p,q : numpy massivlari (bir xil o'lchamli)
    Qaytaradi (Returns)
     float masofa qiymati
    """
    # 1-Qadam: farqlarni hisoblaymiz va kvadratga ko'taramiz.
    farqlar_kvadrati = (p-q)**2

    # 2-Qadam: yigindini olamiz
    yigindi = np.sum(farqlar_kvadrati)

    # 3-Qadam: kvadrat ildiz olamiz
    masofa = np.sqrt(yigindi) 
    return masofa

# Lets test it:
nuqta_a = np.array([1,2,3,4])
nuqta_b = np.array([1,2,3,5])

print("A va B nuqtalar oraidagi masofa:", euclidean_distance(nuqta_a, nuqta_b))

#### KNN ALGORITIMNI NOLDAN YOZISH
# BITTA TEST NUQTASINI KLASIFIKATSIYA QILISH UCHUN
# 1. MASOFA: TEST NUQTASIDAN BARCHA TRAIN NUQTALARGACHA BO'LGAN MASOFANI HISOBLAYMIZ
# 2. SARALASH: MASOFALARNI O'SISH TARTIBIDA SARALAYMIZ
# 3. TANLASH: ENG YAQIN K TA QO'SHNINI TANLAYMIZ
# 4. OVOZ BERISH: BU K QO'SHNINING SINFLARI ICHIDAN ENG KO'P UCHRAGAN SINFNI TANLAYMIZ

# 4.1 BITTA NUQTA UCHUN BASHORAT FUNKSIYASI
def predict_one(x_test, X_train, y_train, k):
    """
    BITTA TEST NUQTASI UCHUN SINFNI BASHORAT QILADI
    (PREDICTS THE CLASS FOR A SINGLE TEST POINT)

    PARAMETRS:
        x_test: TEST NUQTASI (1 TA NAMUNA 4 TA XUSUSIYAT)
        X_train: O'QITISH NUQTALARI
        y_train: O'QITISH SINFLARI
        k      : QO'SHNILA SONI
    
    QAYATARADI (RETURNS):
        BASHORAT QILINGAN SINF (INT)
    """ 
# 1-QADAM: BARCHA TRAIN NUQTALARGACHA MASOFANI HISOBLAYMIZ
    masofalar = []
    for x_train in X_train:
        d = euclidean_distance(x_test, x_train)
        masofalar.append(d)
    masofalar = np.array(masofalar)

# 2-QADAM: MASOFALARNI SARALAB, ENG YAQIN K TA INDEKSNI OLAMIZ
# np.argsort MASOFALARNI O'SISH TARTIBIDA SARALAYDI VA INDEKSLAR QAYATARADI
    eng_yaqin_idx = np.argsort(masofalar)[:k]

# 3-QADAM: SHU K TA QO'SHNINING SINFLARINI OLAMIZ
    eng_yaqin_sinflar = y_train[eng_yaqin_idx]

# 4 QADAM KO'PCHILIK OVOZINI TOPAMIZ
# Counter SINFLARNI SANAYDI, most_common(1) ENG KO'PINI QAYATARDI
    eng_kop_sinf = Counter(eng_yaqin_sinflar).most_common(1)[0][0]
    return eng_kop_sinf

# BITTA TEST NUQTASINI SINAB KO'RAMIZ
namuna = X_test[0]
bashorat = predict_one(namuna, X_train, y_train, k=3)

print("Test nuqtasi:", namuna)
print("Bashorat qilingan sinf: ", bashorat, "->", iris.target_names[bashorat])
print("Haqiqiy sinf: ", y_test[0], "->", iris.target_names[y_test[0]])

############# ENDI BARCHA TEST NUQTALAR UCHUN BASHORAT #####################
class KNNClassifier:
    """
    NOLDAN YOZILGAN KNN KLASSIFIKATORI.
    (KNN classifier implemented from scratch)
    """
    def __init__(self, k=3):
        self.k = k      # QO'SHNILAR SONI

    def fit(self, X_train, y_train):
        """
        Modelni oqitadi, KNN danagsa lazy bolgani uchun
        shunchaki malumotlarni saqlab qoyadi
        """
        self.X_train = X_train
        self.y_train = y_train
        return self

    def predict(self, X_test):
        """
        Test toplamidagi barcha nuqtalar uchun bashorat qiladi
        (Predicts labels for all tests points)
        """
        bashoratlar = []
        for x in X_test:
            sinf = predict_one(x, self.X_train, self.y_train, self.k)
            bashoratlar.append(sinf)
        return np.array(bashoratlar)

    # MODELNI YARATMIZ
my_knn = KNNClassifier(k=3)
my_knn.fit(X_train, y_train)

# BARCHA TEST NUQTALARI UCHUN BASHORAT
my_predictions = my_knn.predict(X_test)

print("Bizning bashoratlar:", my_predictions)
print("Haqiqiy bashoratlar:", y_test)

########### MODELNI BAXOLASH ################
def accuracy(y_true, y_pred):
    """
    Aniqlik ko'rsatkichini hisoblaydi
    (Computes the accuracy score)
    """

    # TO'G'RI BASHORATLAR SONINI SANAYMIZ
    togri = np.sum(y_true == y_pred)

    # UMUMIY SONGA BO'LAMIZ
    return togri / len(y_true)

# BIZNING MODELIMIZ ANIQLIGI
my_accuracy = accuracy(y_test, my_predictions)
print(f"From scratch KNN aniqligi (accuracy): {my_accuracy:.4f} ({my_accuracy*100:.2f}%) ")


######## scikit-learn bilan taqqoslash (Comparison with scikit learn)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# MODEL YARATAMIZ XUDDI BIZDEK (k=3)
sklearn_knn = KNeighborsClassifier(n_neighbors=3)

# O'QITAMIZ
sklearn_knn.fit(X_train, y_train)

# BASHORAT QILAMIZ
sklearn_predictions = sklearn_knn.predict(X_test)

# ANIQLIKNI HISOBLAYMIZ
sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

print("scikit-learn bashoratlari: ", sklearn_predictions)
print(f"scikit-learn aniqligi: , {sklearn_accuracy:.4f} ({sklearn_accuracy*100:.2f}%)")