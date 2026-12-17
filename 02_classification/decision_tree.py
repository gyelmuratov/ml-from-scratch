import numpy as np
import pandas as pd


# Dataset tayyorlash 
data = {

    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast',
                'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast','Rain' ],

    'Temp':     ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool','Cool',
                'Mild', 'Cool', 'Mild','Mild','Mild', 'Hot','Mild'],

    'Humidity': ['High', 'High','High','High', 'Normal', 'Normal','Normal',
                 'High','Normal','Normal','Normal','High','Normal', 'High'],

    'Wind':     ['Weak', 'Strong', 'Weak','Weak','Weak','Strong','Strong',
                 'Weak','Weak','Weak','Strong','Strong','Weak','Strong'],
    'PlayTennis':['No', 'No', 'Yes', 'Yes','Yes','Yes','No','Yes'
                  'No','Yes','Yes','Yes','Yes','Yes','No']
}
df = pd.DataFrame(data, index=[f'D{i}' for i in range(1, 15)])
print(df)

print("Play Tennis natijalari taqsimoti: ")
print(df['PlayTennis'].value_counts())
print()
print(f"Jami: {len(df)} kun | Yes: {(df['PlayTennis']=='Yes').sum()} | No: {(df['PlayTennis']=='No').sum()}")


def entropy(labels):
    """
    Berilgan yorliqlar (labels) to'plami uchun entropiyani hisobalydi.

    Parametrs: 
        labels: ro'yxat yoki massiv, masalan ['Yes', 'No', 'Yes', ...]
    
    Qayataradi:
        float entropiya qiymati
    """
    labels = np.array(labels)
    n = len(labels)

    if n ==0:
        return 0.0

    # Har bir noyob sinf nechta marta takrorlanganligini sanaydi
    sinflar, sonlar = np.unique(labels, return_counts=True)

    entropiya = 0.0
    for son in sonlar:
        p = son / n         # sinfning nisbiy ulushini olamiz
        if p > 0:           # log(0) oldini olamiz
            entropiya -=p * np.log2(p)
    return entropiya

# Test uchun
print("Butun dataset entropiyasi")
butun_entropiya = entropy(df['PlayTennis'])
print(f" Entropy(S) = {butun_entropiya:.4f}")
print()

# Chegaraviy holatni tekshiramiz
print("Sof to'plam (hammasi Yes):", entropy(['Yes', 'Yes', 'Yes']))
print("Teng bolingan (50/50): ", entropy(['Yes', 'No', 'Yes', 'No']))


# Information gain hisoblaymiz
def information_gain(df, feature, target='PlayTennis'):
    """
    Berilgan xususiyat (feature) uchun axborot orttirmasini hisoblaydi.

    Parameters:
        df:      Pandas DataFrame
        feature: xususiyat nomi (masalan, 'Outlook')
        target:  maqsadli ustun nomi

    Returns:
        float: Information Gain qiymati
    """
    # 1-QADAM: Boshlang'ich umumiy entropiya
    umumiy_entropiya = entropy(df[target])

    # 2-QADAM: Xususiyatning har bir qiymati bo'yicha vaznli entropiya
    n = len(df)
    vaznli_entropiya = 0.0

    for qiymat in df[feature].unique():
        kichik_toplam = df[df[feature] == qiymat]
        vazn = len(kichik_toplam) / n
        e = entropy(kichik_toplam[target])
        vaznli_entropiya += vazn * e

    # 3-QADAM: Gain = umumiy − vaznli
    gain = umumiy_entropiya - vaznli_entropiya
    return gain


# 4-QADAM: Har bir xususiyat uchun Gain hisoblaymiz (funksiyadan TASHQARIDA)
xususiyatlar = ['Outlook', 'Temp', 'Humidity', 'Wind']

print("Har bir xususiyat uchun Information Gain:")
print("-" * 40)
for xs in xususiyatlar:
    g = information_gain(df, xs)
    print(f" {xs:12s} : Gain = {g:.4f}")


# scikit-learn bilan taqqoslash
# Muhim farqi: scikit learn ning DecisionTreeClassifier faqat sonli ma'lumotlar bilan ishlaydi. 
# Shuning uchun matnli (kategorik) qiymatlarni avval raqamlarga o'girishimiz kerak.(encoding)

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Har bir ustunni raqamga o'giramiz(encoding)
df_encoded = df.copy()
encoderlar = {}

for ustun in df.columns:
    le = LabelEncoder()
    df_encoded[ustun] = le.fit_transform(df[ustun])
    encoderlar[ustun] = le

# X - xususiyatlar, y - maqsad
X = df_encoded[['Outlook', 'Temp', 'Humidity', 'Wind']]
y = df_encoded['PlayTennis']

# MODELNI YARATAMIZ



# Random Forest
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
data

X = data.data
y = data.target
print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
