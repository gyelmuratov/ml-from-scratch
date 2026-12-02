import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV)
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

np.random.seed(42)
pd.set_option('display.max_columns', 30)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.figsize': (12, 5), 'axes.titlesize': 13})

# NATIJALARNI SAQLASH UCHUN LUG'AT
natijalar = {}
print("Barcha kutubxonalar o'rnatildi.")

BASE = Path(__file__).parent


def bosqich_natijasi(nom, scores_yangi, scores_oldingi=None):
    """Bosqich natijasini va oldingi bosqichga nisbatan o'zgarishni chiqaradi."""
    print('=' * 55)
    print(f"{nom} NATIJASI")
    matn = f"   CV aniqlik: {scores_yangi.mean()*100:.2f}% ± {scores_yangi.std()*100:.2f}"
    if scores_oldingi is not None:
        farq = (scores_yangi.mean() - scores_oldingi.mean()) * 100
        matn += f"  ({farq:+.2f}% o'zgarish)"
    print(matn)
    print('=' * 55)


# ═══════════════════════════════════════════════════════════════
# MA'LUMOTNI YUKLASH
# ═══════════════════════════════════════════════════════════════
csv_path = BASE / "titanic_seaborn.csv"
if not csv_path.exists():                           # faqat birinchi marta internetdan yuklaydi
    sns.load_dataset("titanic").to_csv(csv_path, index=False)

titanic = pd.read_csv(csv_path)
df = titanic
print(titanic.shape)      # (891, 15)
print(titanic.columns)
print(titanic.head())

# Ustunlar ma'nosi
ustun_tavsiflari = {
    'survived':     "TARGET - Omon qoldi (1) yoki yo'q (0)",
    'pclass':       "Bilet sinfi (1=Birinchi, 2=Ikkinchi, 3=Uchinchi)",
    'sex':          "Jinsi (male/female)",
    'age':          "Yosh",
    'sibsp':        "Aka-uka / opa-singil va turmush o'rtoq soni",
    'parch':        "Ota-ona / bola soni",
    'fare':         "Chipta narxi",
    'embarked':     "Qayerdan chiqdi (C=Cherbourg, Q=Queenstown, S=Southampton)",
    'class':        "Bilet sinfi (matn)",
    'who':          "Kim (man/woman/child)",
    'adult_male':   "Katta yoshli erkakmi",
    'deck':         "Kema qavati",
    'embark_town':  "Qayerdan chiqdi",
    'alive':        "Tirikmi? (yes/no)",
    'alone':        "Yakka o'zimi?",
}
for ustun, tavsif in ustun_tavsiflari.items():
    print(f"   {ustun:<12} → {tavsif}")


# ═══════════════════════════════════════════════════════════════
# EDA — MA'LUMOTNI O'RGANISH
# ═══════════════════════════════════════════════════════════════
# Bo'sh qiymatlar tahlili
null_df = pd.DataFrame({
    'Son':  titanic.isnull().sum(),
    'Foiz': (titanic.isnull().mean() * 100).round(1)
}).query('Son > 0').sort_values('Foiz', ascending=False)

print("BO'SH QIYMATLAR")
print(null_df.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bo'sh qiymatlar
colors = ['#E74C3C' if v > 30 else '#F39C12' if v > 10 else '#3498DB'
          for v in null_df['Foiz']]
axes[0].barh(null_df.index, null_df['Foiz'], color=colors, alpha=0.85)
axes[0].set_xlabel("Bo'sh qiymatlar (%)")
axes[0].set_title("Bo'sh qiymatlar foizi", fontweight='bold')
for i, (idx, row) in enumerate(null_df.iterrows()):
    axes[0].text(row['Foiz'] + 0.3, i, f"{row['Foiz']}%", va='center', fontsize=10)
axes[0].axvline(20, color='red', linestyle='--', alpha=0.5, label='20% chegara')
axes[0].legend()

# Survived taqsimoti (sort_index: avval 0, keyin 1 — label'lar bilan mos bo'lishi uchun)
survived_counts = titanic['survived'].value_counts().sort_index()
axes[1].pie(survived_counts.values,
            labels=["Halok bo'ldi (0)", "Omon qoldi (1)"],
            autopct='%1.1f%%', colors=['#E74C3C', '#27AE60'],
            startangle=90, explode=[0, 0.05])
axes[1].set_title("Target: Omon qolish taqsimoti", fontweight='bold')

plt.tight_layout()
plt.show()

print(f" 'deck' ustuni {null_df.loc['deck', 'Foiz']}% bo'sh — uni olib tashlaymiz")
print(f" 'age' ustuni {null_df.loc['age', 'Foiz']}% bo'sh — to'ldirishimiz kerak")

# Chuqur EDA — omon qolish xususiyatlari
print(titanic.groupby('sex')['survived'].value_counts())

# Har bir jins uchun o'rtacha omon qolish ulushi (0–1 oralig'ida)
survived_sex = titanic.groupby('sex')['survived'].mean()

# Ulush 50% dan past bo'lsa qizil, baland bo'lsa yashil
colors_sex = ['#E74C3C' if v < 0.5 else '#27AE60' for v in survived_sex.values]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(survived_sex.index, survived_sex.values * 100,
              color=colors_sex, alpha=0.85, edgecolor='white', width=0.5)
ax.set_title("Jins bo'yicha omon qolish %")
ax.set_ylabel("Omon qolish (%)")
ax.set_ylim(0, 100)
for bar, val in zip(bars, survived_sex.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val*100:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.show()

# Yosh taqsimoti: omon qolganlar va halok bo'lganlar
fig, ax = plt.subplots(figsize=(8, 5))
titanic[titanic['survived'] == 1]['age'].dropna().hist(
    ax=ax, bins=30, alpha=0.7, color='#27AE60', label="Omon qoldi")
titanic[titanic['survived'] == 0]['age'].dropna().hist(
    ax=ax, bins=30, alpha=0.7, color='#E74C3C', label="Halok bo'ldi")
ax.set_title("Yosh taqsimoti")
ax.set_xlabel("Yosh")
ax.set_ylabel("Yo'lovchilar soni")
ax.legend()
plt.tight_layout()
plt.show()

# Raqamli ustunlarning 'survived' bilan korrelyatsiyasi
fig, ax = plt.subplots(figsize=(7, 5))
raqamli = titanic.select_dtypes(include='number').drop(columns=['survived'], errors='ignore')
corr = raqamli.corrwith(titanic['survived']).sort_values()
colors_corr = ['#E74C3C' if v < 0 else '#27AE60' for v in corr.values]
ax.barh(corr.index, corr.values, color=colors_corr, alpha=0.8)
ax.set_title("Xususiyatlarning omon qolish bilan korrelyatsiyasi")
ax.axvline(0, color='black', linewidth=0.8)       # 0 chizig'i — musbat/manfiy chegarasi
ax.set_xlabel("Pearson r")
plt.tight_layout()
plt.show()

# Qayerdan chiqqani bo'yicha: C = Cherbourg, Q = Queenstown, S = Southampton
embarked_survived = titanic.groupby('embarked')['survived'].mean()

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(embarked_survived.index, embarked_survived.values * 100,
              color=['#3498DB', '#9B59B6', '#F39C12'], alpha=0.85, width=0.5)
ax.set_title("Qayerdan chiqqani bo'yicha omon qolish")
ax.set_ylabel("Omon qolish (%)")
ax.set_xticks(range(3), ['C=Cherbourg', 'Q=Queenstown', 'S=Southampton'])
for bar, val in zip(bars, embarked_survived.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val*100:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.show()


# ═══════════════════════════════════════════════════════════════
# BOSQICH 0: XOM MODEL (BASELINE)
# ═══════════════════════════════════════════════════════════════
# Faqat raqamli ustunlar, oddiy mediana imputation, feature engineering yo'q
ustunlar_0 = ['pclass', 'age', 'sibsp', 'parch', 'fare']
target = 'survived'
df0 = titanic[ustunlar_0 + [target]].copy()

# Oddiy median imputation
# Eslatma: df0[col].fillna(..., inplace=True) pandas 3 da ishlamaydi — natijani qayta yozamiz
for col in ustunlar_0:
    df0[col] = df0[col].fillna(df0[col].median())

X0 = df0[ustunlar_0]
y0 = df0[target]

# 5-fold cross-validation (StratifiedKFold — har fold'da 0/1 nisbati bir xil)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model0 = RandomForestClassifier(n_estimators=100, random_state=42)
scores0 = cross_val_score(model0, X0, y0, cv=cv, scoring='accuracy')
natijalar['0. Xom model (baseline)'] = scores0.mean()

print('=' * 55)
print("BOSQICH 0: XOM MODEL (Baseline)")
print(f"   Ishlatilgan ustunlar: {ustunlar_0}")
print(f"   Qatorlar soni:        {len(df0)}")
print(f"   Bo'sh qiymatlar:      {df0.isnull().sum().sum()}")
bosqich_natijasi("BOSQICH 0", scores0)
print("Bu bizning BOSHLANG'ICH aniqligimiz. Har keyingi bosqichda qancha oshishini ko'ramiz.")


# ═══════════════════════════════════════════════════════════════
# BOSQICH 1: BO'SH QIYMATLARNI TO'G'RI TO'LDIRISH
# ═══════════════════════════════════════════════════════════════
# age (~20% bo'sh)       → KNN Imputer (o'xshash yo'lovchilarga qarab)
# embarked (2 ta bo'sh)  → moda (eng ko'p uchraydigan)
# deck (77% bo'sh)       → o'chiramiz
# fare                   → mediana (seaborn datasetida bo'sh yo'q, lekin ehtiyot uchun)
df1 = titanic.copy()
print("Boshlang'ich bo'sh qiymatlar:")
null_info = df1.isnull().sum()
print(null_info[null_info > 0])

# 1. deck — 77% bo'sh, o'chiramiz
df1 = df1.drop(columns='deck')
print(" 'deck' o'chirildi (77% bo'sh edi)")

# 2. embarked — 2 ta bo'sh → moda
modal_embarked = df1['embarked'].mode()[0]
df1['embarked'] = df1['embarked'].fillna(modal_embarked)
df1['embark_town'] = df1['embark_town'].fillna(df1['embark_town'].mode()[0])
print(f" 'embarked' moda '{modal_embarked}' bilan to'ldirildi")

# 3. fare → mediana
df1['fare'] = df1['fare'].fillna(df1['fare'].median())
print(" 'fare' mediana bilan to'ldirildi")

# 4. age → KNN Imputer
# KNN: yoshi noma'lum yo'lovchiga pclass, fare, sibsp, parch bo'yicha eng o'xshash
# 5 ta yo'lovchini topib, ularning o'rtacha yoshini qo'yadi
raqamli_ustunlar_knn = ['age', 'pclass', 'fare', 'sibsp', 'parch']
knn_imp = KNNImputer(n_neighbors=5)
df1[raqamli_ustunlar_knn] = knn_imp.fit_transform(df1[raqamli_ustunlar_knn])
print(" 'age' → KNN Imputer (k=5) bilan to'ldirildi")

null_qoldi = df1.isnull().sum()
print(f"Tozalangandan keyin bo'sh qiymatlar: {null_qoldi.sum()}")   # 0 bo'lishi kerak

# Bosqich 1 modeli — hali faqat raqamli ustunlar (encoding yo'q)
ustunlar_1 = ['pclass', 'age', 'sibsp', 'parch', 'fare']
X1 = df1[ustunlar_1]
y1 = df1['survived']

model1 = RandomForestClassifier(n_estimators=100, random_state=42)
scores1 = cross_val_score(model1, X1, y1, cv=cv, scoring='accuracy')
natijalar["1. Bo'sh qiymatlar (KNN)"] = scores1.mean()
bosqich_natijasi("BOSQICH 1", scores1, scores0)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 2: ENCODING (MATNNI RAQAMGA AYLANTIRISH)
# ═══════════════════════════════════════════════════════════════
# sex (2 ta qiymat)        → Label Encoding (0/1)
# embarked (3 kategoriya)  → One-Hot Encoding
# who, class, alive, embark_town → o'chiramiz (takroriy ma'lumot)
df2 = df1.copy()
dublikat_ustunlar = ['class', 'alive', 'who', 'embark_town']
df2 = df2.drop(columns=dublikat_ustunlar)
print(f" Dublikat ustunlar o'chirildi: {dublikat_ustunlar}")

# Label Encoding: 'sex'
le = LabelEncoder()
df2['sex_encoded'] = le.fit_transform(df2['sex'])
print(" Label Encoding 'sex':")
for orig, enc in zip(le.classes_, le.transform(le.classes_)):
    print(f"   '{orig}' → {enc}")

# One-Hot Encoding: 'embarked'
# drop_first=True → bitta kategoriya (C) tushirib qoldiriladi (multicollinearity oldini olish)
embarked_one = pd.get_dummies(df2['embarked'], prefix='emb', drop_first=True, dtype=int)
df2 = pd.concat([df2, embarked_one], axis=1)
print(f" One-Hot Encoding 'embarked' → yangi ustunlar: {list(embarked_one.columns)}")

# Asl kategorik ustunlarni o'chirish
df2 = df2.drop(columns=['sex', 'embarked'])
print(f" Yakuniy shape: {df2.shape}")
print(f" Ustunlar: {list(df2.columns)}")

# Bosqich 2 modeli
feature_cols_2 = [c for c in df2.columns if c not in ['survived', 'adult_male', 'alone']]
X2 = df2[feature_cols_2].select_dtypes(include='number')
y2 = df2['survived']

model2 = RandomForestClassifier(n_estimators=100, random_state=42)
scores2 = cross_val_score(model2, X2, y2, cv=cv, scoring='accuracy')
natijalar['2. Encoding (OHE + Label)'] = scores2.mean()
bosqich_natijasi("BOSQICH 2", scores2, scores1)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 3: NORMALLASHTIRISH
# ═══════════════════════════════════════════════════════════════
# Eslatma: bu yerda scaler butun ma'lumotga fit qilinyapti (o'rganish uchun).
# To'g'ri usul — scaler'ni Pipeline ichiga qo'yish (Bosqich 7 da shunday qilamiz).
df3 = df2.copy()
raqamli_3 = ['age', 'fare', 'sibsp', 'parch', 'pclass']

print(" NORMALLASHTIRISHDAN OLDIN statistika:")
print(df3[raqamli_3].describe().round(2))

# Fare: RobustScaler (outlier ko'p bo'lganda — mediana va IQR dan foydalanadi)
robust = RobustScaler()
df3['fare_scaled'] = robust.fit_transform(df3[['fare']]).ravel()
df3 = df3.drop(columns=['fare'])

# Qolgan raqamlilar: StandardScaler (o'rtacha = 0, std = 1)
standard = StandardScaler()
qolgan_raqamli = ['age', 'sibsp', 'parch', 'pclass']
df3[qolgan_raqamli] = standard.fit_transform(df3[qolgan_raqamli])

print(" NORMALLASHTIRISHDAN KEYIN statistika:")
yangi_raqamli = qolgan_raqamli + ['fare_scaled']
print(df3[yangi_raqamli].describe().round(3))

# Fare outlierlarini ko'rsatamiz
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
orig_fare = titanic['fare'].dropna()

axes[0].hist(orig_fare, bins=50, color='#E74C3C', alpha=0.75, edgecolor='white')
axes[0].set_title("Asl 'fare' — outlierlar ko'p!", fontweight='bold')
axes[0].set_xlabel("Chipta narxi ($)")
axes[0].axvline(orig_fare.mean(), color='blue', lw=2, label=f'Mean={orig_fare.mean():.1f}')
axes[0].axvline(orig_fare.median(), color='green', lw=2, label=f'Median={orig_fare.median():.1f}')
axes[0].legend()

axes[1].hist(df3['fare_scaled'], bins=50, color='#27AE60', alpha=0.75, edgecolor='white')
axes[1].set_title("RobustScaler bilan normallashtirilgan", fontweight='bold')
axes[1].set_xlabel("Normallashtirilgan narx")
axes[1].axvline(df3['fare_scaled'].mean(), color='blue', lw=2,
                label=f"Mean={df3['fare_scaled'].mean():.2f}")
axes[1].axvline(df3['fare_scaled'].median(), color='green', lw=2,
                label=f"Median={df3['fare_scaled'].median():.2f}")
axes[1].legend()
plt.tight_layout()
plt.show()

# Bosqich 3 modeli (adult_male/alone Bosqich 2 dagidek chiqarib tashlanadi)
X3 = df3.drop(columns=['survived', 'adult_male', 'alone'], errors='ignore').select_dtypes(include='number')
y3 = df3['survived']

model3 = RandomForestClassifier(n_estimators=100, random_state=42)
scores3 = cross_val_score(model3, X3, y3, cv=cv, scoring='accuracy')
natijalar['3. Normallashtirish'] = scores3.mean()
bosqich_natijasi("BOSQICH 3", scores3, scores2)
print("Eslatma: RandomForest daraxtga asoslangan, normallashtirish unga deyarli ta'sir qilmaydi.")


# ═══════════════════════════════════════════════════════════════
# BOSQICH 4: OUTLIERLARNI ANIQLASH VA BARTARAF ETISH
# ═══════════════════════════════════════════════════════════════
df4 = df3.copy()
fare_asl = titanic['fare'].dropna()        # asl (scale qilinmagan) narxlar

print("📊 'fare' outlier tahlili (IQR usuli):")
Q1 = fare_asl.quantile(0.25)
Q3 = fare_asl.quantile(0.75)
IQR = Q3 - Q1
quyi = Q1 - 1.5 * IQR
yuqori = Q3 + 1.5 * IQR

print(f"   Q1 = {Q1:.2f}")
print(f"   Q3 = {Q3:.2f}")
print(f"   IQR = {IQR:.2f}")
print(f"   Quyi chegara   = {quyi:.2f}")
print(f"   Yuqori chegara = {yuqori:.2f}")
print(f"   Outlierlar soni: {((fare_asl < quyi) | (fare_asl > yuqori)).sum()}")

# fare_scaled uchun clip — outlierlarni o'chirmaymiz, chegaraga tenglashtiramiz
fare_scaled_arr = df4['fare_scaled']
q1_s = fare_scaled_arr.quantile(0.25)
q3_s = fare_scaled_arr.quantile(0.75)
iqr_s = q3_s - q1_s
df4['fare_scaled'] = fare_scaled_arr.clip(lower=q1_s - 1.5 * iqr_s,
                                          upper=q3_s + 1.5 * iqr_s)
print(f"   fare_scaled max: {fare_scaled_arr.max():.2f} → {df4['fare_scaled'].max():.2f}")

# Bosqich 4 modeli
X4 = df4.drop(columns=['survived', 'adult_male', 'alone'], errors='ignore').select_dtypes(include='number')
y4 = df4['survived']

model4 = RandomForestClassifier(n_estimators=100, random_state=42)
scores4 = cross_val_score(model4, X4, y4, cv=cv, scoring='accuracy')
natijalar['4. Outlier (clip)'] = scores4.mean()
bosqich_natijasi("BOSQICH 4", scores4, scores3)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 5: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════
# Asl df1 dan boshlaymiz (scale qilinmagan qiymatlar kerak)
df5 = df1.copy()

# Dublikat ustunlarni o'chirish
df5 = df5.drop(columns=['class', 'alive', 'who', 'embark_town', 'deck'], errors='ignore')

# 1. Oila hajmi (+1 = yo'lovchining o'zi)
df5['family_size'] = df5['sibsp'] + df5['parch'] + 1

# 2. Yolg'izmi?
df5['is_alone'] = (df5['family_size'] == 1).astype(int)

# 3. Oila kategoriyasi
def oila_kategoriya(n):
    if n == 1:
        return "yolg'iz"
    elif n <= 3:
        return "kichik"
    elif n <= 5:
        return "o'rta"
    else:
        return "katta"

df5['family_cat'] = df5['family_size'].apply(oila_kategoriya)

# 4. Unvon
# Eslatma: seaborn datasetida 'name' ustuni yo'q, shuning uchun unvon jins va yoshdan
# taxmin qilinadi. Kaggle train.csv da ismdan haqiqiy unvon ajratiladi:
#   df['Title'] = df['Name'].str.extract(r',\s*([^.]+)\.')
def title_from_row(row):
    if row['sex'] == 'male':
        return 'Master' if row['age'] < 13 else 'Mr'     # o'g'il bolalar → Master
    if row['age'] < 18:
        return 'Miss'
    return 'Mrs'

df5['title'] = df5.apply(title_from_row, axis=1)

print("👑 Unvonlar taqsimoti:")
title_counts = df5['title'].value_counts()
title_survived = df5.groupby('title')['survived'].mean()
for t in title_counts.index:
    print(f"   {t:<10}: {title_counts[t]:>4} ta | omon qolish: {title_survived[t]*100:.1f}%")

# 5. Har kishiga chipta narxi (bitta chipta butun oila uchun olingan)
df5['fare_per_person'] = df5['fare'] / df5['family_size']

# 6. Yosh guruhi
df5['age_group'] = pd.cut(df5['age'],
                          bins=[0, 12, 18, 35, 60, 100],
                          labels=['bola', "o'smir", 'yosh', 'katta', 'keksa']).astype(str)

# 7. Kombinatsion xususiyatlar
df5['age_x_class'] = df5['age'] * df5['pclass']
df5['fare_x_class'] = df5['fare'] * df5['pclass']

yangi = ['family_size', 'is_alone', 'family_cat', 'title',
         'fare_per_person', 'age_group', 'age_x_class', 'fare_x_class']
print(" Yangi xususiyatlar:")
for ustun in yangi:
    print(f"   + {ustun}")
print(f" DataFrame shape: {df5.shape}")

# Yangi xususiyatlar vizualizatsiyasi
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Oila hajmi bo'yicha
fam_survived = df5.groupby('family_size')['survived'].mean()
axes[0].bar(fam_survived.index, fam_survived.values * 100,
            color=['#27AE60' if v > 0.5 else '#E74C3C' for v in fam_survived.values],
            alpha=0.85)
axes[0].set_title("Oila hajmi → Omon qolish %")
axes[0].set_xlabel("family_size")
axes[0].set_ylabel("Omon qolish (%)")
axes[0].axhline(50, color='gray', linestyle='--', alpha=0.5)

# 2. Unvon bo'yicha
title_surv = df5.groupby('title')['survived'].mean().sort_values(ascending=False)
axes[1].bar(title_surv.index, title_surv.values * 100,
            color=['#27AE60' if v > 0.5 else '#E74C3C' for v in title_surv.values],
            alpha=0.85)
axes[1].set_title("Unvon (Title) → Omon qolish %")
axes[1].set_xlabel("Unvon")
axes[1].set_ylabel("Omon qolish (%)")
axes[1].axhline(50, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# Bosqich 5 uchun encoding — model faqat raqamlar bilan ishlaydi
df5['sex'] = (df5['sex'] == 'male').astype(int)                       # male=1, female=0
df5 = df5.drop(columns=['adult_male', 'alone'])                       # alone = is_alone, adult_male = sex+age
df5 = pd.get_dummies(df5, columns=['embarked', 'family_cat', 'title', 'age_group'],
                     drop_first=True, dtype=int)

X5 = df5.drop(columns=['survived'])
y5 = df5['survived']
print(f" Encoding'dan keyin X5 shape: {X5.shape}")

model5 = RandomForestClassifier(n_estimators=100, random_state=42)
scores5 = cross_val_score(model5, X5, y5, cv=cv, scoring='accuracy')
natijalar['5. Feature Engineering'] = scores5.mean()
bosqich_natijasi("BOSQICH 5", scores5, scores4)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 6: FEATURE SELECTION
# ═══════════════════════════════════════════════════════════════
# Random Forest muhimligi
rf_selector = RandomForestClassifier(n_estimators=200, random_state=42)
rf_selector.fit(X5, y5)

muhimlik = pd.Series(rf_selector.feature_importances_, index=X5.columns)
muhimlik = muhimlik.sort_values(ascending=False)

print("🏆 Eng muhim xususiyatlar:")
for i, (feat, imp) in enumerate(muhimlik.head(15).items()):
    bar = '█' * int(imp * 300)
    print(f"   {i+1:2d}. {feat:<25}: {imp:.4f} {bar}")

fig, ax = plt.subplots(figsize=(9, 6))
muhimlik.head(15).sort_values().plot(kind='barh', ax=ax, color='#3498DB', alpha=0.85)
ax.set_title("Top 15 muhim xususiyat (RandomForest)")
ax.set_xlabel("Muhimlik")
plt.tight_layout()
plt.show()

# Nechta xususiyat optimal? Top-k ni sinab ko'ramiz
print("Top-k xususiyat bilan aniqlik:")
k_natija = {}
for k in [5, 8, 10, 12, 15, len(muhimlik)]:
    top_k = muhimlik.head(k).index
    s = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42),
                        X5[top_k], y5, cv=cv, scoring='accuracy')
    k_natija[k] = s.mean()
    print(f"   k = {k:>2}: {s.mean()*100:.2f}%")

eng_yaxshi_k = max(k_natija, key=k_natija.get)
tanlangan = list(muhimlik.head(eng_yaxshi_k).index)
print(f" Eng yaxshi k = {eng_yaxshi_k}")

X6 = X5[tanlangan]
y6 = y5
scores6 = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42),
                          X6, y6, cv=cv, scoring='accuracy')
natijalar['6. Feature Selection'] = scores6.mean()
bosqich_natijasi("BOSQICH 6", scores6, scores5)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 7: MODELLARNI SOLISHTIRISH VA SOZLASH
# ═══════════════════════════════════════════════════════════════
# Scaler Pipeline ichida → har fold'da faqat train qismiga fit qilinadi (data leakage yo'q)
modellar = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000)),
    ]),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
}

print("Modellar solishtirmasi (5-fold CV):")
model_natija = {}
for nom, m in modellar.items():
    s = cross_val_score(m, X6, y6, cv=cv, scoring='accuracy')
    model_natija[nom] = s
    print(f"   {nom:<20}: {s.mean()*100:.2f}% ± {s.std()*100:.2f}")

# Gradient Boosting'ni GridSearch bilan sozlaymiz
param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [2, 3, 4],
}
grid = GridSearchCV(GradientBoostingClassifier(random_state=42),
                    param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
grid.fit(X6, y6)
print(f" GridSearch eng yaxshi parametrlar: {grid.best_params_}")
print(f" GridSearch CV aniqlik: {grid.best_score_*100:.2f}%")

natijalar['7. Sozlangan Gradient Boosting'] = grid.best_score_
# Eng yaxshi parametrlarning har bir fold'dagi natijasi
scores7 = np.array([grid.cv_results_[f'split{i}_test_score'][grid.best_index_]
                    for i in range(cv.get_n_splits())])
bosqich_natijasi("BOSQICH 7", scores7, scores6)


# ═══════════════════════════════════════════════════════════════
# BOSQICH 8: YAKUNIY TEST (hold-out)
# ═══════════════════════════════════════════════════════════════
# Model ko'rmagan 20% ma'lumotda yakuniy tekshiruv
X_train, X_test, y_train, y_test = train_test_split(
    X6, y6, test_size=0.2, stratify=y6, random_state=42)

final_model = GradientBoostingClassifier(random_state=42, **grid.best_params_)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

test_acc = accuracy_score(y_test, y_pred)
print('=' * 55)
print("YAKUNIY TEST NATIJASI")
print(f"   Test aniqlik: {test_acc*100:.2f}%")
print('=' * 55)
print(classification_report(y_test, y_pred, target_names=["Halok bo'ldi", "Omon qoldi"]))

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Halok bo'ldi", "Omon qoldi"],
    cmap='Blues', ax=ax)
ax.set_title("Confusion Matrix (test)")
plt.tight_layout()
plt.show()



# XULOSA: BOSQICHMA-BOSQICH O'SISH

print("\n📈 BOSQICHLAR XULOSASI:")
for nom, val in natijalar.items():
    print(f"   {nom:<35}: {val*100:.2f}%")
umumiy = (list(natijalar.values())[-1] - list(natijalar.values())[0]) * 100
print(f"   Baseline'dan umumiy o'sish: {umumiy:+.2f}%")

fig, ax = plt.subplots(figsize=(11, 5))
nomlar = list(natijalar.keys())
qiymatlar = [v * 100 for v in natijalar.values()]
ax.plot(nomlar, qiymatlar, marker='o', linewidth=2, color='#3498DB')
for x, y in zip(nomlar, qiymatlar):
    ax.text(x, y + 0.3, f"{y:.1f}%", ha='center', fontsize=9)
ax.set_title("Har bosqichda CV aniqlik")
ax.set_ylabel("Aniqlik (%)")
ax.set_ylim(min(qiymatlar) - 2, max(qiymatlar) + 2)
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.savefig(BASE / "bosqichlar_natijasi.png", dpi=120, bbox_inches="tight")
plt.show()
