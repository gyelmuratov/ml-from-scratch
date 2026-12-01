import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif

np.random.seed(42)
pd.set_option('display.max_columns', 20)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.figsize': (12,5), 'axes.titlesize':13})

# NATIJALARNI SAQLASH UCHUN LUG'AT
natijalar ={}
print("Barcha kutubxonalar o'rnatildi.")

BASE = Path(__file__).parent

df = sns.load_dataset("titanic")              # internetdan yuklaydi
df.to_csv(BASE / "titanic_seaborn.csv", index=False)
titanic = df                                   
print(df.shape)      # (891, 15)
print(df.columns)
print(df.head())

# Ustunlar manosi
ustun_tavsiflari = {
    'survived':     "TARGET - Omon qoldi (1) yoki yo'q (0)",
    'pclass':       "Bilet sinfi (1=Birinchi, 2=Ikkinchi, 3=Uchinchi)",
    'sex':          "Jinsi  (male/female)",
    'age':          "Yosh",
    'sibsp':        "Aka-uka / opa-singil soni",
    'parch':        "Ota-ona/ bola soni",
    'fare':         "Chipta narxi",
    'embarked':     "Qayerdan chiqdi (C=Cherbourg, Q=Queenstown, S=Southampton)",
    'class':        "Bilet sinfi (matn)",
    'who':          "Kim (man/woman/child)",
    'adult_male':   "Kattakon erkakmi",
    'deck':         "Kema qavati",
    'embark_town':  "Qayerdan chiqdi",
    'alive':        "Tirikmi?  (Yes/No)",
    'alone':        "Yakka o'zi?",
}
df = pd.read_csv(BASE / "titanic_seaborn.csv")

# Bo'sh qiymatlar tahlili
null_df = pd.DataFrame({
    'Son':  df.isnull().sum(),
    'Foiz': (df.isnull().mean()*100).round(1)
}).query('Son > 0').sort_values('Foiz', ascending=False)

print("BO'SH QIYMATLAR")
print(null_df.to_string())

fig, axes  = plt.subplots(1,2, figsize=(14,2))

# Bo'sh qiymatlar
colors = ['#E74C3C' if v > 30 else '#F39C12' if v > 10 else '#3498DB' 
            for v in null_df['Foiz']]
axes[0].barh(null_df.index, null_df['Foiz'], color=colors, alpha=0.85)
axes[0].set_xlabel("Bo'sh qiymatlar (%)")
axes[0].set_title("? Bo'sh qiymatlar foizi", fontweight='bold')
for i, (idx, row) in enumerate(null_df.iterrows()):
    axes[0].text(row['Foiz'] + 0.3, i, f"{row['Foiz']}%", va='center', fontsize=10)
axes[0].axvline(20, color='red', linestyle='--', alpha=0.5, label='20% chegara')
axes[0].legend()

# Survived taqsimoti
survived_counts = titanic['survived'].value_counts()
wedge_colors=['#E74C3C', '#27AE60']
axes[1].pie(survived_counts.values, 
            labels=["Halok bo'ldi(0)", "Omon qoldi(1)"],
            autopct='%1.1f%%', colors=wedge_colors,
            startangle=90, explode=[0, 0.05])
axes[1].set_title("Target: Omon qolish taqsimoti", fontweight='bold')

plt.tight_layout()
plt.show()

print(f" 'deck' ustuni {null_df.loc['deck', 'Foiz']}% bo'sh uni olib tashlaymiz")
print(f" 'age' ustuni {null_df.loc['age', 'Foiz']}% bo'sh to'ldirishimiz kerak")

# Chuqur EDA -- Qolish xususiyatlari 
survived_sex = titanic.groupby('sex') ['survived']
print(survived_sex.value_counts())

plt.figure(figsize=(9,5))
# Har bir jins uchun o'rtacha omon qolish ulushi (0-1 oralig'ida)
survived_sex=titanic.groupby('sex') ['survived'].mean()

# Ulush 50% dan past bo'lsa qizil, baland bo'lsa yashil rang beramiz
colors_sex=['#E74C3C' if v < 0.5 else '#27AE60' for v in survived_sex.values]

fig, ax = plt.subplots(figsize=(7,5))
bars = ax.bar(survived_sex.index, survived_sex.values * 100, 
              color=colors_sex, alpha=0.85, edgecolor='white', width=0.5)
ax.set_title("Jins bo'yicha omon qolish %")
ax.set_ylabel("Omon qolish (%)")
ax.set_ylim(0,100)

# Har bir ustun ustiga aniq foizni yozamiz
for bar, val in zip(bars, survived_sex.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val*100:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8,5))

# Omon qolganlarning yoshi (yashil) -NAN qiymatlarni dropna bilan tashlaymiz
titanic[titanic['survived']==1]['age'].dropna().hist(
    ax=ax, bins=30, alpha=0.7, color='#27AE60', label="Omon qoldi")

# Halok bo'lganlarning yoshi qizil - ikkala gistogramma ustma-ust tushadi
titanic[titanic['survived']==0]['age'].dropna().hist(
    ax=ax, bins=30, alpha=0.7, color='#E74C3C', label="Halok bo'ldi"
)

ax.set_title("Yosh taqsimoti")
ax.set_xlabel("Yosh")
ax.set_ylabel("Yo'lovchilar soni")
ax.legend()

plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(7,5))
# Faqat sonli ustunlarni olamiz va 'survived' ning o'zini chiqarib tashlaymiz
raqamli = titanic.select_dtypes(include='number').drop(
    columns=['survived'], errors='ignore')

# Har bir ustunning 'survived' bilan Pearson korrelyatsiyasi
corr = raqamli.corrwith(titanic['survived']).sort_values()

# Manfiy bogliqlik qizil, musbat yashil
colors_corr = ['#E74C3C' if v < 0 else '#27AE60' for v in corr.values]
ax.barh(corr.index, corr.values, color=colors_corr, alpha=0.8)
ax.set_title("Xususiyatlar omon qolish korrelatsiyasi")
ax.axvline(0, color='black', linewidth=0.8) # 0 chizigi -musbat/manfiy chegarasi 
ax.set_xlabel("Pearson r")
plt.tight_layout()
plt.show()


# C = Cherbourg, Q = Queenstown, S = Southampton
embarked_survived = titanic.groupby('embarked')['survived'].mean()

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(embarked_survived.index, embarked_survived.values * 100,
              color=['#3498DB', '#9B59B6', '#F39C12'], alpha=0.85, width=0.5)
ax.set_title("Qayerdan chiqqani bo'yicha omon qolish")
ax.set_ylabel("Omon qolish (%)")
ax.set_xticks(range(3), ['C=Cherbourg', 'Q=Queenstown', 'S=Southampton'])

# Foizlarni ustunlar ustiga yozamiz
for bar, val in zip(bars, embarked_survived.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{val*100:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.show()


# --------- Bosqich 0: Xom model -------BASELINE ----------------------
# Faqat raqamli ustunlar, oddiy mediana imputation, hech qanday Feature engineering yo'q
# Ustunlarni tanlaymiz - faqat raqamli duplikat bo'lmagan
ustunlar_0 = ['pclass', 'age', 'sibsp', 'parch', 'fare']
target = 'survived'
df0 = titanic[ustunlar_0 + [target]].copy()

# Oddiy median imputation, ishlashi uchun minimal
for col in ustunlar_0:
    df0[col] = df0[col].fillna(df0[col].median())

X0=df0[ustunlar_0]
y0=df0[target]

# 5-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model0 = RandomForestClassifier(n_estimators=100, random_state=42)
scores0=cross_val_score(model0, X0, y0, cv=cv, scoring='accuracy')

natijalar['0. Xom model (baseline)'] = scores0.mean()    

print("=" * 55)
print("BOSQICH 0: XOM MODEL (Baseline)")
print("=" * 55)
print(f"Ishlatilgan ustunlar:   {ustunlar_0}")
print(f"Qatorlar soni:          {len(df0)}")
print(f"Bo'sh qiymatlar:        {df0.isnull().sum().sum()}")
print(f"CV-aniqlik (5-fold):    {scores0.mean():.4f} +- {scores0.std():.4f}")
print(f"={scores0.mean()*100:.2f}%")
print("=" * 55)
print(f"Bu bizning BOSHLANG'ICH aniqliligimiz")
print(f"Har keyingi bosqichda qancha oshishini ko'ramiz")

print(titanic.columns)

# Bosqich 1: Bo'sh qiymatlarni To'g'ri To'ldirish
# age (-20% bo'sh)--> KNN Imputer (yoshi yaqin yo'lovchilarga qarab)
# embarked (2 tasi bo'sh) --> Mo'tadil(eng ko'p uchraydigan)
# deck (77% bo'sh) --> O'CHIRAMIZ (juda ko'p bo'sh)
# fare (1 ta bo'sh) --> Mediana 

