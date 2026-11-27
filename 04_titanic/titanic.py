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


