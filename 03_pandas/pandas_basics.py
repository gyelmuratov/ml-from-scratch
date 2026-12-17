
# Pandas (Panel Data) - jadval ko'rinishidagi malumotlarni yuklash , tozalash, tahlil qilish ca saqlash uchun.
# Matplotlib - malumotlar grafikgi vizual ko'rinishda tasvirlash uchun
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path(__file__).parent          

data = {
    "name":       ["Ali", "Vali", "Aziza", "Bobur", "Dilnoza", "Jasur", "Malika", "Sardor", "Nodira", "Otabek", "Kamola", "Rustam"],
    "age":        [25, 32, 28, 45, 23, 37, 29, np.nan, 41, 34, 26, 30],
    "city":       ["Tashkent", "Samarkand", "Tashkent", "Bukhara", "Tashkent", "Namangan", "Samarkand", "Tashkent", "Bukhara", "Tashkent", "Namangan", "Samarkand"],
    "department": ["IT", "Sales", "IT", "HR", "IT", "Sales", "HR", "IT", "Sales", "IT", "HR", "Sales"],
    "experience": [2, 8, 5, 20, 1, 12, 6, 4, 15, 9, 3, np.nan],
    "salary":     [800, 1200, 1100, 1500, 600, 1400, 900, 1000, 1300, 1600, 700, 1150],
}

df = pd.DataFrame(data)
print(df)

# CSV ga saqlab, qayta o'qish (haqiqiy loyihada shunday ishlaysiz)
df.to_csv(BASE / "employees.csv", index=False)
df = pd.read_csv(BASE / "employees.csv")
print(df)

# 2. MALUMOT KO'ZDAN KECHIRISH
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())

# 3. Ustunlarni tanlash
print(df["name"])
print(df[["name", "salary"]])
print(df[["name", "department", "experience", "salary"]])

# 4. Qatorlarni tanlash: loc (nom bo'yicha) va iloc(raqam bo'yicha)
print(df.iloc[0])
print(df.iloc[2:5])
print(df.iloc[:3, :2])
print(df.loc[0:3, ["name", "city"]])

# 5. Filtrlash (shart bo'yicha saralab olish)
print(df[df["salary"] > 1000])
print(df[df["city"] == "Tashkent"])
print(df[(df["department"] == "IT") & (df["age"] < 30)])
print(df[(df["city"] == "Bukhara") | (df["city"] == "Namangan")])
print(df[df["city"].isin(["Bukhara", "Namangan"])])
print(df[df["salary"].between(900,1300)])
print(df[df["name"].str.startswith("A")])
print(df.query("salary > 1000 and department == 'Sales'"))

# 6. Saralash (tartiblash)
print(df.sort_values("salary"))
print(df.sort_values("salary", ascending=False))
print(df.sort_values(["department", "salary"], ascending=[True, False]))
print(df.nlargest(3, "salary"))

# 7. Bo'sh qiymatlar (NAN)
print(df.isna().sum())  # har ustunda nechta bo'sh
print(df.dropna())      # Bo'sh qatorlarni olib tashlash
df_filled = df.copy()
df_filled["age"] = df_filled["age"].fillna(df_filled["age"].mean())
df_filled["experience"] = df_filled["experience"].fillna(df_filled["experience"].median())
print(df_filled)
# %% 8. Guruhlash va sanash
print(df["city"].value_counts())                                   # har shahardan nechta
print(df.groupby("department")["salary"].mean())                   # bo'lim bo'yicha o'rtacha maosh
print(df.groupby("department").agg(
    count=("name", "count"),
    avg_salary=("salary", "mean"),
    max_salary=("salary", "max"),
))

# %% 9. Yangi ustun qo'shish
df["salary_year"] = df["salary"] * 12                              # yillik maosh
df["level"] = np.where(df["experience"] >= 10, "Senior", "Junior")
print(df[["name", "experience", "level"]])

# %% 10. Natijani saqlash
it_team = df[df["department"] == "IT"].sort_values("salary", ascending=False)
it_team.to_csv("it_team.csv", index=False)
print(it_team)




