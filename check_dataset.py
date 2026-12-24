import pandas as pd
from paths import DATA

# 1. Les éléments attendus sont-ils présents ?
for item in ["Train", "Test", "Train.csv", "Test.csv"]:
    path = DATA / item
    print(f"{item:<12} ->", "OK" if path.exists() else "MANQUANT")

# 2. Contenu des CSV
train = pd.read_csv(DATA / "Train.csv")
test = pd.read_csv(DATA / "Test.csv")

print("\nColonnes de Train.csv :", list(train.columns))
print("Images d'entraînement :", len(train))
print("Images de test        :", len(test))
print("Nombre de classes     :", train["ClassId"].nunique())

# 3. Un exemple de ligne
print("\nExemple de ligne :")
print(train.iloc[0])