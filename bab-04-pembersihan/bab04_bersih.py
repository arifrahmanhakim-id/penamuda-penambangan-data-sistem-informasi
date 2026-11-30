"""Bab 4: duplikat, inkonsistensi, nilai tidak sah."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/kotor.csv")
print("Data mentah:")
print(df.to_string(index=False))

df = df.drop_duplicates()             # baris kembar
df["kota"] = df["kota"].str.strip().str.title()
df["kota"] = df["kota"].replace({"Bdg": "Bandung"})
sah = df["umur"].between(0, 100)
df.loc[~sah, "umur"] = np.nan            # umur -5
med = df["belanja"].median()
df["belanja"] = df["belanja"].fillna(med)

print(f"\nMedian belanja pengisi: {med}")
print("Data bersih:")
print(df.to_string(index=False))
