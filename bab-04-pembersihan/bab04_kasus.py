"""Bab 4: studi kasus mini data ongkos kirim."""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

df = pd.read_csv("data/kirim.csv")
df = df.drop_duplicates()
df["kurir"] = df["kurir"].str.strip().str.upper()
print("Kurir   :", df["kurir"].unique().tolist())

df.loc[df["berat"] <= 0, "berat"] = np.nan
df["berat"] = df["berat"].fillna(df["berat"].median())

o = df["ongkir"]
q1, q3 = o.quantile(0.25), o.quantile(0.75)
atas = q3 + 1.5 * (q3 - q1)
print(f"Q1={q1}, Q3={q3}, pagar atas={atas}")
print("Pencilan:", df.loc[o > atas, "id"].tolist())
df.loc[o > atas, "ongkir"] = np.nan

kol = ["berat", "jarak", "ongkir"]
imp = KNNImputer(n_neighbors=2)
df[kol] = imp.fit_transform(df[kol])
print(df.to_string(index=False))
print(f"Rata-rata ongkir: {df['ongkir'].mean():.4f}")
