"""Bab 4: binning, pencilan, dan imputasi KNN."""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

h = np.array([4, 8, 9, 15, 21, 21, 24, 25,
              26, 28, 29, 34])
for b in h.reshape(3, 4):                # 3 bin
    lo, hi = b.min(), b.max()
    batas = np.where(b - lo <= hi - b, lo, hi)
    print(b, "rerata", b.mean(), "batas", batas)

x = pd.read_csv("data/kunjungan.csv")["durasi"]
z = (x - x.mean()) / x.std()
q1, q3 = x.quantile([0.25, 0.75])
iqr = q3 - q1
mad = (x - x.median()).abs().median()
m = 0.6745 * (x - x.median()) / mad
print(f"\nz(40)         : {z.iloc[-1]:.4f}")
print(f"Pagar IQR     : {q1 - 1.5 * iqr}, "
      f"{q3 + 1.5 * iqr}")
print(f"MAD, M(40)    : {mad}, {m.iloc[-1]:.4f}")

df = pd.read_csv("data/hilang.csv")
print(f"\nIsi rerata    : {df['belanja'].mean()}")
print(f"Isi median    : {df['belanja'].median()}")
knn = KNNImputer(n_neighbors=2).fit_transform(df)
print(f"Isi KNN (k=2) : {knn[4, 2]}")
