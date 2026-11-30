"""Bab 2: statistik deskriptif, korelasi, uji chi2."""
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/kunjungan.csv")
x, y = df["durasi"], df["belanja"]

q1, q3 = x.quantile(0.25), x.quantile(0.75)
s = x.std()                       # pembagi n - 1
print(f"Rata-rata   : {x.mean():.4f}")
print(f"Median      : {x.median():.4f}")
print(f"Modus       : {x.mode()[0]}")
print(f"Varians     : {x.var():.4f}")
print(f"Simp. baku  : {s:.4f}")
print(f"KV          : {s / x.mean():.4f}")
print(f"Q1, Q3, IQR : {q1}, {q3}, {q3 - q1}")
sk = 3 * (x.mean() - x.median()) / s
print(f"Kemencengan : {sk:.4f}")

print(f"\nKovarians   : {x.cov(y):.4f}")
print(f"Pearson r   : {x.corr(y):.4f}")
rs = x.corr(y, method="spearman")
print(f"Spearman    : {rs:.4f}")

O = np.array([[4, 10, 16],
              [12, 10, 8]])
c2, p, dof, E = stats.chi2_contingency(
    O, correction=False)
print(f"\nchi2 = {c2:.4f}, dof = {dof}, p = {p:.4f}")
print("Frekuensi harapan:")
print(E)
