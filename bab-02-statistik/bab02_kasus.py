"""Bab 2: studi kasus mini notifikasi promo."""
import pandas as pd

df = pd.read_csv("data/promo.csv")
x, y = df["promo"], df["pesanan"]

q1, q3 = y.quantile(0.25), y.quantile(0.75)
s = y.std()
print(f"Rata-rata   : {y.mean():.4f}")
print(f"Median      : {y.median():.4f}")
print(f"Varians     : {y.var():.4f}")
print(f"Simp. baku  : {s:.4f}")
print(f"KV          : {s / y.mean():.4f}")
print(f"Q1, Q3, IQR : {q1}, {q3}, {q3 - q1}")
sk = 3 * (y.mean() - y.median()) / s
print(f"Kemencengan : {sk:.4f}")

print(f"\nKovarians   : {x.cov(y):.4f}")
print(f"Pearson r   : {x.corr(y):.4f}")
rs = x.corr(y, method="spearman")
print(f"Spearman    : {rs:.4f}")
