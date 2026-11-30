"""Bab 1: studi kasus mini rekap pesanan."""
import math

import numpy as np
import pandas as pd

df = pd.read_csv("data/pesanan.csv")
Q = df[["kaos", "topi", "tas"]].to_numpy()
h = np.array([60, 35, 120])  # harga (ribu Rp)

df["total"] = Q @ h
print(df.to_string(index=False))
print(f"\nSigma total    : {df['total'].sum()}")
print(f"Rata-rata      : {df['total'].mean():.4f}")

unit = np.ones(4, dtype=int) @ Q
print(f"Unit per produk: {unit}")
print(f"Omzet produk   : {unit * h}")

N = 1200
for e in [0.05, 0.1]:
    n = N / (1 + N * e**2)
    print(f"Slovin e={e:<4} : {n:.4f} -> "
          f"{math.ceil(n)}")
