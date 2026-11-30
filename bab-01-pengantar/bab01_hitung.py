"""Bab 1: notasi sigma, vektor, matriks, Slovin."""
import math

import numpy as np
import pandas as pd

df = pd.read_csv("data/pelanggan.csv")
print(df.to_string(index=False))

x = df["belanja"]
print(f"\nSigma belanja  : {x.sum()}")
print(f"Rata-rata      : {x.mean():.4f}")

h = np.array([25, 40, 15])   # harga (ribu Rp)
q = np.array([2, 1, 4])      # kuantitas
print(f"\nh . q          : {h @ q}")

Q = np.array([[2, 1, 4],
              [0, 3, 1]])
print(f"Q h            : {Q @ h}")

X = np.array([[1, 2], [1, 4], [1, 6]])
print("X^T X          :")
print(X.T @ X)

N, e = 2000, 0.05
n = N / (1 + N * e**2)
print(f"\nSlovin         : {n:.4f} -> {math.ceil(n)}")
