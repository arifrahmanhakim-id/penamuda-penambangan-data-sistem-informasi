"""Bab 1: sigma, vektor, matriks, peluang, log."""
import math

import numpy as np
import pandas as pd

df = pd.read_csv("data/pelanggan.csv")
x = df["belanja"]
print(f"Sigma belanja   : {x.sum()}")
print(f"Rata-rata       : {x.mean():.4f}")

h = np.array([25, 40, 15])   # harga (ribu Rp)
q = np.array([2, 1, 4])      # kuantitas
print(f"\nh . q           : {h @ q}")
print(f"||h||           : {np.linalg.norm(h):.4f}")

Q = np.array([[2, 1, 4],
              [0, 3, 1]])
print(f"Q h             : {Q @ h}")
X = np.array([[1, 2], [1, 4], [1, 6]])
print("X^T X           :", (X.T @ X).tolist())

P = np.array([[0.5, 0.5],
              [0.2, 0.8]])   # matriks transisi
v = np.array([1.0, 0.0])
for t in range(1, 4):
    v = v @ P
    print(f"v{t}              : {v.round(4)}")

churn = df["churn"] == "ya"
bukan = df["member"] == "tidak"
print(f"\nP(churn)        : {churn.mean():.4f}")
pc = (churn & bukan).sum() / bukan.sum()
print(f"P(churn|tidak)  : {pc:.4f}")
p = churn.mean()
print(f"log2 P(churn)   : {math.log2(p):.4f}")
print(f"-p log2 p       : {-p * math.log2(p):.4f}")
