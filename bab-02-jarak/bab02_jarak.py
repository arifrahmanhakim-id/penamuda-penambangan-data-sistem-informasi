"""Bab 2: ukuran jarak dan kemiripan."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

df = pd.read_csv("data/titik.csv", index_col="id")
X = df.to_numpy()
a, b = X[0], X[1]                 # pelanggan A dan B
print("Euclidean A-B :", np.sqrt(((a - b)**2).sum()))
print("Manhattan A-B :", np.abs(a - b).sum())
print("Chebyshev A-B :", np.abs(a - b).max())
mk = (np.abs(a - b)**3).sum() ** (1 / 3)
print(f"Minkowski p=3 : {mk:.4f}")

D = cdist(X, X)                   # Euclidean
print("\nMatriks jarak Euclidean:")
print(pd.DataFrame(D, df.index, df.index).round(4))

p = np.array([1, 0, 1, 1, 0, 0, 1, 0])
q = np.array([1, 1, 0, 1, 0, 0, 1, 0])
f11 = ((p == 1) & (q == 1)).sum()
f00 = ((p == 0) & (q == 0)).sum()
print(f"\nSMC           : {(f11 + f00) / len(p):.4f}")
print(f"Jaccard       : {f11 / (len(p) - f00):.4f}")

u = np.array([2, 1, 1, 0])
v = np.array([1, 1, 2, 0])
nu, nv = np.linalg.norm(u), np.linalg.norm(v)
print(f"Kosinus       : {u @ v / (nu * nv):.4f}")
