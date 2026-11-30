"""Bab 3: studi kasus mini produk serupa."""
import numpy as np
import pandas as pd

ulas = pd.read_csv("data/ulasan_produk.csv",
                   index_col="produk")
beli = pd.read_csv("data/pembeli_produk.csv",
                   index_col="produk")
k, kb = ulas.loc["K"], beli.loc["K"]

for p in ["T", "S", "B"]:
    v, d = ulas.loc[p], k - ulas.loc[p]
    euc = np.sqrt((d**2).sum())
    nk, nv = np.linalg.norm(k), np.linalg.norm(v)
    cos = k @ v / (nk * nv)
    q = beli.loc[p]
    f11 = ((kb == 1) & (q == 1)).sum()
    f00 = ((kb == 0) & (q == 0)).sum()
    print(f"K-{p}: Euc={euc:.4f} Man={d.abs().sum()} "
          f"Cheb={d.abs().max()}")
    print(f"     Kos={cos:.4f} "
          f"SMC={(f11 + f00) / len(q):.4f} "
          f"Jac={f11 / (len(q) - f00):.4f}")
